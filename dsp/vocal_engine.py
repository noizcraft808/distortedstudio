"""
Distorted Studio - 64-bit Float Vocal Studio, Key-Aware Auto-Tune & Melodyne Engine
Distinguishes true vocal recordings (lead, rap, verse, hook, harmony, acapella)
from beat vocal loops / vox / chops / one-shots, and applies:
- YIN High-Precision Pitch Tracking & Melodyne Note Blob Segmentation
- Formant-Preserving TD-PSOLA Pitch Correction (Auto-Tune + Melodyne Note Edits)
- Automatic Vocal Ride (Leveling), Room Boxiness Clean, Adaptive Breath Gate
- Dynamic Sibilance De-Esser, Dual-Stage Opto+FET + Parallel Crush
- Stereo Doubler & Key-Aware Harmony Generator + Tempo-Synced Micro-Space
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal

from .io_prep import AudioStem
from .vst_host_scanner import silently_augment_if_needed
from .pro_vocal_suite import (
    apply_adaptive_formant_vocal_eq,
    apply_fdn_plate_hall_reverb,
    apply_ghost_reverse_swell,
    apply_microshift_stereo_widener,
    apply_mouth_declick_and_dereverb,
    apply_neural_grade_vocal_clean,
    phase_vocoder_time_stretch,
    apply_smart_debreath,
    generate_polyphonic_chord_harmonies,
    apply_headphone_debleed,
)


_VOCAL_LOOP_EXCLUSIONS = (
    "vox",
    "chop",
    "vocal loop",
    "vocalloop",
    "vocal_loop",
    "loop",
    "chant",
    "one shot",
    "oneshot",
    "sfx",
    "tag",
    "producer tag",
    "phrase",
    "shout",
    "riser",
    "voxfx",
)

_TRUE_VOCAL_KEYWORDS = (
    "lead vocal",
    "main vocal",
    "rap vocal",
    "verse vocal",
    "hook vocal",
    "chorus vocal",
    "ana vokal",
    "vokal",
    "acapella",
    "a capella",
    "vocal rec",
    "vocal track",
    "dry vocal",
    "raw vocal",
    "vocal_lead",
    "vocal_harmony",
    "backing vocal",
    "back vocal",
    "adlib",
    "ad-lib",
    "bgv",
    "double vocal",
)

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MINOR_INTERVALS = {0, 2, 3, 5, 7, 8, 10}
_MAJOR_INTERVALS = {0, 2, 4, 5, 7, 9, 11}


def _parse_key_scale(key_str: str) -> Tuple[int, bool, set]:
    s = (key_str or "C minor").strip()
    parts = s.split()
    root_name = parts[0].upper() if parts else "C"
    is_minor = True if len(parts) < 2 else ("min" in parts[1].lower() or "m" == parts[1].lower())
    # Handle flats
    flat_map = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
    root_name = flat_map.get(root_name, root_name)
    root_idx = _NOTE_NAMES.index(root_name) if root_name in _NOTE_NAMES else 0
    intervals = _MINOR_INTERVALS if is_minor else _MAJOR_INTERVALS
    scale_pcs = {(root_idx + iv) % 12 for iv in intervals}
    return root_idx, is_minor, scale_pcs


def _midi_to_name(midi_val: float) -> str:
    m = int(round(midi_val))
    pc = m % 12
    octave = (m // 12) - 1
    return f"{_NOTE_NAMES[pc]}{octave}"


def _nearest_scale_midi(midi_val: float, scale_pcs: set) -> int:
    base = int(round(midi_val))
    best = base
    best_dist = 999.0
    for cand in range(base - 3, base + 4):
        if (cand % 12) in scale_pcs:
            d = abs(cand - midi_val)
            if d < best_dist:
                best_dist = d
                best = cand
    return best


def is_true_vocal_recording(stem: AudioStem) -> Tuple[bool, str]:
    """
    Determine whether a stem is a true vocal recording (lead/backing/rap/singing)
    versus a vocal loop, vox chop, chant, or instrumental stem.
    """
    if stem.diagnostics.is_empty:
        return False, "Boş kanal"

    if stem.role in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib"):
        return True, "Kanal rolü (Vokal) olarak onaylandı"

    fname = stem.filename.lower().replace("-", " ").replace("_", " ")
    has_explicit_lead = any(
        k in fname
        for k in ("acapella", "a capella", "lead vocal", "main vocal", "rap vocal", "ana vokal", "dry vocal", "raw vocal")
    )
    has_explicit_loop = any(k in fname for k in ("vocal loop", "vox loop", "vocal chop", "vox chop", "chant"))
    if has_explicit_loop and not has_explicit_lead:
        return False, "Vocal loop / chop olarak algılandı"
    if any(k in fname for k in _TRUE_VOCAL_KEYWORDS):
        return True, "Dosya adı ile gerçek vokal kaydı algılandı"

    has_generic_vocal_kw = any(k in fname for k in ("vocal", "voice", "ses", "singing", "verse", "hook", "nakarat"))
    if not has_generic_vocal_kw and stem.role not in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib"):
        return False, "Vokal kaydı değil"

    mono = 0.5 * (stem.audio[0] + stem.audio[1])
    sr = max(8000, int(stem.sr))
    dur = len(mono) / float(sr)
    if dur < 3.5:
        return False, "Kısa one-shot / vox kesiti (<3.5s)"

    max_n = min(len(mono), sr * 30)
    seg = mono[:max_n]
    f, pxx = signal.welch(seg, fs=sr, nperseg=min(4096, len(seg)))
    pxx_sum = float(np.sum(pxx)) + 1e-18
    sub_ratio = float(np.sum(pxx[(f >= 20.0) & (f <= 120.0)]) / pxx_sum)
    speech_mid_ratio = float(np.sum(pxx[(f >= 220.0) & (f <= 4200.0)]) / pxx_sum)

    if sub_ratio > 0.22:
        return False, "Yüksek sub-bas oranı (vokal kaydı değil)"
    if speech_mid_ratio < 0.35:
        return False, "Vokal orta frekans yoğunluğu yetersiz"

    hop = max(1, int(0.05 * sr))
    n_frames = len(seg) // hop
    if n_frames >= 40:
        frames = seg[: n_frames * hop].reshape(n_frames, hop)
        env = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18)
        env_zm = env - np.mean(env)
        var = float(np.sum(env_zm ** 2))
        if var > 1e-12:
            acf = np.correlate(env_zm, env_zm, mode="full")[n_frames - 1 :] / var
            lo_idx = min(len(acf) - 1, 20)
            hi_idx = min(len(acf), 90)
            if hi_idx > lo_idx and float(np.max(acf[lo_idx:hi_idx])) > 0.84 and not has_explicit_lead:
                return False, "Tekrarlayan vocal loop paterni algılandı"

    return True, "Ses ve süreklilik analiziyle gerçek vokal kaydı onaylandı"


def analyze_vocal_presence(stems: List[AudioStem]) -> Dict[str, Any]:
    """Scan all stems and separate true vocal recordings from vocal loops/vox."""
    vocal_stems: List[str] = []
    vocal_loops: List[str] = []
    for st in stems:
        if st.diagnostics.is_empty:
            continue
        is_rec, reason = is_true_vocal_recording(st)
        if is_rec:
            vocal_stems.append(st.name)
            if st.role not in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib"):
                st.role = "vocal_lead"
            st.decision_log.append(f"Vokal Stüdyosu: {reason}.")
        elif st.role == "vocal_sample" or any(k in st.filename.lower() for k in ("vox", "vocal", "chop")):
            vocal_loops.append(st.name)
            if st.role in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib"):
                st.role = "vocal_sample"
            st.decision_log.append(f"Enstrüman/Vox sınıfına ayrıldı: {reason}.")

    return {
        "has_vocal_recording": len(vocal_stems) > 0,
        "vocal_stems": vocal_stems,
        "vocal_loops_ignored": vocal_loops,
    }


def _track_f0_yin(mono: np.ndarray, sr: int, hop_sec: float = 0.010) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast 64-bit YIN F0 pitch tracker.
    Returns (times_sec, f0_hz, confidence) where unvoiced frames have f0_hz == 0.0.
    """
    hop = max(64, int(round(sr * hop_sec)))
    win = max(512, min(2048, int(round(sr * 0.036))))
    min_lag = max(16, int(sr / 920.0))
    max_lag = min(win // 2 - 2, int(sr / 75.0))
    if len(mono) < win + hop or max_lag <= min_lag + 2:
        return np.array([0.0]), np.array([0.0]), np.array([0.0])

    # Bandpass 70-1200 Hz for cleaner fundamental tracking
    sos = signal.butter(2, [min(70.0 / (0.5 * sr), 0.4), min(1200.0 / (0.5 * sr), 0.45)], btype="bandpass", output="sos")
    filt = signal.sosfiltfilt(sos, mono)

    rms_all = float(np.sqrt(np.mean(filt ** 2) + 1e-18))
    vad_thresh = rms_all * 0.06

    n_frames = 1 + (len(filt) - win) // hop
    times = (np.arange(n_frames, dtype=np.float64) * hop + win * 0.5) / float(sr)
    f0 = np.zeros(n_frames, dtype=np.float64)
    conf = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        s = i * hop
        frame = filt[s : s + win]
        if float(np.sqrt(np.mean(frame ** 2) + 1e-18)) < vad_thresh:
            continue
        # FFT-accelerated difference function d(tau)
        n_fft = 1 << int(np.ceil(np.log2(win * 2)))
        F = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(F * np.conj(F), n=n_fft)[: max_lag + 2]
        sq = np.cumsum(frame ** 2)
        energy0 = sq[win - 1]
        d = np.zeros(max_lag + 1, dtype=np.float64)
        for tau in range(1, max_lag + 1):
            e_shift = sq[win - 1] - sq[tau - 1]
            d[tau] = max(0.0, energy0 + e_shift - 2.0 * acf[tau])

        cmnd = np.ones(max_lag + 1, dtype=np.float64)
        running_sum = 0.0
        for tau in range(1, max_lag + 1):
            running_sum += d[tau]
            if running_sum > 1e-12:
                cmnd[tau] = d[tau] * tau / running_sum

        seg_cmnd = cmnd[min_lag : max_lag + 1]
        below = np.where(seg_cmnd < 0.22)[0]
        if len(below) > 0:
            tau_rel = int(below[0])
            while tau_rel + 1 < len(seg_cmnd) and seg_cmnd[tau_rel + 1] < seg_cmnd[tau_rel]:
                tau_rel += 1
            best_tau = min_lag + tau_rel
            best_val = float(cmnd[best_tau])
        else:
            tau_rel = int(np.argmin(seg_cmnd))
            best_tau = min_lag + tau_rel
            best_val = float(cmnd[best_tau])
            if best_val > 0.42:
                continue

        # Parabolic interpolation around best_tau
        if 1 < best_tau < max_lag:
            y0, y1, y2 = cmnd[best_tau - 1], cmnd[best_tau], cmnd[best_tau + 1]
            denom = 2.0 * (2.0 * y1 - y0 - y2)
            if abs(denom) > 1e-12:
                best_tau = best_tau + (y0 - y2) / denom

        if best_tau > 1.0:
            f0[i] = float(sr) / float(best_tau)
            conf[i] = float(np.clip(1.0 - best_val, 0.0, 1.0))

    # Median smooth isolated octave glitches
    voiced = f0 > 0.0
    if np.sum(voiced) >= 5:
        f0_med = signal.medfilt(np.where(voiced, f0, 0.0), kernel_size=5)
        for i in range(n_frames):
            if voiced[i] and f0_med[i] > 0.0:
                if abs(f0[i] - f0_med[i]) / f0_med[i] > 0.35:
                    f0[i] = f0_med[i]

    return times, f0, conf


def analyze_vocal_melodyne_notes(
    audio: np.ndarray,
    sr: int,
    key_str: str = "C minor",
) -> Dict[str, Any]:
    """
    Segment vocal audio into Melodyne-style Note Blobs with MIDI pitch,
    cent deviation, scale-locked target note, and pitch drift depth.
    """
    mono = 0.5 * (audio[0] + audio[1])
    _, _, scale_pcs = _parse_key_scale(key_str)
    times, f0, _ = _track_f0_yin(mono, sr, hop_sec=0.010)
    dur = len(mono) / float(max(1, sr))

    notes: List[Dict[str, Any]] = []
    n_frames = len(f0)
    if n_frames < 3:
        return {"duration_sec": round(dur, 2), "key": key_str, "scale_pcs": sorted(list(scale_pcs)), "notes": []}

    midi_arr = np.where(f0 > 0.0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)

    cur_start: Optional[int] = None
    cur_midis: List[float] = []

    def _flush(end_idx: int) -> None:
        nonlocal cur_start, cur_midis
        if cur_start is None or len(cur_midis) < 4:
            cur_start = None
            cur_midis = []
            return
        med_midi = float(np.median(cur_midis))
        nearest_int = int(round(med_midi))
        cents_off = (med_midi - nearest_int) * 100.0
        target_midi = _nearest_scale_midi(med_midi, scale_pcs)
        drift_cents = float(np.std(cur_midis) * 100.0)
        arr_m = np.array(cur_midis, dtype=np.float64)
        scoop_n = max(1, min(5, len(arr_m) // 3))
        scoop_cents = float((np.mean(arr_m[:scoop_n]) - med_midi) * 100.0)
        detrended = arr_m - np.linspace(arr_m[0], arr_m[-1], len(arr_m))
        vib_depth_cents = float(np.percentile(np.abs(detrended), 90) * 100.0) if len(arr_m) >= 6 else 0.0
        notes.append({
            "id": len(notes) + 1,
            "start_sec": round(float(times[cur_start]), 3),
            "end_sec": round(float(times[min(end_idx, n_frames - 1)]), 3),
            "detected_midi": round(med_midi, 2),
            "note_name": _midi_to_name(med_midi),
            "cents_off": round(cents_off, 1),
            "target_midi": target_midi,
            "target_note_name": _midi_to_name(target_midi),
            "pitch_drift_cents": round(drift_cents, 1),
            "pitch_scoop_cents": round(scoop_cents, 1),
            "vibrato_depth_cents": round(vib_depth_cents, 1),
            "vibrato_scale": 1.0,
            "pitch_drift_reduce": 0.0,
            "gain_db": 0.0,
        })
        cur_start = None
        cur_midis = []

    for i in range(n_frames):
        m = float(midi_arr[i])
        if m <= 0.0:
            _flush(i - 1)
            continue
        if cur_start is None:
            cur_start = i
            cur_midis = [m]
        else:
            ref_m = float(np.median(cur_midis[-6:]))
            if abs(m - ref_m) > 0.85:
                _flush(i - 1)
                cur_start = i
                cur_midis = [m]
            else:
                cur_midis.append(m)
    _flush(n_frames - 1)

    return {
        "duration_sec": round(dur, 2),
        "key": key_str,
        "scale_pcs": sorted(list(scale_pcs)),
        "notes": notes,
    }


def _psola_pitch_shift_contour(
    audio: np.ndarray,
    sr: int,
    times: np.ndarray,
    f0_src: np.ndarray,
    f0_tgt: np.ndarray,
    formant_shift_st: float = 0.0,
    formant_preserve: bool = True,
    gain_curve: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    64-bit Float Formant-Preserving Overlapping-Grain Pitch Shifter (TD-PSOLA style).
    Leaves unvoiced consonants & silence 100% untouched for crystal-clear articulation.
    """
    n_samples = audio.shape[1]
    out = audio.copy()
    voiced_mask = (f0_src > 0.0) & (f0_tgt > 0.0)
    if not np.any(voiced_mask):
        return out

    # Process contiguous voiced regions with 12ms crossfade
    xfade = max(32, int(0.012 * sr))
    hop_frame = float(times[1] - times[0]) if len(times) > 1 else 0.010
    formant_ratio = 2.0 ** (float(np.clip(formant_shift_st, -12.0, 12.0)) / 12.0)

    i = 0
    while i < len(times):
        if not voiced_mask[i]:
            i += 1
            continue
        j = i
        while j < len(times) and voiced_mask[j]:
            j += 1

        s_idx = max(0, int(times[i] * sr))
        e_idx = min(n_samples, int((times[j - 1] + hop_frame) * sr))
        if e_idx - s_idx < int(0.03 * sr):
            i = j
            continue

        seg = audio[:, s_idx:e_idx]
        seg_len = seg.shape[1]
        synth = np.zeros_like(seg)
        norm_w = np.zeros(seg_len, dtype=np.float64)

        pos = 0.0
        while pos < seg_len - 32:
            t_abs = (s_idx + pos) / float(sr)
            f_idx = int(np.clip(np.searchsorted(times, t_abs), i, j - 1))
            f_s = float(f0_src[f_idx])
            f_t = float(f0_tgt[f_idx])
            if f_s < 50.0 or f_t < 50.0:
                pos += sr * 0.01
                continue

            pitch_ratio = float(np.clip(f_t / f_s, 0.5, 2.0))
            period_s = sr / f_s
            period_t = sr / f_t

            # Grain half-width ~ 1.35 * source period
            half_w = max(48, int(round(1.35 * period_s)))
            c = int(round(pos))
            g_start = max(0, c - half_w)
            g_end = min(seg_len, c + half_w)
            g_len = g_end - g_start
            if g_len < 16:
                pos += period_t
                continue

            grain = seg[:, g_start:g_end]
            # Formant-preserving: keep grain spectral envelope at original rate unless formant_shift_st != 0
            if not formant_preserve or abs(formant_shift_st) > 0.05:
                eff_ratio = pitch_ratio if not formant_preserve else formant_ratio
                new_len = max(12, int(round(g_len / eff_ratio)))
                x_old = np.linspace(0.0, 1.0, g_len, dtype=np.float64)
                x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
                g_res = np.vstack([
                    np.interp(x_new, x_old, grain[0]),
                    np.interp(x_new, x_old, grain[1]),
                ])
            else:
                g_res = grain
                new_len = g_len

            win = np.hanning(new_len)
            out_center = int(round(pos))
            o_start = out_center - new_len // 2
            o_end = o_start + new_len

            # Clip to segment bounds
            sl_s = max(0, -o_start)
            sl_e = new_len - max(0, o_end - seg_len)
            dst_s = max(0, o_start)
            dst_e = min(seg_len, o_end)
            if dst_e > dst_s and sl_e > sl_s:
                w_slice = win[sl_s:sl_e]
                synth[:, dst_s:dst_e] += g_res[:, sl_s:sl_e] * w_slice[None, :]
                norm_w[dst_s:dst_e] += w_slice

            # Advance synthesis pointer by target pitch period, mapping back to source time
            pos += period_t

        valid = norm_w > 1e-6
        synth[:, valid] /= norm_w[valid][None, :]
        synth[:, ~valid] = seg[:, ~valid]

        if gain_curve is not None:
            synth *= gain_curve[s_idx:e_idx][None, :]

        # Smooth crossfade at region boundaries
        fade_len = min(xfade, seg_len // 3)
        if fade_len > 4:
            ramp_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)
            ramp_out = 1.0 - ramp_in
            synth[:, :fade_len] = seg[:, :fade_len] * ramp_out[None, :] + synth[:, :fade_len] * ramp_in[None, :]
            synth[:, -fade_len:] = seg[:, -fade_len:] * ramp_in[None, :] + synth[:, -fade_len:] * ramp_out[None, :]

        out[:, s_idx:e_idx] = synth
        i = j

    return out


def apply_melodyne_and_autotune(
    audio: np.ndarray,
    sr: int,
    key_str: str = "C minor",
    autotune_enabled: bool = False,
    retune_speed_ms: float = 20.0,
    humanize: float = 0.25,
    formant_shift_st: float = 0.0,
    formant_preserve: bool = True,
    melodyne_edits: Optional[Dict[str, Dict[str, Any]]] = None,
    auto_melodyne_all: bool = False,
    role: str = "vocal_lead",
    freehand_curves: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Apply Key-Aware Auto-Tune, World-Class Automatic Note-Blob Melodyne,
    and/or manual Melodyne Note-Blob edits with Formant Preservation.
    """
    edits = dict(melodyne_edits or {})
    auto_mel_count = 0
    if auto_melodyne_all and not autotune_enabled:
        mel_info = analyze_vocal_melodyne_notes(audio, sr, key_str=key_str)
        pull = 0.92 if role in ("vocal_harmony", "vocal_double") else (0.70 if role == "vocal_adlib" else 0.80)
        vib = 0.55 if role in ("vocal_harmony", "vocal_double") else (0.85 if role == "vocal_adlib" else 0.78)
        for n in (mel_info.get("notes") or []):
            nid = str(n["id"])
            if nid in edits:
                continue
            det_m = float(n["detected_midi"])
            tgt_m = float(n["target_midi"])
            cents_off = abs(det_m - tgt_m) * 100.0
            if cents_off >= 14.0:
                blended_m = det_m + (tgt_m - det_m) * pull
                edits[nid] = {
                    "start_sec": n["start_sec"],
                    "end_sec": n["end_sec"],
                    "target_midi": blended_m,
                    "vibrato_scale": vib,
                    "gain_db": 0.0,
                }
                auto_mel_count += 1
    fh_pts = freehand_curves or []
    if not autotune_enabled and not edits and not fh_pts and abs(formant_shift_st) < 0.05:
        return audio, []

    mono = 0.5 * (audio[0] + audio[1])
    _, _, scale_pcs = _parse_key_scale(key_str)
    times, f0_src, _ = _track_f0_yin(mono, sr, hop_sec=0.010)
    if not np.any(f0_src > 0.0):
        return audio, []

    f0_tgt = f0_src.copy()
    gain_curve = np.ones(audio.shape[1], dtype=np.float64)
    hop_sec = float(times[1] - times[0]) if len(times) > 1 else 0.010

    # 1. Key-Aware Auto-Tune base curve
    if autotune_enabled:
        midi_src = np.where(f0_src > 0.0, 69.0 + 12.0 * np.log2(np.maximum(f0_src, 1e-6) / 440.0), 0.0)
        alpha = float(np.exp(-hop_sec / max(0.002, retune_speed_ms / 1000.0)))
        hum = float(np.clip(humanize, 0.0, 1.0))

        cur_corr = 0.0
        for k in range(len(times)):
            if midi_src[k] <= 0.0:
                cur_corr = 0.0
                continue
            tgt_m = float(_nearest_scale_midi(midi_src[k], scale_pcs))
            delta = (tgt_m - midi_src[k]) * (1.0 - 0.55 * hum)
            cur_corr = alpha * cur_corr + (1.0 - alpha) * delta
            new_m = midi_src[k] + cur_corr
            f0_tgt[k] = 440.0 * (2.0 ** ((new_m - 69.0) / 12.0))

    # 2. Apply Melodyne Note-Blob manual overrides
    applied_blobs = 0
    if edits:
        for _, ed in edits.items():
            s_t = float(ed.get("start_sec", 0.0))
            e_t = float(ed.get("end_sec", 0.0))
            if e_t <= s_t:
                continue
            mask_f = (times >= s_t) & (times <= e_t) & (f0_src > 0.0)
            if np.any(mask_f):
                tgt_midi = ed.get("target_midi")
                if tgt_midi is not None:
                    tgt_hz = 440.0 * (2.0 ** ((float(tgt_midi) - 69.0) / 12.0))
                    vib_scale = float(np.clip(ed.get("vibrato_scale", ed.get("drift_pct", 0.65)), 0.0, 1.8))
                    drift_reduce = float(np.clip(ed.get("pitch_drift_reduce", 0.0), 0.0, 1.0))
                    seg_hz = f0_src[mask_f].copy()
                    med_hz = float(np.median(seg_hz))
                    if med_hz > 1.0:
                        if len(seg_hz) >= 5 and drift_reduce > 0.02:
                            win_d = min(len(seg_hz) if len(seg_hz) % 2 == 1 else len(seg_hz) - 1, 9)
                            slow_trend = signal.medfilt(seg_hz, kernel_size=max(3, win_d))
                            fast_vib = seg_hz - slow_trend
                            adj_trend = slow_trend * (1.0 - drift_reduce) + med_hz * drift_reduce
                            eff_hz = adj_trend + fast_vib * vib_scale
                            f0_tgt[mask_f] = tgt_hz * (eff_hz / med_hz)
                        else:
                            ratio = seg_hz / med_hz
                            f0_tgt[mask_f] = tgt_hz * (1.0 + (ratio - 1.0) * vib_scale)
                g_db = float(np.clip(ed.get("gain_db", 0.0), -12.0, 12.0))
                if abs(g_db) > 0.1:
                    s_i = max(0, int(s_t * sr))
                    e_i = min(audio.shape[1], int(e_t * sr))
                    gain_curve[s_i:e_i] = 10.0 ** (g_db / 20.0)
                applied_blobs += 1

    # 3. Freehand Pitch Curve Draw overrides
    if fh_pts:
        valid_fh = sorted(
            [(float(p["time_sec"]), float(p["midi"])) for p in fh_pts if "time_sec" in p and "midi" in p],
            key=lambda x: x[0],
        )
        if len(valid_fh) >= 2:
            fh_t = np.array([p[0] for p in valid_fh], dtype=np.float64)
            fh_m = np.array([p[1] for p in valid_fh], dtype=np.float64)
            t_min, t_max = fh_t[0], fh_t[-1]
            mask_fh = (times >= t_min) & (times <= t_max) & (f0_src > 0.0)
            if np.any(mask_fh):
                interp_m = np.interp(times[mask_fh], fh_t, fh_m)
                f0_tgt[mask_fh] = 440.0 * (2.0 ** ((interp_m - 69.0) / 12.0))

    out = _psola_pitch_shift_contour(
        audio,
        sr,
        times,
        f0_src,
        f0_tgt,
        formant_shift_st=formant_shift_st,
        formant_preserve=formant_preserve,
        gain_curve=gain_curve if applied_blobs > 0 else None,
    )
    if edits:
        for _, ed in edits.items():
            t_sc = float(np.clip(ed.get("time_scale", 1.0), 0.70, 1.40))
            if abs(t_sc - 1.0) > 0.03:
                s_i = max(0, int(float(ed.get("start_sec", 0.0)) * sr))
                e_i = min(out.shape[1], int(float(ed.get("end_sec", 0.0)) * sr))
                if e_i - s_i > 256:
                    seg = out[:, s_i:e_i].copy()
                    n_seg = seg.shape[1]
                    stretched = phase_vocoder_time_stretch(seg, rate=1.0 / t_sc)
                    new_n = min(n_seg, stretched.shape[1])
                    stretched = stretched[:, :new_n]
                    fade = min(64, new_n // 4)
                    if fade > 2:
                        stretched[:, :fade] *= np.linspace(0.0, 1.0, fade)[None, :]
                        stretched[:, -fade:] *= np.linspace(1.0, 0.0, fade)[None, :]
                    out[:, s_i:e_i] = 0.0
                    out[:, s_i : s_i + new_n] = stretched

    logs = []
    if autotune_enabled:
        logs.append(f"Key-Aware Auto-Tune ({key_str}, {int(retune_speed_ms)}ms retune, formant koruma={'açık' if formant_preserve else 'kapalı'})")
    if auto_mel_count > 0:
        logs.append(f"Oto-Melodyne ({role}): {auto_mel_count} detone nota bloğu doğal vibrato korunarak tona oturtuldu.")
    if applied_blobs > auto_mel_count:
        logs.append(f"Melodyne nota düzenleme uygulandı ({applied_blobs - auto_mel_count} elle nota bloğu)")
    return out, logs


def _biquad_peaking(audio: np.ndarray, sr: int, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    if abs(gain_db) < 0.05 or freq >= sr * 0.48:
        return audio
    w0 = 2.0 * np.pi * freq / float(sr)
    alpha = np.sin(w0) / (2.0 * max(0.2, q))
    A = 10.0 ** (gain_db / 40.0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / A
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return signal.lfilter(b, a, audio, axis=1)


def _biquad_high_shelf(audio: np.ndarray, sr: int, freq: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    if abs(gain_db) < 0.05 or freq >= sr * 0.48:
        return audio
    w0 = 2.0 * np.pi * freq / float(sr)
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    A = 10.0 ** (gain_db / 40.0)
    alpha = sin_w0 / (2.0 * q)
    sq = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return signal.lfilter(b, a, audio, axis=1)


def _envelope_follower(x: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    att = np.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * sr))
    rel = np.exp(-1.0 / max(1.0, (release_ms / 1000.0) * sr))
    hop = max(1, int(0.002 * sr))
    n_blk = len(x) // hop
    if n_blk < 4:
        return np.abs(x)
    blk_peak = np.max(np.abs(x[: n_blk * hop]).reshape(n_blk, hop), axis=1)
    att_b = att ** hop
    rel_b = rel ** hop
    env_b = np.empty(n_blk, dtype=np.float64)
    cur = float(blk_peak[0])
    for i in range(n_blk):
        v = float(blk_peak[i])
        cur = (att_b * cur + (1.0 - att_b) * v) if v > cur else (rel_b * cur + (1.0 - rel_b) * v)
        env_b[i] = cur
    idx = np.linspace(0, n_blk - 1, len(x), dtype=np.float64)
    return np.interp(idx, np.arange(n_blk, dtype=np.float64), env_b)



def _dynamic_plosive_guard(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, bool]:
    """
    Surgical 20-150 Hz plosive (P/B/T mic air blast) suppressor.
    Ducks ONLY the sub-150 Hz band when low-band spike exceeds mid-band vocal energy.
    """
    nyq = 0.5 * sr
    sos_lo = signal.butter(3, min(155.0 / nyq, 0.45), btype="lowpass", output="sos")
    sos_mid = signal.butter(2, [min(250.0 / nyq, 0.4), min(3200.0 / nyq, 0.45)], btype="bandpass", output="sos")
    lo_band = signal.sosfiltfilt(sos_lo, audio, axis=1)
    mid_band = signal.sosfiltfilt(sos_mid, audio, axis=1)
    env_lo = _envelope_follower(0.5 * (lo_band[0] + lo_band[1]), sr, attack_ms=1.5, release_ms=40.0)
    env_mid = _envelope_follower(0.5 * (mid_band[0] + mid_band[1]), sr, attack_ms=5.0, release_ms=60.0) + 1e-12
    ratio = env_lo / env_mid
    excess = np.maximum(0.0, ratio - 1.35)
    if float(np.max(excess)) < 0.15:
        return audio, False
    duck = np.clip(1.0 / (1.0 + 1.8 * excess), 0.18, 1.0)
    out = (audio - lo_band) + lo_band * duck[None, :]
    return out, True


def _dynamic_vocal_soothe(audio: np.ndarray, sr: int, amount: float = 0.55) -> np.ndarray:
    """
    Soothe2-style 64-bit STFT Dynamic Spectral Resonance & Harshness Suppressor (1.8 - 7.5 kHz).
    Attenuates only sharp nasal/metallic resonance spikes relative to local spectral envelope.
    """
    if amount <= 0.02 or audio.shape[1] < 2048:
        return audio
    nperseg = 1024 if sr <= 48000 else 2048
    hop = nperseg // 4
    noverlap = nperseg - hop
    f, _, Z_l = signal.stft(audio[0], fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, _, Z_r = signal.stft(audio[1], fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    mag = 0.5 * (np.abs(Z_l) + np.abs(Z_r)) + 1e-18

    from scipy.ndimage import uniform_filter1d
    # Smooth across frequency (~5 bins) to get local spectral floor
    local_env = uniform_filter1d(mag, size=7, axis=0) + 1e-18
    band_mask = ((f >= 1800.0) & (f <= 7800.0))[:, None]
    spike_ratio = np.where(band_mask, mag / local_env, 1.0)
    thresh = 1.65 - 0.45 * amount
    excess = np.maximum(0.0, spike_ratio - thresh)
    gain_stft = np.clip(1.0 / (1.0 + excess * (0.9 + 1.6 * amount)), 0.35, 1.0)
    # Smooth gain over time (3 frames) to prevent musical noise
    gain_stft = uniform_filter1d(gain_stft, size=3, axis=1)

    _, x_l = signal.istft(Z_l * gain_stft, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, x_r = signal.istft(Z_r * gain_stft, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    n = audio.shape[1]
    out = np.vstack([x_l[:n], x_r[:n]]).astype(np.float64)
    if out.shape[1] < n:
        out = np.hstack([out, np.zeros((2, n - out.shape[1]), dtype=np.float64)])
    return out


def _low_mid_proximity_stabilizer(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Multiband low-mid (130-420 Hz) dynamic stabilizer: tames proximity boominess
    when the vocalist leans into the mic without thinning out quiet phrases.
    """
    nyq = 0.5 * sr
    lo = min(130.0 / nyq, 0.4)
    hi = min(420.0 / nyq, 0.45)
    if hi <= lo + 0.01:
        return audio
    sos = signal.butter(2, [lo, hi], btype="bandpass", output="sos")
    band = signal.sosfiltfilt(sos, audio, axis=1)
    mono_b = 0.5 * (band[0] + band[1])
    rms_b = float(np.sqrt(np.mean(mono_b ** 2) + 1e-18))
    env = _envelope_follower(mono_b, sr, attack_ms=10.0, release_ms=110.0)
    thr = rms_b * 1.15
    gr = np.where(env > thr, (thr + (env - thr) / 2.8) / (env + 1e-18), 1.0)
    return (audio - band) + band * np.clip(gr, 0.45, 1.0)[None, :]


def _analog_tube_vocal_exciter(audio: np.ndarray, sr: int, amount: float = 0.40) -> np.ndarray:
    """
    4x oversampled asymmetric tube + tape vocal harmonic exciter.
    Adds even-order (2nd harmonic) warmth and crisp upper-mid sheen with zero aliasing.
    """
    if amount <= 0.02:
        return audio
    nyq = 0.5 * sr
    sos_hi = signal.butter(2, min(1800.0 / nyq, 0.45), btype="highpass", output="sos")
    hi_band = signal.sosfilt(sos_hi, audio, axis=1)
    # 4x oversample for clean non-linear saturation
    up_l = signal.resample_poly(hi_band[0], 4, 1)
    up_r = signal.resample_poly(hi_band[1], 4, 1)
    drive = 1.0 + 2.2 * amount
    bias = 0.08 * amount
    sat_l = np.tanh(up_l * drive + bias) - np.tanh(bias)
    sat_r = np.tanh(up_r * drive + bias) - np.tanh(bias)
    ds_l = signal.resample_poly(sat_l, 1, 4)[: audio.shape[1]]
    ds_r = signal.resample_poly(sat_r, 1, 4)[: audio.shape[1]]
    sat = np.vstack([ds_l, ds_r])
    return audio + sat * (0.14 * amount)


def carve_dynamic_vocal_pocket_on_stems(
    stems: List[AudioStem],
    vocal_stems: List[str],
    sr: int,
    depth: float = 0.55,
) -> List[str]:
    """
    True Envelope-Following Sidechain Vocal Pocket (1.2 - 3.8 kHz):
    Computes the real vocal RMS envelope and dynamically carves ONLY the instrumental
    melody/pad/synth/guitar/keys stems while the vocalist is singing.
    """
    if not vocal_stems or depth <= 0.02:
        return []
    v_objs = [s for s in stems if s.name in vocal_stems and not s.diagnostics.is_empty]
    if not v_objs:
        return []
    min_len = min(s.audio.shape[1] for s in stems if not s.diagnostics.is_empty)
    if min_len < 1024:
        return []
    v_sum = np.zeros(min_len, dtype=np.float64)
    for v in v_objs:
        v_sum += 0.5 * (v.audio[0, :min_len] + v.audio[1, :min_len])
    v_env = _envelope_follower(v_sum, sr, attack_ms=12.0, release_ms=130.0)
    v_rms = float(np.sqrt(np.mean(v_sum ** 2) + 1e-18))
    # Normalized 0..1 sidechain trigger
    sc = np.clip((v_env - v_rms * 0.15) / (v_rms * 1.4 + 1e-12), 0.0, 1.0)

    nyq = 0.5 * sr
    sos_p = signal.butter(2, [min(1200.0 / nyq, 0.4), min(3800.0 / nyq, 0.45)], btype="bandpass", output="sos")
    carved = []
    target_roles = {"beat", "melody", "pad", "synth", "piano", "keys", "guitar_clean", "guitar_heavy", "strings", "brass", "arp", "pluck", "lead", "ethnic", "choir"}
    for st in stems:
        if st.locked or st.diagnostics.is_empty or st.name in vocal_stems:
            continue
        if st.role not in target_roles:
            continue
        seg = st.audio[:, :min_len]
        p_band = signal.sosfilt(sos_p, seg, axis=1)
        duck = 1.0 - (0.48 * depth) * sc
        st.audio[:, :min_len] = (seg - p_band) + p_band * duck[None, :]
        carved.append(st.name)
    if carved:
        return [f"Dinamik Vokal Cebi (1.2-3.8kHz Sidechain): {len(carved)} enstrüman vokal okurken otomatik yol verdi (%{int(depth*100)})."]
    return []

def process_vocal_recording_chain(
    stem: AudioStem,
    bpm: float = 140.0,
    key_str: str = "C minor",
    vocal_settings: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Full 64-bit float Vocal Studio Chain for true vocal recordings:
    1. 90Hz Sub-Rumble HPF
    2. Key-Aware Auto-Tune + Melodyne Note-Blob Edits (Formant Preserving)
    3. Automatic Vocal Ride (Leveling Automation)
    4. Adaptive Noise & Breath Gate
    5. Room Boxiness / Mud Dynamic Clean (260-500 Hz)
    6. Dynamic Sibilance De-Esser (4.5 - 9.5 kHz)
    7. Dual-Stage Opto+FET Compression + Parallel NY Crush
    8. Warmth, Presence (3.2kHz) & Air (11.5kHz) EQ
    9. Stereo Doubler / Harmony Layer & Tempo-Synced Slap Space
    """
    if stem.locked or stem.diagnostics.is_empty:
        return []

    cfg = vocal_settings or {}
    autotune_on = bool(cfg.get("autotune_enabled", False))
    retune_ms = float(np.clip(cfg.get("retune_speed_ms", 20.0), 0.0, 100.0))
    humanize = float(np.clip(cfg.get("humanize", 0.25), 0.0, 1.0))
    formant_st = float(np.clip(cfg.get("formant_shift_st", 0.0), -6.0, 6.0))
    formant_keep = bool(cfg.get("formant_preserve", True))
    _edits_by_stem = cfg.get("melodyne_edits_by_stem") or {}
    melodyne_edits = _edits_by_stem.get(stem.name) or (cfg.get("melodyne_edits") if stem.role == "vocal_lead" else {}) or {}
    auto_melodyne_all = bool(cfg.get("melodyne_auto_all", False))

    vocal_ride = float(np.clip(cfg.get("vocal_ride", 0.45), 0.0, 1.0))
    boxiness_clean = float(np.clip(cfg.get("boxiness_clean", 0.40), 0.0, 1.0))
    deesser_amt = float(np.clip(cfg.get("deesser_amount", 0.55), 0.0, 1.0))
    deesser_freq = float(np.clip(cfg.get("deesser_freq", 6800.0), 4500.0, 9500.0))
    breath_gate = float(np.clip(cfg.get("breath_gate", 0.45), 0.0, 1.0))
    comp_amt = float(np.clip(cfg.get("vocal_comp", 0.55), 0.0, 1.0))
    crush_amt = float(np.clip(cfg.get("vocal_crush", 0.25), 0.0, 1.0))
    presence_amt = float(np.clip(cfg.get("vocal_presence", 0.55), 0.0, 1.0))
    air_amt = float(np.clip(cfg.get("vocal_air", 0.50), 0.0, 1.0))
    doubler_amt = float(np.clip(cfg.get("vocal_doubler", 0.25), 0.0, 1.0))
    harmony_mode = str(cfg.get("harmony_mode", "none"))
    space_amt = float(np.clip(cfg.get("vocal_space", 0.30), 0.0, 1.0))
    soothe_amt = float(np.clip(cfg.get("vocal_soothe", 0.50), 0.0, 1.0))
    tube_amt = float(np.clip(cfg.get("vocal_tube", 0.40), 0.0, 1.0))
    plosive_on = bool(cfg.get("plosive_guard", True))
    ducking_space = bool(cfg.get("ducking_space", True))

    sr = max(8000, int(stem.sr))
    y = stem.audio.astype(np.float64, copy=True)
    logs: List[str] = []
    _tel = {"deess_db": 0.0, "comp_gr_db": 0.0, "dereverb_pct": int(round(float(np.clip(cfg.get("vocal_dereverb", 0.40), 0.0, 1.0)) * 100)), "breaths_tamed": 0}
    v_role = stem.role if stem.role in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib") else "vocal_lead"

    # Role-tailored vocal chain tuning (never mix Back/Double/Adlib like Lead Vocal!)
    hpf_hz = 90.0
    if v_role == "vocal_double":
        hpf_hz = 140.0
        presence_amt *= 0.25
        air_amt *= 0.45
        deesser_amt = min(1.0, deesser_amt * 1.25)
        comp_amt = max(comp_amt, 0.72)
        space_amt *= 0.20
        doubler_amt = 0.0
        harmony_mode = "none"
    elif v_role == "vocal_harmony":
        hpf_hz = 160.0
        presence_amt *= 0.20
        air_amt *= 0.35
        deesser_amt = min(1.0, deesser_amt * 1.20)
        space_amt = min(1.0, space_amt * 1.45 + 0.15)
        doubler_amt = 0.0
        harmony_mode = "none"
    elif v_role == "vocal_adlib":
        hpf_hz = 260.0
        tube_amt = min(1.0, tube_amt * 1.35 + 0.15)
        space_amt = min(1.0, space_amt * 1.65 + 0.20)
        doubler_amt = 0.0
        harmony_mode = "none"

    # -2. Headphone De-Bleed (Phase-aligned beat bleed subtraction)
    debleed_amt = float(np.clip(cfg.get("vocal_debleed", 0.0), 0.0, 1.0))
    beat_ref = cfg.get("beat_ref_audio")
    if debleed_amt > 0.03 and beat_ref is not None:
        y, dbl_log = apply_headphone_debleed(y, beat_ref, sr, strength=debleed_amt)
        if dbl_log:
            logs.append(dbl_log)

    # -1b. Word/Syllable-level Clip Gain Automation Curve
    clip_pts = cfg.get("vocal_clip_gain_points") or []
    if isinstance(clip_pts, list) and len(clip_pts) >= 1:
        y, cg_cnt = apply_clip_gain_envelope(y, sr, clip_pts)
        if cg_cnt > 0:
            logs.append(f"Kelime/Hece Kazanç Eğrisi: {cg_cnt} noktalı manuel seviye otomasyonu uygulandı")

    # -1. Surgical RX-Style Spot Repairs (user-clicked sibilance/plosive/breath markers)
    spot_repairs = cfg.get("vocal_spot_repairs") or []
    if isinstance(spot_repairs, list) and spot_repairs:
        rep_cnt = 0
        for rep in spot_repairs:
            t_r = float(rep.get("time_sec", -1.0))
            r_type = str(rep.get("type", ""))
            if t_r < 0.0:
                continue
            c_idx = int(round(t_r * sr))
            hw = int(0.055 * sr)
            s_i = max(0, c_idx - hw)
            e_i = min(y.shape[1], c_idx + hw)
            if e_i - s_i < 64:
                continue
            seg = y[:, s_i:e_i].copy()
            if r_type == "sibilance":
                sos_hs = signal.butter(2, min(4500.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
                hi = signal.sosfilt(sos_hs, seg, axis=1)
                seg = (seg - hi) + hi * 0.35
            elif r_type == "plosive":
                sos_lp = signal.butter(3, min(145.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
                seg = signal.sosfilt(sos_lp, seg, axis=1)
            elif r_type == "breath":
                seg = seg * 0.25
            fade = min(64, (e_i - s_i) // 4)
            w_m = np.ones(e_i - s_i, dtype=np.float64)
            if fade > 2:
                w_m[:fade] = np.linspace(0.0, 1.0, fade)
                w_m[-fade:] = np.linspace(1.0, 0.0, fade)
            y[:, s_i:e_i] = y[:, s_i:e_i] * (1.0 - w_m[None, :]) + seg * w_m[None, :]
            rep_cnt += 1
        if rep_cnt:
            logs.append(f"RX Noktasal Vokal Onarımı: {rep_cnt} işaretli bölge temizlendi")

    # 0. Mouth De-Click & Spectral De-Reverb (room cleanup before compression!)
    declick_amt = float(np.clip(cfg.get("vocal_declick", 0.50), 0.0, 1.0))
    dereverb_amt = float(np.clip(cfg.get("vocal_dereverb", 0.40), 0.0, 1.0))
    if declick_amt > 0.05 or dereverb_amt > 0.05:
        y, dc_logs = apply_mouth_declick_and_dereverb(y, sr, declick_amt=declick_amt, dereverb_amt=dereverb_amt)
        logs.extend(dc_logs)
    mmse_amt = float(np.clip(cfg.get("vocal_mmse_clean", 0.35), 0.0, 1.0))
    if mmse_amt > 0.05:
        y, mmse_log = apply_neural_grade_vocal_clean(y, sr, strength=mmse_amt)
        if mmse_log:
            logs.append(mmse_log)

    # 0b. Microphone & Preamp Modeling Profile
    mic_profile = str(cfg.get("vocal_mic_model", "none") or "none").lower()
    if mic_profile not in ("none", ""):
        y, mic_log = apply_mic_modeling_profile(y, sr, profile=mic_profile)
        if mic_log:
            logs.append(mic_log)

    # 1. Role-specific Sub-rumble HPF + Plosive P/B Guard
    sos_hp = signal.butter(4, min(hpf_hz / (0.5 * sr), 0.45), btype="highpass", output="sos")
    y = signal.sosfiltfilt(sos_hp, y, axis=1)
    if v_role == "vocal_adlib":
        sos_lp = signal.butter(2, min(6800.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
        y = signal.sosfiltfilt(sos_lp, y, axis=1)
    if plosive_on:
        y, plos_hit = _dynamic_plosive_guard(y, sr)
        if plos_hit:
            logs.append("Plosive (P/B patlama) dinamik koruması uygulandı")

    # 2. Key-Aware Auto-Tune + Melodyne Note Edits
    y, pitch_logs = apply_melodyne_and_autotune(
        y,
        sr,
        key_str=key_str,
        autotune_enabled=autotune_on,
        retune_speed_ms=retune_ms,
        humanize=humanize,
        formant_shift_st=formant_st,
        formant_preserve=formant_keep,
        melodyne_edits=melodyne_edits,
        auto_melodyne_all=auto_melodyne_all,
        role=v_role,
        freehand_curves=cfg.get("melodyne_freehand_curves") or [],
    )
    logs.extend(pitch_logs)

    # 3. Automatic Vocal Ride (Leveling before compression)
    if vocal_ride > 0.02:
        mono = 0.5 * (y[0] + y[1])
        env_slow = _envelope_follower(mono, sr, attack_ms=45.0, release_ms=220.0)
        active = env_slow > (float(np.max(env_slow)) * 0.08 + 1e-12)
        if np.any(active):
            target_lvl = float(np.median(env_slow[active]))
            ride_gain = np.where(active, (target_lvl / (env_slow + 1e-12)) ** (0.55 * vocal_ride), 1.0)
            y = y * np.clip(ride_gain, 0.55, 1.75)[None, :]
            logs.append(f"Otomatik Vokal Ride uygulandı (%{int(vocal_ride*100)})")

    # 4. Adaptive Breath & Noise Gate
    if breath_gate > 0.02:
        mono = 0.5 * (y[0] + y[1])
        rms_global = float(np.sqrt(np.mean(mono ** 2) + 1e-18))
        env = _envelope_follower(mono, sr, attack_ms=8.0, release_ms=160.0)
        thresh = rms_global * (0.04 + 0.14 * breath_gate)
        ratio_gate = 1.0 - 0.85 * breath_gate
        gain_g = np.where(env < thresh, ratio_gate + (1.0 - ratio_gate) * (env / (thresh + 1e-18)), 1.0)
        y = y * np.clip(gain_g, 0.12, 1.0)[None, :]
        logs.append(f"Nefes & dip gürültü kapısı (%{int(breath_gate*100)})")

    # 5. Room Boxiness Clean + Low-Mid Proximity Stabilizer + Soothe2 Dynamic De-Harsher
    if boxiness_clean > 0.02:
        y = _biquad_peaking(y, sr, 320.0, -3.5 * boxiness_clean, q=1.4)
        y = _low_mid_proximity_stabilizer(y, sr)
        logs.append(f"Oda/kutu rezonansı & yakınlık kontrolü (%{int(boxiness_clean*100)})")
    if soothe_amt > 0.02:
        y = _dynamic_vocal_soothe(y, sr, amount=soothe_amt)
        logs.append(f"Dinamik Spektral Sertlik Avcısı (Soothe %{int(soothe_amt*100)})")

    # 5b. Smart De-Breath (-11 dB natural breath control) & Adaptive Formant EQ
    smart_debreath = float(np.clip(cfg.get("vocal_debreath", cfg.get("vocal_debreath_strength", 0.65)), 0.0, 1.0))
    if smart_debreath > 0.05:
        y, nb = apply_smart_debreath(y, sr, attenuation_db=-11.0, strength=smart_debreath)
        if nb > 0:
            _tel["breaths_tamed"] += int(nb)
            logs.append(f"Akıllı De-Breath: {nb} nefes kesiti -11 dB yumuşatıldı (doğal his korundu)")
    if bool(cfg.get("vocal_adaptive_eq", True)):
        y, aeq_note = apply_adaptive_formant_vocal_eq(y, sr, role=v_role, amount=0.55)
        if aeq_note:
            logs.append(aeq_note)

    # 6. Dynamic Sibilance De-Esser
    if deesser_amt > 0.02 and deesser_freq < sr * 0.45:
        lo_sib = max(3500.0, deesser_freq - 1400.0) / (0.5 * sr)
        hi_sib = min(sr * 0.46, deesser_freq + 1800.0) / (0.5 * sr)
        if hi_sib > lo_sib + 0.02:
            sos_sib = signal.butter(3, [lo_sib, hi_sib], btype="bandpass", output="sos")
            sib_band = signal.sosfilt(sos_sib, y, axis=1)
            sib_mono = 0.5 * (sib_band[0] + sib_band[1])
            wide_mono = 0.5 * (y[0] + y[1])
            env_sib = _envelope_follower(sib_mono, sr, attack_ms=1.5, release_ms=45.0)
            env_wide = _envelope_follower(wide_mono, sr, attack_ms=15.0, release_ms=120.0) + 1e-12
            sib_ratio = env_sib / env_wide
            sib_base = float(np.clip(cfg.get("vocal_deesser_thresh", 0.38), 0.15, 0.70))
            sib_thresh = sib_base - 0.18 * deesser_amt
            excess = np.maximum(0.0, sib_ratio - sib_thresh)
            sib_gain = np.clip(1.0 - excess * (1.2 + 1.8 * deesser_amt), 0.25, 1.0)
            _tel["deess_db"] = float(round(abs(20.0 * float(np.log10(max(1e-4, float(np.min(sib_gain)))))), 1))
            y = (y - sib_band) + sib_band * sib_gain[None, :]
            logs.append(f"Dinamik De-Esser @ {int(deesser_freq)}Hz (%{int(deesser_amt*100)})")

    # 7. Dual-Stage Opto + FET Compression
    if comp_amt > 0.02:
        mono = 0.5 * (y[0] + y[1])
        rms_g = float(np.sqrt(np.mean(mono ** 2) + 1e-18))
        env_opto = _envelope_follower(mono, sr, attack_ms=18.0, release_ms=150.0)
        thr_opto = rms_g * (1.15 - 0.45 * comp_amt)
        gr_opto = np.where(env_opto > thr_opto, (thr_opto + (env_opto - thr_opto) / (1.0 + 2.5 * comp_amt)) / (env_opto + 1e-18), 1.0)
        y = y * np.clip(gr_opto, 0.35, 1.0)[None, :]
        mono2 = 0.5 * (y[0] + y[1])
        env_fet = _envelope_follower(mono2, sr, attack_ms=3.0, release_ms=55.0)
        thr_fet = rms_g * (1.6 - 0.5 * comp_amt)
        gr_fet = np.where(env_fet > thr_fet, (thr_fet + (env_fet - thr_fet) / (1.0 + 3.5 * comp_amt)) / (env_fet + 1e-18), 1.0)
        y = y * np.clip(gr_fet, 0.40, 1.0)[None, :]
        rms_after = float(np.sqrt(np.mean((0.5 * (y[0] + y[1])) ** 2) + 1e-18))
        if rms_after > 1e-9:
            y *= np.clip(rms_g / rms_after, 0.85, 1.45)
        _min_gr = float(min(np.min(gr_opto), np.min(gr_fet)))
        _tel["comp_gr_db"] = float(round(abs(20.0 * float(np.log10(max(1e-4, _min_gr)))), 1))
        logs.append(f"Çift kademeli Opto+FET kompresör (%{int(comp_amt*100)})")

    # 7b. Parallel NY Vocal Crush
    if crush_amt > 0.02:
        mono_c = 0.5 * (y[0] + y[1])
        rms_c = float(np.sqrt(np.mean(mono_c ** 2) + 1e-18))
        env_c = _envelope_follower(mono_c, sr, attack_ms=2.0, release_ms=65.0)
        thr_c = rms_c * 0.45
        gr_c = np.where(env_c > thr_c, (thr_c + (env_c - thr_c) / 7.5) / (env_c + 1e-18), 1.0)
        crushed = np.tanh((y * np.clip(gr_c, 0.15, 1.0)[None, :]) * 1.8) * 0.65
        y = y + crushed * (0.40 * crush_amt)
        logs.append(f"Paralel NY Vokal Crush (%{int(crush_amt*100)})")

    # 8. Analog 4x OS Tube Exciter + Presence (3.2kHz) & Silk Air (11.5kHz) EQ
    if tube_amt > 0.02:
        y = _analog_tube_vocal_exciter(y, sr, amount=tube_amt)
        logs.append(f"4x OS Analog Tüp Vokal Sıcaklığı (%{int(tube_amt*100)})")
    y = _biquad_peaking(y, sr, 3200.0, (presence_amt - 0.25) * 4.2, q=1.0)
    y = _biquad_high_shelf(y, sr, 11500.0, (air_amt - 0.20) * 4.5)

    # 9. Stereo Vocal Doubler & Harmony Layer
    if doubler_amt > 0.02:
        d_l = max(1, int(0.011 * sr))
        d_r = max(1, int(0.016 * sr))
        dbl = np.zeros_like(y)
        if d_l < y.shape[1]:
            dbl[0, d_l:] = y[0, :-d_l]
        if d_r < y.shape[1]:
            dbl[1, d_r:] = y[1, :-d_r]
        # Warm filter on doubles so center stays crisp
        dbl = _biquad_high_shelf(dbl, sr, 5500.0, -3.5)
        y = y + dbl * (0.35 * doubler_amt)
        logs.append(f"Stereo Vokal Doubler (%{int(doubler_amt*100)})")

    if harmony_mode and harmony_mode != "none":
        y, h_log = generate_polyphonic_chord_harmonies(y, sr, key_str=key_str, mode=harmony_mode, wet=0.28, chord_timeline=cfg.get("chord_timeline"))
        if h_log:
            logs.append(h_log)

    # 9b. Ghost Reverse Reverb Pre-Swell on major vocal entrances (Lead only)
    swell_amt = float(np.clip(cfg.get("vocal_reverse_swell", 0.30), 0.0, 1.0))
    if v_role == "vocal_lead" and swell_amt > 0.02:
        y, n_swells = apply_ghost_reverse_swell(y, sr, amount=swell_amt)
        if n_swells > 0:
            logs.append(f"Ghost Reverse Reverb Swell: {n_swells} vokal girişine ters yankı yükselişi eklendi")

    # 10. Eventide MicroShift (for Back/Double) + 4-Channel Hadamard FDN Plate/Hall Reverb
    if v_role in ("vocal_harmony", "vocal_double"):
        y = apply_microshift_stereo_widener(
            y, sr,
            cents=10.0 if v_role == "vocal_harmony" else 7.0,
            delay_ms=12.0 if v_role == "vocal_harmony" else 8.5,
            wet=0.45 if v_role == "vocal_harmony" else 0.30,
        )
        logs.append(f"MicroShift Stereo Genişletme ({'+/-10 cent' if v_role == 'vocal_harmony' else '+/-7 cent'})")
    if space_amt > 0.02:
        y, rev_log = apply_fdn_plate_hall_reverb(y, sr, bpm=bpm, role=v_role, space_amt=space_amt, ducking=ducking_space)
        if rev_log:
            logs.append(rev_log)

    # Role-specific Final Polish (distinct acoustic space per vocal class!)
    if v_role in ("vocal_harmony", "vocal_double", "vocal_adlib"):
        mid = 0.5 * (y[0] + y[1])
        side = 0.5 * (y[0] - y[1])
        mid_rms = float(np.sqrt(np.mean(mid ** 2) + 1e-18))
        side_rms = float(np.sqrt(np.mean(side ** 2) + 1e-18))
        if side_rms < mid_rms * 0.06:
            d_haas = max(1, int((0.014 if v_role == "vocal_harmony" else 0.011) * sr))
            d_cho = max(1, int(0.023 * sr))
            ap_b, ap_a = signal.butter(2, [min(320.0 / (0.5 * sr), 0.4), min(6500.0 / (0.5 * sr), 0.45)], btype="bandpass")
            side_src = signal.lfilter(ap_b, ap_a, mid)
            w_amt = 0.42 if v_role == "vocal_harmony" else (0.30 if v_role == "vocal_double" else 0.46)
            l_wet = np.zeros_like(mid)
            r_wet = np.zeros_like(mid)
            if d_haas < len(mid):
                l_wet[d_haas:] += side_src[:-d_haas] * w_amt
                r_wet[:-d_haas] += -side_src[d_haas:] * (w_amt * 0.9)
            if d_cho < len(mid):
                t_mod = np.arange(len(mid), dtype=np.float64) / float(sr)
                lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.65 * t_mod)
                l_wet[d_cho:] += side_src[:-d_cho] * (w_amt * 0.55) * lfo[d_cho:]
                r_wet[d_cho:] -= side_src[:-d_cho] * (w_amt * 0.55) * (1.0 - lfo[d_cho:])
            y = np.vstack([mid + l_wet, mid + r_wet])
        else:
            w_mult = 1.45 if v_role == "vocal_harmony" else (1.18 if v_role == "vocal_double" else 1.35)
            y = np.vstack([mid + side * w_mult, mid - side * w_mult])

        if v_role == "vocal_harmony":
            y = _biquad_peaking(y, sr, 2800.0, -3.0, q=1.1)
            y = _biquad_high_shelf(y, sr, 9500.0, -2.0)
            y *= 0.67
            logs.append("Back Vokal / Harmoni: 160Hz HPF, -3dB vokal cebi, kadife tiz & geniş stereo (-3.5 dB)")
        elif v_role == "vocal_double":
            y = _biquad_peaking(y, sr, 2800.0, -2.5, q=1.1)
            y *= 0.60
            logs.append("Double / Çift Kayıt: 140Hz HPF, sıkı 5:1 destek kompresyonu, -2.5dB presence & kuru kalınlık (-4.5 dB)")
        elif v_role == "vocal_adlib":
            y = _biquad_peaking(y, sr, 1600.0, 2.0, q=1.2)
            y *= 0.75
            logs.append("Adlib / Hype Vokal: 260Hz-6.8kHz radyo/telefon bandı, sıcak drive & stereo throw (-2.5 dB)")

    # Silent internal reinforcement when vocal dynamics/sibilance/color demand extra headroom
    if _tel.get("deess_db", 0.0) > 7.0:
        y = silently_augment_if_needed(y, sr, "deesser", wet_mix=0.35)
    if _tel.get("comp_gr_db", 0.0) > 8.0:
        y = silently_augment_if_needed(y, sr, "compressor_fet", wet_mix=0.30)
    if tube_amt > 0.72:
        y = silently_augment_if_needed(y, sr, "saturator_tube", wet_mix=0.30)
    stem.audio = y
    setattr(stem, 'vocal_telemetry', _tel)
    stem.decision_log.extend(logs)
    return logs


def analyze_vocal_repair_hotspots(
    stem: AudioStem,
    sib_thresh: float = 0.55,
    plo_thresh: float = 0.65,
    breath_thresh: float = 0.38,
) -> Dict[str, Any]:
    """
    Scans a vocal stem for RX-style spot repair hotspots:
    - Sibilance (S/Ş > 4.5 kHz)
    - Plosive (P/B < 130 Hz)
    - Breath (unvoiced air intake)
    Returns downsampled waveform peaks + color-coded markers.
    """
    mono = 0.5 * (stem.audio[0] + stem.audio[1])
    sr = max(8000, int(stem.sr))
    dur = len(mono) / float(sr)
    n_pts = 240
    blk = max(1, len(mono) // n_pts)
    peaks = [
        round(float(np.max(np.abs(mono[i * blk : min(len(mono), (i + 1) * blk)]))), 4)
        for i in range(n_pts)
        if i * blk < len(mono)
    ]

    markers: List[Dict[str, Any]] = []
    if len(mono) < 2048:
        return {"duration_sec": round(dur, 2), "waveform_peaks": peaks, "markers": markers}

    sos_sib = signal.butter(2, min(4800.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
    sos_plo = signal.butter(2, min(130.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
    sib_b = np.abs(signal.sosfilt(sos_sib, mono))
    plo_b = np.abs(signal.sosfilt(sos_plo, mono))

    win = max(128, int(0.06 * sr))  # 60ms hop
    n_w = len(mono) // win
    rms_tot = np.array([float(np.sqrt(np.mean(mono[i*win:(i+1)*win]**2) + 1e-18)) for i in range(n_w)])
    rms_sib = np.array([float(np.sqrt(np.mean(sib_b[i*win:(i+1)*win]**2) + 1e-18)) for i in range(n_w)])
    rms_plo = np.array([float(np.sqrt(np.mean(plo_b[i*win:(i+1)*win]**2) + 1e-18)) for i in range(n_w)])

    med_tot = float(np.median(rms_tot[rms_tot > np.max(rms_tot) * 0.03])) if np.any(rms_tot > np.max(rms_tot) * 0.03) else float(np.max(rms_tot))
    if med_tot < 1e-5:
        return {"duration_sec": float(round(dur, 2)), "waveform_peaks": peaks, "markers": markers}
    for i in range(n_w):
        t_sec = float(round((i + 0.5) * win / float(sr), 2))
        if float(rms_tot[i]) < med_tot * 0.03:
            continue
        if float(rms_sib[i]) > float(rms_tot[i]) * float(sib_thresh) and float(rms_sib[i]) > med_tot * 0.22:
            markers.append({"time_sec": t_sec, "type": "sibilance", "severity": float(round(min(1.0, float(rms_sib[i]) / (float(rms_tot[i]) + 1e-9)), 2))})
        elif float(rms_plo[i]) > float(rms_tot[i]) * float(plo_thresh) and float(rms_plo[i]) > med_tot * 0.32:
            markers.append({"time_sec": t_sec, "type": "plosive", "severity": float(round(min(1.0, float(rms_plo[i]) / (float(rms_tot[i]) + 1e-9)), 2))})
        elif float(rms_tot[i]) < med_tot * float(breath_thresh) and float(rms_sib[i]) > float(rms_plo[i]) * 1.35:
            markers.append({"time_sec": t_sec, "type": "breath", "severity": 0.6})
    return {"duration_sec": round(dur, 2), "waveform_peaks": peaks, "markers": markers[:60]}


def apply_clip_gain_envelope(
    audio: np.ndarray,
    sr: int,
    points: List[Dict[str, Any]],
) -> Tuple[np.ndarray, int]:
    """
    Applies a smooth piecewise-linear dB gain automation curve across the vocal timeline
    so users can boost quiet syllables or tame loud words manually.
    """
    if not points or audio.shape[1] < 64:
        return audio, 0
    valid_pts = []
    for p in points:
        try:
            t_s = float(p.get("time_sec", -1.0))
            g_db = float(np.clip(p.get("gain_db", 0.0), -18.0, 18.0))
            if t_s >= 0.0:
                valid_pts.append((t_s, g_db))
        except Exception:
            continue
    if not valid_pts:
        return audio, 0
    valid_pts.sort(key=lambda x: x[0])
    dur = audio.shape[1] / float(sr)
    xs = [0.0] + [min(dur, p[0]) for p in valid_pts] + [dur]
    ys = [valid_pts[0][1]] + [p[1] for p in valid_pts] + [valid_pts[-1][1]]
    t_axis = np.linspace(0.0, dur, audio.shape[1], dtype=np.float64)
    db_curve = np.interp(t_axis, xs, ys)
    lin_curve = 10.0 ** (db_curve / 20.0)
    return audio * lin_curve[None, :], len(valid_pts)


def generate_vocal_harmony_tracks(
    audio: np.ndarray,
    sr: int,
    key_str: str = "C minor",
    intervals: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Generates scale-aware, formant-preserved individual harmony stems from a single Lead Vocal.
    Supported intervals: 'third_up', 'fifth_up', 'octave_down', 'octave_up'.
    """
    if audio.shape[1] < 2048:
        return []
    req = intervals or ["third_up", "fifth_up", "octave_down"]
    mono = 0.5 * (audio[0] + audio[1])
    _, is_minor, scale_pcs = _parse_key_scale(key_str)
    times, f0_src, _ = _track_f0_yin(mono, sr, hop_sec=0.010)
    if not np.any(f0_src > 0.0):
        return []

    midi_src = np.where(f0_src > 0.0, 69.0 + 12.0 * np.log2(np.maximum(f0_src, 1e-6) / 440.0), 0.0)
    scale_sorted = sorted(list(scale_pcs))

    def _diatonic_shift(midi_val: float, degree_steps: int) -> float:
        if midi_val <= 0.0:
            return 0.0
        nearest = _nearest_scale_midi(midi_val, scale_pcs)
        pc = nearest % 12
        octv = nearest // 12
        idx = scale_sorted.index(pc) if pc in scale_sorted else 0
        new_idx = idx + degree_steps
        oct_delta = new_idx // len(scale_sorted)
        rem_idx = new_idx % len(scale_sorted)
        return float((octv + oct_delta) * 12 + scale_sorted[rem_idx])

    spec_map = {
        "third_up": ("+3. Üçlü Armoni", 2, -0.45, 11.0, 0.72),
        "fifth_up": ("+5. Beşli Armoni", 4, 0.45, 17.0, 0.65),
        "octave_down": ("-1 Oktav Kalın", -7, 0.0, 8.0, 0.68),
        "octave_up": ("+1 Oktav İnce", 7, 0.25, 14.0, 0.55),
    }

    results: List[Dict[str, Any]] = []
    for iv in req:
        if iv not in spec_map:
            continue
        label, deg_step, pan, delay_ms, gain_sc = spec_map[iv]
        f0_tgt = np.zeros_like(f0_src)
        for k in range(len(midi_src)):
            if midi_src[k] > 0.0:
                tgt_m = _diatonic_shift(midi_src[k], deg_step)
                f0_tgt[k] = 440.0 * (2.0 ** ((tgt_m - 69.0) / 12.0))

        shifted = _psola_pitch_shift_contour(
            audio, sr, times, f0_src, f0_tgt,
            formant_shift_st=0.0, formant_preserve=True,
        )
        d_samp = max(1, int(delay_ms * 0.001 * sr))
        if d_samp < shifted.shape[1]:
            shifted = np.concatenate([np.zeros((2, d_samp)), shifted[:, :-d_samp]], axis=1)
        shifted = _biquad_high_shelf(shifted, sr, 6500.0, -2.5) * gain_sc
        theta = (pan + 1.0) * (np.pi * 0.25)
        m_sh = 0.5 * (shifted[0] + shifted[1])
        stereo_sh = np.vstack([m_sh * np.cos(theta) * 1.3, m_sh * np.sin(theta) * 1.3])
        results.append({"id": iv, "label": label, "audio": stereo_sh})
    return results


def comp_vocal_takes_by_regions(
    takes_audio: List[np.ndarray],
    sr: int,
    regions: List[Dict[str, Any]],
) -> Tuple[np.ndarray, str]:
    """
    Splices user-selected time regions from multiple vocal takes into a single Lead Vocal
    using 20ms equal-power cosine crossfades and RMS level matching across takes.
    """
    if not takes_audio:
        return np.zeros((2, sr), dtype=np.float64), "Take bulunamadı"
    n_tot = max(t.shape[1] for t in takes_audio)
    padded = []
    rms_list = []
    for t in takes_audio:
        if t.shape[1] < n_tot:
            pad_w = n_tot - t.shape[1]
            t_p = np.pad(t, ((0, 0), (0, pad_w)))
        else:
            t_p = t[:, :n_tot].copy()
        m = 0.5 * (t_p[0] + t_p[1])
        r = float(np.sqrt(np.mean(m ** 2) + 1e-18))
        rms_list.append(r)
        padded.append(t_p)

    ref_rms = max(rms_list[0], 1e-6)
    for idx in range(1, len(padded)):
        if rms_list[idx] > 1e-6:
            scale = float(np.clip(ref_rms / rms_list[idx], 0.55, 1.8))
            padded[idx] *= scale

    out = padded[0].copy()
    xfade = max(32, int(0.020 * sr))
    applied = 0
    for reg in regions:
        t_idx = int(reg.get("take_index", 0))
        if t_idx < 0 or t_idx >= len(padded):
            continue
        s_i = max(0, int(round(float(reg.get("start_sec", 0.0)) * sr)))
        e_i = min(n_tot, int(round(float(reg.get("end_sec", 0.0)) * sr)))
        if e_i <= s_i + 16:
            continue
        seg = padded[t_idx][:, s_i:e_i]
        seg_len = e_i - s_i
        w = np.ones(seg_len, dtype=np.float64)
        fl = min(xfade, seg_len // 3)
        if fl > 2:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fl)))
            w[:fl] = ramp
            w[-fl:] = ramp[::-1]
        out[:, s_i:e_i] = out[:, s_i:e_i] * (1.0 - w[None, :]) + seg * w[None, :]
        applied += 1

    return out, f"Take Comping tamamlandı ({len(padded)} take üzerinden {applied} bölge birleştirildi)"


def apply_mic_modeling_profile(
    audio: np.ndarray,
    sr: int,
    profile: str = "none",
) -> Tuple[np.ndarray, str]:
    """
    Applies classic studio condenser/dynamic microphone & transformer preamp modeling curves:
    - neumann_u87: Warm low-mid body + 3.5kHz midrange presence + smooth 10kHz air
    - sony_c800g: Pop/Hip-Hop glassy top-end sheen (+3.2dB @ 11kHz) + tight low-mid
    - shure_sm7b: Broadcast dynamic warmth (+2.5dB @ 220Hz, +2dB @ 4.5kHz) + transformer punch
    - akg_c414: Crisp open transient clarity (+2dB @ 7kHz)
    - telefunken_u47: Vintage tube thickness (+2.2dB @ 160Hz, subtle 2nd-harmonic warmth)
    """
    p = profile.lower().strip()
    if p in ("none", "", "bypass"):
        return audio, ""
    y = audio.astype(np.float64, copy=True)
    if p == "neumann_u87":
        y = _biquad_peaking(y, sr, 240.0, 1.5, q=0.9)
        y = _biquad_peaking(y, sr, 3500.0, 2.4, q=1.1)
        y = _biquad_high_shelf(y, sr, 10500.0, 1.8)
        lbl = "Neumann U87 Ai"
    elif p == "sony_c800g":
        y = _biquad_peaking(y, sr, 320.0, -1.2, q=1.1)
        y = _biquad_peaking(y, sr, 4200.0, 1.8, q=1.0)
        y = _biquad_high_shelf(y, sr, 11000.0, 3.2)
        lbl = "Sony C-800G"
    elif p == "shure_sm7b":
        y = _biquad_peaking(y, sr, 210.0, 2.5, q=0.85)
        y = _biquad_peaking(y, sr, 4500.0, 2.2, q=1.1)
        y = np.tanh(y * 1.15) / np.tanh(1.15)
        lbl = "Shure SM7B + Neve 1073"
    elif p == "akg_c414":
        y = _biquad_peaking(y, sr, 7200.0, 2.3, q=1.0)
        y = _biquad_high_shelf(y, sr, 12000.0, 2.0)
        lbl = "AKG C414 XLII"
    elif p == "telefunken_u47":
        y = _biquad_peaking(y, sr, 165.0, 2.2, q=0.85)
        y = _biquad_peaking(y, sr, 2600.0, 1.6, q=1.0)
        y = np.tanh(y * 1.22) / np.tanh(1.22)
        lbl = "Telefunken U47 Tube"
    else:
        return audio, ""
    return y, f"Mikrofon Modelleme uygulandı: {lbl}"


def analyze_polyphonic_vocal_notes(
    audio: np.ndarray,
    sr: int,
    key_str: str = "C minor",
) -> Dict[str, Any]:
    """
    Polyphonic (Multi-F0) Vocal Note Analysis:
    Extracts primary melody notes via YIN, notches out primary harmonics (f0..3*f0),
    and runs a secondary YIN pass to detect simultaneous 2nd-voice harmony notes.
    """
    base = analyze_vocal_melodyne_notes(audio, sr, key_str=key_str)
    mono = 0.5 * (audio[0] + audio[1])
    if len(mono) < 4096:
        base["poly_notes"] = []
        return base

    times, f0_1, _ = _track_f0_yin(mono, sr, hop_sec=0.015)
    # Subtract harmonic comb of primary voice per frame to reveal 2nd harmony voice
    residual = mono.copy()
    hop = max(64, int(round(sr * 0.015)))
    win = max(512, min(2048, int(round(sr * 0.036))))
    n_frames = min(len(times), 1 + (len(mono) - win) // hop)
    for i in range(n_frames):
        f1 = float(f0_1[i])
        if f1 < 65.0 or f1 > 800.0:
            continue
        s = i * hop
        seg = residual[s : s + win].copy()
        for h_k in (1, 2, 3):
            fk = f1 * h_k
            if fk < sr * 0.44:
                b_n, a_n = signal.iirnotch(fk, Q=12.0, fs=sr)
                seg = signal.lfilter(b_n, a_n, seg)
        residual[s : s + win] = 0.5 * residual[s : s + win] + 0.5 * seg

    _, _, scale_pcs = _parse_key_scale(key_str)
    times2, f0_2, conf2 = _track_f0_yin(residual, sr, hop_sec=0.015)
    poly_notes: List[Dict[str, Any]] = []
    cur_s: Optional[int] = None
    cur_m: List[float] = []

    def _flush_poly(e_i: int) -> None:
        nonlocal cur_s, cur_m
        if cur_s is None or len(cur_m) < 4:
            cur_s, cur_m = None, []
            return
        med_m = float(np.median(cur_m))
        poly_notes.append({
            "id": 1000 + len(poly_notes) + 1,
            "voice": 2,
            "start_sec": round(float(times2[cur_s]), 3),
            "end_sec": round(float(times2[min(e_i, len(times2) - 1)]), 3),
            "detected_midi": round(med_m, 2),
            "note_name": _midi_to_name(med_m),
            "target_midi": _nearest_scale_midi(med_m, scale_pcs),
            "target_note_name": _midi_to_name(_nearest_scale_midi(med_m, scale_pcs)),
        })
        cur_s, cur_m = None, []

    for i in range(len(f0_2)):
        if f0_2[i] <= 0.0 or conf2[i] < 0.45:
            _flush_poly(i - 1)
            continue
        m2 = 69.0 + 12.0 * np.log2(f0_2[i] / 440.0)
        # Skip if it's basically the same unison pitch as voice 1
        if i < len(f0_1) and f0_1[i] > 0.0:
            m1 = 69.0 + 12.0 * np.log2(f0_1[i] / 440.0)
            if abs(m2 - m1) < 1.8:
                _flush_poly(i - 1)
                continue
        if cur_s is None:
            cur_s, cur_m = i, [float(m2)]
        elif abs(m2 - float(np.median(cur_m[-5:]))) > 0.9:
            _flush_poly(i - 1)
            cur_s, cur_m = i, [float(m2)]
        else:
            cur_m.append(float(m2))
    _flush_poly(len(f0_2) - 1)
    base["poly_notes"] = poly_notes
    return base


def split_vocal_breath_channel(
    audio: np.ndarray,
    sr: int,
    breath_thresh: float = 0.38,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Separates unvoiced air/breath intakes into a dedicated stereo breath stem
    so the user can control breath level with an independent fader.
    Returns (clean_vocal_audio, breath_only_audio, breath_count).
    """
    n = audio.shape[1]
    if n < 2048:
        return audio.copy(), np.zeros_like(audio), 0
    mono = 0.5 * (audio[0] + audio[1])
    sos_sib = signal.butter(2, min(3800.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
    sos_plo = signal.butter(2, min(220.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
    hi_e = np.abs(signal.sosfilt(sos_sib, mono))
    lo_e = np.abs(signal.sosfilt(sos_plo, mono))

    win = max(128, int(0.05 * sr))
    n_w = n // win
    rms_tot = np.array([float(np.sqrt(np.mean(mono[i * win : (i + 1) * win] ** 2) + 1e-18)) for i in range(n_w)])
    rms_hi = np.array([float(np.sqrt(np.mean(hi_e[i * win : (i + 1) * win] ** 2) + 1e-18)) for i in range(n_w)])
    rms_lo = np.array([float(np.sqrt(np.mean(lo_e[i * win : (i + 1) * win] ** 2) + 1e-18)) for i in range(n_w)])
    active = rms_tot[rms_tot > np.max(rms_tot) * 0.03]
    med_tot = float(np.median(active)) if len(active) else float(np.max(rms_tot))

    breath_mask = np.zeros(n, dtype=np.float64)
    breath_count = 0
    for i in range(n_w):
        if med_tot * 0.025 < rms_tot[i] < med_tot * float(breath_thresh) and rms_hi[i] > rms_lo[i] * 1.25:
            breath_mask[i * win : (i + 1) * win] = 1.0
            breath_count += 1

    # Smooth mask with 20ms boxcar for click-free crossfade
    sm_k = max(8, int(0.020 * sr))
    kernel = np.ones(sm_k, dtype=np.float64) / float(sm_k)
    breath_mask = np.clip(np.convolve(breath_mask, kernel, mode="same"), 0.0, 1.0)
    breath_only = audio * breath_mask[None, :]
    clean_vocal = audio * (1.0 - breath_mask[None, :] * 0.92)
    return clean_vocal, breath_only, breath_count


def align_lyrics_to_vocal_syllables(
    audio: np.ndarray,
    sr: int,
    lyrics_text: str,
) -> List[Dict[str, Any]]:
    """
    Forced-alignment style Lyric-to-Vocal Syllable Mapper:
    Detects active voiced/syllable islands in the vocal audio and distributes
    the pasted lyrics sequentially across detected vocal phrases/words.
    """
    words = [w.strip() for w in lyrics_text.replace("\n", " ").split() if w.strip()]
    if not words or audio.shape[1] < 1024:
        return []
    mono = 0.5 * (audio[0] + audio[1])
    hop = max(128, int(0.020 * sr))
    n_f = len(mono) // hop
    env = np.array([float(np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2) + 1e-18)) for i in range(n_f)])
    mx = float(np.max(env)) + 1e-12
    active = env > (mx * 0.09)

    islands: List[Tuple[float, float]] = []
    cur_s: Optional[int] = None
    for i, act in enumerate(active):
        if act and cur_s is None:
            cur_s = i
        elif not act and cur_s is not None:
            if (i - cur_s) >= 3:
                islands.append((cur_s * hop / float(sr), i * hop / float(sr)))
            cur_s = None
    if cur_s is not None and (n_f - cur_s) >= 3:
        islands.append((cur_s * hop / float(sr), n_f * hop / float(sr)))

    if not islands:
        dur = audio.shape[1] / float(sr)
        islands = [(0.0, dur)]

    total_active_dur = sum(e - s for s, e in islands)
    word_weights = [max(1, sum(1 for c in w.lower() if c in "aeıioöuü")) for w in words]
    tot_w = float(sum(word_weights))

    aligned: List[Dict[str, Any]] = []
    cum_w = 0.0
    # Map cumulative weight fraction onto cumulative active-island time
    for idx, w in enumerate(words):
        frac_s = cum_w / tot_w
        cum_w += word_weights[idx]
        frac_e = cum_w / tot_w

        def _frac_to_time(frac: float) -> float:
            target = frac * total_active_dur
            acc = 0.0
            for s_t, e_t in islands:
                d_t = e_t - s_t
                if acc + d_t >= target:
                    return s_t + (target - acc)
                acc += d_t
            return islands[-1][1]

        aligned.append({
            "index": idx,
            "word": w,
            "syllables": word_weights[idx],
            "start_sec": round(_frac_to_time(frac_s), 3),
            "end_sec": round(_frac_to_time(frac_e), 3),
        })
    return aligned
