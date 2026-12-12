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

    fname = stem.filename.lower().replace("-", " ").replace("_", " ")
    has_explicit_lead = any(
        k in fname
        for k in ("acapella", "a capella", "lead vocal", "main vocal", "rap vocal", "ana vokal", "dry vocal", "raw vocal")
    )
    has_loop_kw = any(k in fname for k in _VOCAL_LOOP_EXCLUSIONS)
    if has_loop_kw and not has_explicit_lead:
        return False, "Vocal loop / vox / chop olarak algılandı"

    if any(k in fname for k in _TRUE_VOCAL_KEYWORDS):
        return True, "Dosya adı ile gerçek vokal kaydı algılandı"

    has_generic_vocal_kw = any(k in fname for k in ("vocal", "voice", "ses", "singing", "verse", "hook", "nakarat"))
    if not has_generic_vocal_kw and stem.role not in ("vocal_lead", "vocal_harmony"):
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
            if st.role not in ("vocal_lead", "vocal_harmony"):
                st.role = "vocal_lead"
            st.decision_log.append(f"Vokal Stüdyosu: {reason}.")
        elif st.role == "vocal_sample" or any(k in st.filename.lower() for k in ("vox", "vocal", "chop")):
            vocal_loops.append(st.name)
            if st.role in ("vocal_lead", "vocal_harmony"):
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
) -> Tuple[np.ndarray, List[str]]:
    """
    Apply Key-Aware Auto-Tune + manual Melodyne Note-Blob edits with Formant Preservation.
    """
    edits = melodyne_edits or {}
    if not autotune_enabled and not edits and abs(formant_shift_st) < 0.05:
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
                    # Preserve micro-vibrato scaled by drift_pct (default 0.35)
                    drift_pct = float(np.clip(ed.get("drift_pct", 0.35), 0.0, 1.0))
                    med_hz = float(np.median(f0_src[mask_f]))
                    if med_hz > 1.0:
                        ratio = f0_src[mask_f] / med_hz
                        f0_tgt[mask_f] = tgt_hz * (1.0 + (ratio - 1.0) * drift_pct)
                g_db = float(np.clip(ed.get("gain_db", 0.0), -12.0, 12.0))
                if abs(g_db) > 0.1:
                    s_i = max(0, int(s_t * sr))
                    e_i = min(audio.shape[1], int(e_t * sr))
                    gain_curve[s_i:e_i] = 10.0 ** (g_db / 20.0)
                applied_blobs += 1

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

    logs = []
    if autotune_enabled:
        logs.append(f"Key-Aware Auto-Tune ({key_str}, {int(retune_speed_ms)}ms retune, formant koruma={'açık' if formant_preserve else 'kapalı'})")
    if applied_blobs > 0:
        logs.append(f"Melodyne nota düzenleme uygulandı ({applied_blobs} nota bloğu)")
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
    target_roles = {"melody", "pad", "synth", "piano", "keys", "guitar_clean", "guitar_heavy", "strings", "brass", "arp", "pluck", "lead", "ethnic", "choir"}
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
    melodyne_edits = cfg.get("melodyne_edits") or {}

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

    # 1. Sub-rumble HPF @ 90 Hz + Plosive P/B Guard
    sos_hp = signal.butter(4, min(90.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
    y = signal.sosfiltfilt(sos_hp, y, axis=1)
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
            sib_thresh = 0.38 - 0.18 * deesser_amt
            excess = np.maximum(0.0, sib_ratio - sib_thresh)
            sib_gain = np.clip(1.0 - excess * (1.2 + 1.8 * deesser_amt), 0.25, 1.0)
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

    if harmony_mode in ("octave_up", "fifth", "third_scale"):
        semi = 12.0 if harmony_mode == "octave_up" else (7.0 if harmony_mode == "fifth" else 3.0)
        times_h, f0_h, _ = _track_f0_yin(0.5 * (y[0] + y[1]), sr, hop_sec=0.012)
        if np.any(f0_h > 0.0):
            f0_h_tgt = f0_h * (2.0 ** (semi / 12.0))
            harm = _psola_pitch_shift_contour(y, sr, times_h, f0_h, f0_h_tgt, formant_preserve=True)
            harm = _biquad_high_shelf(harm, sr, 6000.0, -4.0)
            y = y + harm * 0.24
            logs.append(f"Yapay vokal armoni katmanı ({harmony_mode})")

    # 10. Tempo-synced Sidechain-Ducked Stereo Micro-Space (Reverb/Slap blooms in phrase gaps!)
    if space_amt > 0.02:
        slap_sec = min(0.16, (60.0 / max(60.0, bpm)) * 0.25)
        d_l = max(1, int(slap_sec * sr))
        d_r = max(1, int(slap_sec * 1.25 * sr))
        d_tail = max(1, int(slap_sec * 2.1 * sr))
        wet = np.zeros_like(y)
        if d_l < y.shape[1]:
            wet[0, d_l:] += y[1, :-d_l] * 0.65
        if d_r < y.shape[1]:
            wet[1, d_r:] += y[0, :-d_r] * 0.65
        if d_tail < y.shape[1]:
            wet[0, d_tail:] += y[0, :-d_tail] * 0.35
            wet[1, d_tail:] += y[1, :-d_tail] * 0.35
        sos_wet = signal.butter(2, [min(420.0 / (0.5 * sr), 0.4), min(5800.0 / (0.5 * sr), 0.45)], btype="bandpass", output="sos")
        wet = signal.sosfilt(sos_wet, wet, axis=1)
        if ducking_space:
            v_env = _envelope_follower(0.5 * (y[0] + y[1]), sr, attack_ms=8.0, release_ms=140.0)
            v_rms = float(np.sqrt(np.mean((0.5 * (y[0] + y[1])) ** 2) + 1e-18))
            sc_duck = 1.0 - 0.68 * np.clip(v_env / (v_rms * 1.5 + 1e-12), 0.0, 1.0)
            wet *= sc_duck[None, :]
        y = y + wet * (0.24 * space_amt)
        logs.append(f"Ducking Reverb & Slap Delay (%{int(space_amt*100)}, cümle aralarında açılır)")

    # Role polish: Backing vocals / harmonies sit -3 dB behind Lead & wider
    if stem.role == "vocal_harmony":
        mid = 0.5 * (y[0] + y[1])
        side = 0.5 * (y[0] - y[1]) * 1.35
        y = np.vstack([mid + side, mid - side]) * 0.72
        y = _biquad_peaking(y, sr, 2800.0, -2.0, q=1.1)
        logs.append("Backing/Harmoni vokal: -3 dB geri plan ve geniş stereo konumlandırma")

    stem.audio = y
    stem.decision_log.extend(logs)
    return logs
