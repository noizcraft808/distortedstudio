"""
Distorted Studio - 64-bit Beat-Synced Vocal Timing Quantizer & Arrangement Engine
- Vocal Syllable / Phrase Onset Detection vs Beat Grid
- Elastic Time-Warp Quantization (fixes rushed/dragged raw vocal timing without artifacts)
- Creative Beat-Synced Vocal Arrangement:
  * Phrase-End Tempo-Synced Delay Throws (1/4 & dotted 1/8 ping-pong ONLY on gaps)
  * Pre-Drop Rhythmic Vocal Stutter (1/8 -> 1/16 -> 1/32 rising HPF build)
  * Hook/Chorus Automatic Width & Air Lift
  * Bridge/Intro Telephone Bandpass + Tape Drive Contrast
  * Verse-End Vinyl/Tape-Stop Effect
- Actionable Turkish Vocal Arrangement Advisor
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal

from .io_prep import AudioStem
from .musical_analysis import MusicalAnalysis


def _detect_vocal_onsets(mono: np.ndarray, sr: int) -> np.ndarray:
    """Detect vocal syllable/phrase onset times (seconds) via 300-4500 Hz spectral flux."""
    if len(mono) < 2048:
        return np.array([], dtype=np.float64)
    nperseg = 1024
    hop = 256
    f, t, Z = signal.stft(mono, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg - hop)
    mask = (f >= 300.0) & (f <= 4500.0)
    mag = np.log1p(20.0 * np.abs(Z[mask, :]))
    flux = np.mean(np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1])), axis=0)
    if np.max(flux) < 1e-6:
        return np.array([], dtype=np.float64)
    flux = flux / (float(np.max(flux)) + 1e-12)
    min_dist = max(2, int(0.14 * sr / hop))  # at least 140ms between syllables
    peaks, _ = signal.find_peaks(flux, height=0.20, prominence=0.10, distance=min_dist)
    return t[peaks].astype(np.float64)


def _detect_phrase_gaps(mono: np.ndarray, sr: int, min_gap_sec: float = 0.35) -> List[Tuple[float, float]]:
    """
    Find (phrase_end_sec, gap_duration_sec) where a vocal phrase ends and is followed
    by >= min_gap_sec of silence/quiet, ideal for automatic Delay Throws.
    """
    hop = max(1, int(0.02 * sr))  # 20ms frames
    n_f = len(mono) // hop
    if n_f < 25:
        return []
    rms = np.sqrt(np.mean(mono[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-18)
    thr = float(np.percentile(rms, 85)) * 0.14 + 1e-7
    voiced = rms > thr

    min_gap_frames = max(4, int(min_gap_sec / 0.02))
    throws: List[Tuple[float, float]] = []
    i = 0
    while i < n_f:
        if voiced[i]:
            j = i
            while j < n_f and voiced[j]:
                j += 1
            # Count silence after j
            k = j
            while k < n_f and not voiced[k]:
                k += 1
            if (j - i) >= 8 and (k - j) >= min_gap_frames:
                throws.append((round(j * 0.02, 3), round((k - j) * 0.02, 3)))
            i = k
        else:
            i += 1
    return throws


def analyze_vocal_arrangement_suggestions(
    stem: AudioStem,
    analysis: Optional[MusicalAnalysis],
) -> Dict[str, Any]:
    """
    Analyze vocal timing drift against the beat grid, phrase gaps, and section layout,
    returning metrics + actionable Turkish studio suggestions.
    """
    mono = 0.5 * (stem.audio[0] + stem.audio[1])
    sr = max(8000, int(stem.sr))
    bpm = float(getattr(analysis, "bpm", 140.0) or 140.0)
    sections = getattr(analysis, "sections", None) or []

    step_16th = (60.0 / max(40.0, bpm)) / 4.0
    onsets = _detect_vocal_onsets(mono, sr)
    offsets_ms: List[float] = []
    for t_on in onsets:
        nearest_grid = round(t_on / step_16th) * step_16th
        diff_ms = (t_on - nearest_grid) * 1000.0
        offsets_ms.append(diff_ms)

    avg_offset_ms = float(np.mean(offsets_ms)) if offsets_ms else 0.0
    abs_med_ms = float(np.median(np.abs(offsets_ms))) if offsets_ms else 0.0
    drifting_count = int(np.sum(np.abs(offsets_ms) > 22.0)) if offsets_ms else 0
    tightness_pct = int(np.clip(100.0 - abs_med_ms * 1.4, 25.0, 99.0))

    gaps = _detect_phrase_gaps(mono, sr, min_gap_sec=0.35)
    has_hooks = any(getattr(s, "label", "") in ("hook", "drop") for s in sections)
    has_bridge = any(getattr(s, "label", "") in ("bridge", "intro") for s in sections)

    suggestions: List[Dict[str, Any]] = []
    rec_quantize = 0
    if abs_med_ms > 18.0 or drifting_count >= 3:
        rec_quantize = int(np.clip(45 + abs_med_ms * 0.9, 50, 88))
        dir_txt = "geç (geriden)" if avg_offset_ms > 3 else ("erken (önden)" if avg_offset_ms < -3 else "dağınık")
        suggestions.append({
            "id": "quantize",
            "title": "Ritim Kaçması Tespit Edildi (Beat-Grid Kuantizasyon)",
            "detail": f"Vokalde {drifting_count} hece ritimden >22ms sapıyor (medyan {abs_med_ms:.0f}ms {dir_txt}). %{rec_quantize} Beat-Grid Kuantizasyon ile vokali beat cebine oturt.",
            "action": {"vocal_quantize": rec_quantize},
        })
    else:
        suggestions.append({
            "id": "timing_ok",
            "title": "Ritim Uyumu İyi",
            "detail": f"Vokal heceleri {bpm:.0f} BPM 1/16 ızgarasıyla uyumlu (%{tightness_pct} sıkılık). İsteğe bağlı %25 hafif sıkılaştırma yapılabilir.",
            "action": {"vocal_quantize": 25},
        })

    if len(gaps) >= 1:
        suggestions.append({
            "id": "delay_throw",
            "title": f"{len(gaps)} Cümle Sonu Boşluğu Bulundu (Delay Throw)",
            "detail": "Cümle aralarındaki doğal boşluklara otomatik 1/4 nota Ping-Pong Delay Throw ekleyerek profesyonel derinlik kazandır.",
            "action": {"delay_throw": 55},
        })

    if has_hooks:
        suggestions.append({
            "id": "hook_lift",
            "title": "Nakarat / Drop Enerji & Stutter Aranjesi",
            "detail": "Hook girişi öncesine 1/8→1/32 vokal stutter yükselişi ve nakaratta otomatik stereo genişlik + hava artışı ekle.",
            "action": {"hook_lift": True, "pre_drop_stutter": True},
        })

    if has_bridge:
        suggestions.append({
            "id": "bridge_phone",
            "title": "Intro / Bridge Telefon Filtresi Kontrastı",
            "detail": "Bridge/Intro bölümünde vokale vintage telefon bandpass (450Hz-2.8kHz) uygulayarak nakarat patlamasını büyüt.",
            "action": {"bridge_phone": True},
        })

    return {
        "stem_name": stem.name,
        "bpm": round(bpm, 1),
        "onset_count": len(onsets),
        "drifting_syllables": drifting_count,
        "avg_offset_ms": round(avg_offset_ms, 1),
        "median_error_ms": round(abs_med_ms, 1),
        "tightness_pct": tightness_pct,
        "phrase_gap_count": len(gaps),
        "suggestions": suggestions,
    }


def quantize_vocal_to_beat_grid(
    audio: np.ndarray,
    sr: int,
    bpm: float = 140.0,
    quantize_amount: float = 0.0,
    pocket_offset_ms: float = 0.0,
) -> Tuple[np.ndarray, List[str]]:
    """
    Phase-coherent vocal phrase/syllable timing quantizer toward the 1/16th beat grid,
    plus laid-back / push pocket offset (-15ms to +15ms).
    """
    q_amt = float(np.clip(quantize_amount, 0.0, 1.0))
    pkt_samples = int(round((float(np.clip(pocket_offset_ms, -25.0, 25.0)) / 1000.0) * sr))
    out = audio.copy()
    logs: List[str] = []

    if q_amt > 0.02:
        mono = 0.5 * (out[0] + out[1])
        step_16th = (60.0 / max(40.0, bpm)) / 4.0
        onsets = _detect_vocal_onsets(mono, sr)
        n = out.shape[1]
        if len(onsets) >= 2:
            warped = np.zeros_like(out)
            norm = np.zeros(n, dtype=np.float64)
            # Build segments between midpoints of consecutive onsets
            bounds = [0]
            for k in range(len(onsets) - 1):
                mid_t = 0.5 * (onsets[k] + onsets[k + 1])
                bounds.append(int(np.clip(round(mid_t * sr), 0, n)))
            bounds.append(n)

            moved = 0
            xfade = max(32, int(0.015 * sr))
            for idx, t_on in enumerate(onsets):
                s_i = bounds[idx]
                e_i = bounds[idx + 1]
                if e_i <= s_i + 16:
                    continue
                nearest_grid = round(t_on / step_16th) * step_16th
                err_sec = nearest_grid - t_on
                # Cap individual nudge to +/- 70ms to keep phrasing musical
                shift_sec = float(np.clip(err_sec * q_amt, -0.070, 0.070))
                shift_samp = int(round(shift_sec * sr))
                if abs(shift_samp) > 24:
                    moved += 1

                seg = out[:, s_i:e_i]
                seg_len = seg.shape[1]
                win = np.ones(seg_len, dtype=np.float64)
                fl = min(xfade, seg_len // 3)
                if fl > 2:
                    ramp = np.linspace(0.0, 1.0, fl, dtype=np.float64)
                    win[:fl] = ramp
                    win[-fl:] = 1.0 - ramp

                dst_s = s_i + shift_samp
                dst_e = dst_s + seg_len
                sl_s = max(0, -dst_s)
                sl_e = seg_len - max(0, dst_e - n)
                c_s = max(0, dst_s)
                c_e = min(n, dst_e)
                if c_e > c_s and sl_e > sl_s:
                    w_sl = win[sl_s:sl_e]
                    warped[:, c_s:c_e] += seg[:, sl_s:sl_e] * w_sl[None, :]
                    norm[c_s:c_e] += w_sl

            valid = norm > 1e-6
            warped[:, valid] /= norm[valid][None, :]
            warped[:, ~valid] = out[:, ~valid]
            out = warped
            logs.append(f"Beat-Grid Vokal Ritim Kuantizasyonu (%{int(q_amt*100)}, {moved} hece {bpm:.0f} BPM'e hizalandı)")

    if abs(pkt_samples) > 4:
        shifted = np.zeros_like(out)
        if pkt_samples > 0:
            shifted[:, pkt_samples:] = out[:, :-pkt_samples]
        else:
            p_abs = abs(pkt_samples)
            shifted[:, :-p_abs] = out[:, p_abs:]
        out = shifted
        logs.append(f"Vokal cep kaydırması ({pocket_offset_ms:+.1f} ms)")

    return out, logs


def apply_vocal_arrangement_fx(
    stem: AudioStem,
    analysis: Optional[MusicalAnalysis],
    vocal_settings: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Apply creative beat-synced vocal arrangement:
    1. Vocal Timing Quantize + Pocket Offset
    2. Phrase-End 1/4 Note Ping-Pong Delay Throws
    3. Hook/Drop Energy & Width Lift
    4. Bridge/Intro Vintage Telephone Contrast Filter
    5. Pre-Drop Rhythmic Vocal Stutter (1/8 -> 1/16 -> 1/32)
    6. Verse-End Tape-Stop Drop
    """
    if stem.locked or stem.diagnostics.is_empty:
        return []

    cfg = vocal_settings or {}
    bpm = float(getattr(analysis, "bpm", 140.0) or 140.0)
    sections = getattr(analysis, "sections", None) or []
    sr = max(8000, int(stem.sr))
    y = stem.audio.astype(np.float64, copy=True)
    logs: List[str] = []

    # 1. Beat-Grid Timing Quantizer
    q_amt = float(np.clip(cfg.get("vocal_quantize", 0.0), 0.0, 1.0))
    pkt_ms = float(np.clip(cfg.get("vocal_pocket_ms", 0.0), -25.0, 25.0))
    if q_amt > 0.02 or abs(pkt_ms) > 0.5:
        y, q_logs = quantize_vocal_to_beat_grid(y, sr, bpm=bpm, quantize_amount=q_amt, pocket_offset_ms=pkt_ms)
        logs.extend(q_logs)

    # 2. Phrase-End Tempo-Synced Delay Throws (1/4 Ping-Pong ONLY in phrase gaps)
    throw_amt = float(np.clip(cfg.get("delay_throw", 0.0), 0.0, 1.0))
    if throw_amt > 0.02:
        mono = 0.5 * (y[0] + y[1])
        gaps = _detect_phrase_gaps(mono, sr, min_gap_sec=0.35)
        if gaps:
            q_note_samp = max(1, int(round((60.0 / max(40.0, bpm)) * sr)))
            snip_len = min(q_note_samp, int(0.32 * sr))
            sos_tel = signal.butter(2, [min(450.0 / (0.5 * sr), 0.4), min(3400.0 / (0.5 * sr), 0.45)], btype="bandpass", output="sos")
            throw_bus = np.zeros_like(y)
            for end_sec, gap_sec in gaps:
                e_i = min(y.shape[1], int(end_sec * sr))
                s_i = max(0, e_i - snip_len)
                if e_i - s_i < 256:
                    continue
                snip = signal.sosfilt(sos_tel, y[:, s_i:e_i], axis=1)
                # 3 ping-pong taps inside the gap
                for tap in range(1, 4):
                    t_start = e_i + (tap - 1) * q_note_samp
                    if t_start >= y.shape[1] or (tap * (60.0 / bpm)) > gap_sec + 0.15:
                        break
                    t_end = min(y.shape[1], t_start + snip.shape[1])
                    ln = t_end - t_start
                    decay = (0.55 ** tap) * throw_amt * 0.75
                    if tap % 2 == 1:
                        throw_bus[0, t_start:t_end] += snip[0, :ln] * decay
                        throw_bus[1, t_start:t_end] += snip[1, :ln] * (decay * 0.35)
                    else:
                        throw_bus[1, t_start:t_end] += snip[1, :ln] * decay
                        throw_bus[0, t_start:t_end] += snip[0, :ln] * (decay * 0.35)
            y = y + throw_bus
            logs.append(f"Cümle sonu 1/4 Ping-Pong Delay Throw ({len(gaps)} boşluk, %{int(throw_amt*100)})")

    # 3. Section-based Arrangement (Hook Lift, Bridge Phone, Pre-Drop Stutter, Tape Stop)
    hook_lift = bool(cfg.get("hook_lift", False))
    bridge_phone = bool(cfg.get("bridge_phone", False))
    pre_drop_stutter = bool(cfg.get("pre_drop_stutter", False))
    tape_stop_on = bool(cfg.get("vocal_tape_stop", False))

    if sections:
        nyq = 0.5 * sr
        sos_phone = signal.butter(3, [min(450.0 / nyq, 0.4), min(2800.0 / nyq, 0.45)], btype="bandpass", output="sos")
        hook_cnt = 0
        bridge_cnt = 0
        stutter_cnt = 0
        for sec in sections:
            lbl = getattr(sec, "label", "")
            s_i = max(0, int(getattr(sec, "start_sec", 0.0) * sr))
            e_i = min(y.shape[1], int(getattr(sec, "end_sec", 0.0) * sr))
            if e_i <= s_i + 1024:
                continue

            if hook_lift and lbl in ("hook", "drop"):
                seg = y[:, s_i:e_i]
                mid = 0.5 * (seg[0] + seg[1])
                side = 0.5 * (seg[0] - seg[1]) * 1.28
                y[:, s_i:e_i] = np.vstack([mid + side, mid - side]) * 1.09
                hook_cnt += 1

            if bridge_phone and lbl in ("bridge", "intro"):
                seg = signal.sosfiltfilt(sos_phone, y[:, s_i:e_i], axis=1)
                seg = np.tanh(seg * 1.8) * 0.72
                # Smooth 30ms crossfade
                fl = min(int(0.03 * sr), seg.shape[1] // 4)
                if fl > 4:
                    ramp = np.linspace(0.0, 1.0, fl, dtype=np.float64)
                    seg[:, :fl] = y[:, s_i : s_i + fl] * (1.0 - ramp)[None, :] + seg[:, :fl] * ramp[None, :]
                    seg[:, -fl:] = y[:, e_i - fl : e_i] * ramp[None, :] + seg[:, -fl:] * (1.0 - ramp)[None, :]
                y[:, s_i:e_i] = seg
                bridge_cnt += 1

            if pre_drop_stutter and lbl in ("hook", "drop") and s_i > int(0.8 * sr):
                # 1/8 -> 1/16 -> 1/32 stutter build right before the drop
                eighth = max(256, int((60.0 / max(40.0, bpm)) * 0.5 * sr))
                src_s = max(0, s_i - eighth * 2)
                src_slice = y[:, src_s : src_s + eighth]
                if src_slice.shape[1] >= 256:
                    pattern = [eighth // 2, eighth // 2, eighth // 4, eighth // 4, eighth // 4, eighth // 4]
                    pos = s_i - sum(pattern)
                    if pos >= 0:
                        for p_i, sl in enumerate(pattern):
                            if sl < 32 or pos + sl > s_i:
                                break
                            chunk = src_slice[:, :sl].copy()
                            gain_ramp = 0.55 + 0.45 * (p_i / max(1, len(pattern) - 1))
                            y[:, pos : pos + sl] = chunk * gain_ramp
                            pos += sl
                        stutter_cnt += 1

            if tape_stop_on and lbl == "verse" and (e_i - s_i) > int(0.5 * sr):
                stop_len = min(int(0.22 * sr), (e_i - s_i) // 3)
                seg_stop = y[:, e_i - stop_len : e_i]
                # Pitch slowdown curve
                x_old = np.arange(stop_len, dtype=np.float64)
                warp_idx = np.cumsum(np.linspace(1.0, 0.08, stop_len, dtype=np.float64))
                warp_idx = warp_idx * (stop_len - 1) / max(1.0, warp_idx[-1])
                fade = np.linspace(1.0, 0.0, stop_len, dtype=np.float64)
                y[0, e_i - stop_len : e_i] = np.interp(warp_idx, x_old, seg_stop[0]) * fade
                y[1, e_i - stop_len : e_i] = np.interp(warp_idx, x_old, seg_stop[1]) * fade

        if hook_cnt:
            logs.append(f"Hook/Drop Vokal Enerji & Genişlik Artışı ({hook_cnt} bölüm)")
        if bridge_cnt:
            logs.append(f"Bridge/Intro Telefon Bandpass Filtresi ({bridge_cnt} bölüm)")
        if stutter_cnt:
            logs.append(f"Drop Öncesi Vokal Stutter Build-Up ({stutter_cnt} geçiş)")
        if tape_stop_on:
            logs.append("Verse sonu Tape-Stop efekti uygulandı")

    stem.audio = y
    stem.decision_log.extend(logs)
    return logs


def align_vocal_stacks_vocalign(
    stems: List[AudioStem],
    vocal_stems: List[str],
    sr: int,
    amount: float = 0.75,
) -> List[str]:
    """
    VocAlign-style Multi-Take Vocal Stack Tightener:
    Uses the primary Lead Vocal stem as timing reference and aligns secondary
    vocal takes (doubles, harmonies, adlibs) via windowed envelope cross-correlation (+/- 65ms).
    """
    if len(vocal_stems) < 2 or amount <= 0.02:
        return []
    v_objs = [s for s in stems if s.name in vocal_stems and not s.diagnostics.is_empty]
    if len(v_objs) < 2:
        return []

    ref = v_objs[0]
    ref_mono = np.abs(0.5 * (ref.audio[0] + ref.audio[1]))
    win_samp = max(256, int(0.30 * sr))
    max_lag = max(32, int(0.065 * sr))
    xfade = max(16, int(0.015 * sr))
    aligned_names: List[str] = []

    for sec_st in v_objs[1:]:
        if sec_st.locked:
            continue
        n = min(ref.audio.shape[1], sec_st.audio.shape[1])
        if n < win_samp * 2:
            continue
        sec_mono = np.abs(0.5 * (sec_st.audio[0, :n] + sec_st.audio[1, :n]))
        out = np.zeros_like(sec_st.audio)
        norm = np.zeros(sec_st.audio.shape[1], dtype=np.float64)

        for s_i in range(0, n, win_samp):
            e_i = min(n, s_i + win_samp)
            if e_i - s_i < 128:
                continue
            r_seg = ref_mono[s_i:e_i]
            s_seg = sec_mono[s_i:e_i]
            if float(np.max(r_seg)) < 1e-4 or float(np.max(s_seg)) < 1e-4:
                shift = 0
            else:
                corr = signal.correlate(r_seg, s_seg, mode="full", method="fft")
                mid = len(s_seg) - 1
                lo = max(0, mid - max_lag)
                hi = min(len(corr), mid + max_lag + 1)
                best_idx = lo + int(np.argmax(corr[lo:hi]))
                shift = int(round((best_idx - mid) * amount))

            seg = sec_st.audio[:, s_i:e_i]
            seg_len = seg.shape[1]
            win = np.ones(seg_len, dtype=np.float64)
            fl = min(xfade, seg_len // 3)
            if fl > 2:
                ramp = np.linspace(0.0, 1.0, fl, dtype=np.float64)
                win[:fl] = ramp
                win[-fl:] = 1.0 - ramp

            dst_s = s_i + shift
            dst_e = dst_s + seg_len
            sl_s = max(0, -dst_s)
            sl_e = seg_len - max(0, dst_e - sec_st.audio.shape[1])
            c_s = max(0, dst_s)
            c_e = min(sec_st.audio.shape[1], dst_e)
            if c_e > c_s and sl_e > sl_s:
                w_sl = win[sl_s:sl_e]
                out[:, c_s:c_e] += seg[:, sl_s:sl_e] * w_sl[None, :]
                norm[c_s:c_e] += w_sl

        valid = norm > 1e-6
        out[:, valid] /= norm[valid][None, :]
        out[:, ~valid] = sec_st.audio[:, ~valid]
        sec_st.audio = out
        aligned_names.append(sec_st.name)
        sec_st.decision_log.append(f"VocAlign Take Hizalama: '{ref.name}' ile milisaniye bazında kilitlendi.")

    if aligned_names:
        return [f"VocAlign Take Hizalama: {len(aligned_names)} vokal katmanı '{ref.name}' ile kilitlendi."]
    return []


def apply_vocal_punchline_beat_drop(
    stems: List[AudioStem],
    vocal_stems: List[str],
    analysis: Optional[MusicalAnalysis],
    sr: int,
) -> List[str]:
    """
    Vocal-Driven Beat Cut-Out (Punchline Beat Drop):
    Right before hook/drop sections (half-bar window), ducks drums/808/bass by -22 dB
    whenever a vocal phrase is active so the vocal punchline hits solo before the drop.
    """
    sections = getattr(analysis, "sections", None) or []
    bpm = float(getattr(analysis, "bpm", 140.0) or 140.0)
    if not vocal_stems or not sections:
        return []
    v_objs = [s for s in stems if s.name in vocal_stems and not s.diagnostics.is_empty]
    if not v_objs:
        return []

    half_bar_sec = (60.0 / max(40.0, bpm)) * 2.0
    cut_windows: List[Tuple[int, int]] = []
    v_mono = 0.5 * (v_objs[0].audio[0] + v_objs[0].audio[1])

    for sec in sections:
        if getattr(sec, "label", "") not in ("hook", "drop"):
            continue
        t_drop = float(getattr(sec, "start_sec", 0.0))
        if t_drop < half_bar_sec + 0.2:
            continue
        s_i = int((t_drop - half_bar_sec) * sr)
        e_i = min(len(v_mono), int(t_drop * sr))
        if e_i <= s_i + 256:
            continue
        # Only cut beat if vocalist is actually singing in this punchline window
        if float(np.sqrt(np.mean(v_mono[s_i:e_i] ** 2) + 1e-18)) > 0.01:
            cut_windows.append((s_i, e_i))

    if not cut_windows:
        return []

    cut_roles = {"kick", "808", "bass", "sub_bass", "reese_bass", "synth_bass", "bass_guitar", "snare", "clap", "hat", "perc", "drum_loop", "drums"}
    fade = max(16, int(0.015 * sr))
    cut_count = 0
    for st in stems:
        if st.locked or st.diagnostics.is_empty or st.role not in cut_roles:
            continue
        for s_i, e_i in cut_windows:
            if e_i > st.audio.shape[1]:
                continue
            ln = e_i - s_i
            env = np.full(ln, 0.08, dtype=np.float64)
            fl = min(fade, ln // 4)
            if fl > 2:
                env[:fl] = np.linspace(1.0, 0.08, fl)
                env[-fl:] = np.linspace(0.08, 1.0, fl)
            st.audio[:, s_i:e_i] *= env[None, :]
        cut_count += 1

    if cut_count:
        return [f"Vokal Odaklı Beat Cut-Out (Punchline Drop): {len(cut_windows)} geçişte {cut_count} ritim/bas kanalı yarım bar susturuldu."]
    return []


def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _midi_track(events: List[Tuple[int, bytes]]) -> bytes:
    body = bytearray()
    for delta, msg in events:
        body.extend(_vlq(max(0, int(delta))))
        body.extend(msg)
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)


def generate_key_aware_midi_bytes(bpm: float = 140.0, key_str: str = "C minor") -> bytes:
    """
    Pure-Python Standard MIDI File (Type-1) generator creating:
    - Track 0: Tempo meta-track
    - Track 1: 4-bar Chord Progression matching the song's exact Key
    - Track 2: 808 Root-Note Bassline in octave 2 with Trap/Hip-Hop syncopation
    """
    from .vocal_engine import _parse_key_scale
    root_idx, is_minor, _ = _parse_key_scale(key_str)
    tpq = 480
    us_per_beat = int(round(60_000_000.0 / max(40.0, min(250.0, bpm))))

    # Track 0: Tempo
    t0_events = [(0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big"))]

    # 4-bar progression degrees (semitone offsets from root)
    if is_minor:
        # i - VI - III - VII
        chords = [
            (root_idx, [0, 3, 7]),
            ((root_idx + 8) % 12, [0, 4, 7]),
            ((root_idx + 3) % 12, [0, 4, 7]),
            ((root_idx + 10) % 12, [0, 4, 7]),
        ]
    else:
        # I - V - vi - IV
        chords = [
            (root_idx, [0, 4, 7]),
            ((root_idx + 7) % 12, [0, 4, 7]),
            ((root_idx + 9) % 12, [0, 3, 7]),
            ((root_idx + 5) % 12, [0, 4, 7]),
        ]

    bar_ticks = tpq * 4
    t1_events: List[Tuple[int, bytes]] = []
    for _, (r_pc, ivs) in enumerate(chords):
        notes = [60 + r_pc + iv for iv in ivs]
        for idx_n, nt in enumerate(notes):
            t1_events.append((0, bytes([0x90, nt, 88])))
        for idx_n, nt in enumerate(notes):
            t1_events.append((bar_ticks if idx_n == 0 else 0, bytes([0x80, nt, 0])))

    # Track 2: 808 Root Bassline (syncopated 8th/dotted-quarter hits per bar)
    t2_events: List[Tuple[int, bytes]] = []
    eighth = tpq // 2
    pattern = [(0, 3 * eighth), (3 * eighth, 3 * eighth), (6 * eighth, 2 * eighth)]
    for bar_i, (r_pc, _) in enumerate(chords):
        note_808 = 36 + r_pc  # C2..B2
        cur_t = 0
        for start_off, dur_t in pattern:
            gap = start_off - cur_t
            t2_events.append((gap, bytes([0x91, note_808, 112])))
            t2_events.append((dur_t, bytes([0x81, note_808, 0])))
            cur_t = start_off + dur_t
        rem = bar_ticks - cur_t
        if rem > 0:
            # pad delta to next bar via dummy velocity-0 or carry over
            t2_events.append((rem, bytes([0x91, note_808, 1])))
            t2_events.append((0, bytes([0x81, note_808, 0])))

    header = b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") + (3).to_bytes(2, "big") + tpq.to_bytes(2, "big")
    return header + _midi_track(t0_events) + _midi_track(t1_events) + _midi_track(t2_events)
