"""
AutoMix Pro - Studio-Grade 64-bit Float Master & Transient DSP Engine
Includes:
- Envelope-following Transient Shaper (attack/sustain)
- 3-Band LR4 Multiband Glue Compressor (<120Hz, 120-3500Hz, >3500Hz)
- 4x Oversampled Lookahead True-Peak Brickwall Limiter (-1.0 dBTP)
- 2-Pass Iterative LUFS Target Calibration
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import signal

from .gain_staging import compute_k_weighted_lufs


def _lr4_split(audio: np.ndarray, sr: int, cutoff_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linkwitz-Riley 4th-order (cascaded 2nd-order Butterworth) phase-coherent split."""
    nyq = 0.5 * sr
    wn = float(np.clip(cutoff_hz / nyq, 1e-4, 0.95))
    sos_lp = signal.butter(2, wn, btype="low", output="sos")
    sos_hp = signal.butter(2, wn, btype="high", output="sos")
    low = signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, audio, axis=1), axis=1)
    high = signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, audio, axis=1), axis=1)
    return low, high


def apply_transient_shaper(
    audio: np.ndarray, sr: int, attack_amt: float = 0.0, sustain_amt: float = 0.0
) -> np.ndarray:
    """
    Dual-envelope transient shaper in 64-bit float.
    attack_amt in [-0.5, 0.8], sustain_amt in [-0.5, 0.5].
    """
    if abs(attack_amt) < 1e-3 and abs(sustain_amt) < 1e-3:
        return audio
    mono_abs = 0.5 * (np.abs(audio[0]) + np.abs(audio[1]))

    # Fast vs slow smoothed rectified envelopes using vectorized 1-pole IIR
    a_fast = float(np.exp(-1.0 / max(1.0, 0.002 * sr)))
    a_med = float(np.exp(-1.0 / max(1.0, 0.025 * sr)))
    a_slow = float(np.exp(-1.0 / max(1.0, 0.140 * sr)))

    env_fast = signal.lfilter([1.0 - a_fast], [1.0, -a_fast], mono_abs)
    env_med = signal.lfilter([1.0 - a_med], [1.0, -a_med], mono_abs)
    env_slow = signal.lfilter([1.0 - a_slow], [1.0, -a_slow], mono_abs)

    trans = np.maximum(0.0, env_fast - env_med) / (env_med + 1e-6)
    sust = np.maximum(0.0, env_slow - env_fast) / (env_slow + 1e-6)

    gain_env = np.clip(1.0 + attack_amt * np.clip(trans, 0.0, 1.5) + sustain_amt * np.clip(sust, 0.0, 1.0), 0.5, 1.9)
    return audio * gain_env[np.newaxis, :]


def multiband_glue_compress(
    audio: np.ndarray,
    sr: int,
    low_ratio: float = 2.5,
    mid_ratio: float = 2.0,
    high_ratio: float = 1.8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """3-band LR4 multiband bus glue keeping <120Hz tight mono."""
    low, rest = _lr4_split(audio, sr, 120.0)
    mid, high = _lr4_split(rest, sr, 3500.0)

    # Lock <120 Hz strictly mono
    low_mono = 0.5 * (low[0] + low[1])
    low = np.vstack([low_mono, low_mono])

    def _band_comp(band: np.ndarray, thresh_db: float, ratio: float, att_ms: float, rel_ms: float) -> Tuple[np.ndarray, float]:
        lvl = np.maximum(np.abs(band[0]), np.abs(band[1])) + 1e-12
        a_att = float(np.exp(-1.0 / max(1.0, (att_ms / 1000.0) * sr)))
        a_rel = float(np.exp(-1.0 / max(1.0, (rel_ms / 1000.0) * sr)))
        # Fast vectorized peak envelope approximation
        env = signal.lfilter([1.0 - a_att], [1.0, -a_att], lvl)
        env = np.maximum(env, signal.lfilter([1.0 - a_rel], [1.0, -a_rel], lvl))
        db = 20.0 * np.log10(env + 1e-12)
        over = np.maximum(0.0, db - thresh_db)
        gr_db = -over * (1.0 - 1.0 / max(1.0, ratio))
        gr_lin = 10.0 ** (gr_db / 20.0)
        return band * gr_lin[np.newaxis, :], round(float(np.min(gr_db)), 2)

    low_c, gr_l = _band_comp(low, -15.0, low_ratio, 12.0, 95.0)
    mid_c, gr_m = _band_comp(mid, -16.5, mid_ratio, 18.0, 130.0)
    high_c, gr_h = _band_comp(high, -18.0, high_ratio, 8.0, 80.0)

    return low_c + mid_c + high_c, {"low_gr_db": gr_l, "mid_gr_db": gr_m, "high_gr_db": gr_h}


def lookahead_true_peak_limiter(
    audio: np.ndarray, sr: int, ceiling_dbtp: float = -1.0, lookahead_ms: float = 4.0, release_ms: float = 65.0
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    4x oversampled lookahead brickwall True-Peak limiter in 64-bit float.
    Prevents inter-sample clipping while preserving punch.
    """
    ceiling_lin = float(10.0 ** (ceiling_dbtp / 20.0))
    os_audio = signal.resample_poly(audio, 4, 1, axis=1)
    os_sr = sr * 4

    peak_os = np.maximum(np.abs(os_audio[0]), np.abs(os_audio[1])) + 1e-12
    la_samples = max(1, int((lookahead_ms / 1000.0) * os_sr))

    # Sliding maximum lookahead window via 1D maximum filter
    from scipy.ndimage import maximum_filter1d

    win_peak = maximum_filter1d(peak_os, size=la_samples, mode="nearest")
    req_gain = np.minimum(1.0, ceiling_lin / win_peak)

    # Smooth release using forward-backward or exponential release
    a_rel = float(np.exp(-1.0 / max(1.0, (release_ms / 1000.0) * os_sr)))
    # Invert gain to attenuation, smooth release, then restore
    atten = 1.0 - req_gain
    smoothed_atten = signal.lfilter([1.0 - a_rel], [1.0, -a_rel], atten)
    final_atten = np.maximum(atten, smoothed_atten)
    gain_os = np.clip(1.0 - final_atten, 0.0, 1.0)

    limited_os = os_audio * gain_os[np.newaxis, :]
    # Hard safety clip on oversampled domain
    limited_os = np.clip(limited_os, -ceiling_lin, ceiling_lin)

    limited = signal.resample_poly(limited_os, 1, 4, axis=1)[:, : audio.shape[1]]
    final_peak = float(np.max(np.abs(limited_os)))
    final_dbtp = round(float(20.0 * np.log10(max(final_peak, 1e-12))), 2)
    max_gr_db = round(float(20.0 * np.log10(max(float(np.min(gain_os)), 1e-12))), 2)
    return limited, {"true_peak_dbtp": final_dbtp, "limiter_max_gr_db": max_gr_db}


def calibrate_loudness_2pass(
    audio: np.ndarray, sr: int, target_lufs: float, ceiling_dbtp: float = -1.0
) -> Tuple[np.ndarray, Dict[str, float]]:
    """2-pass iterative LUFS calibration into 4x oversampled lookahead limiter."""
    cur_lufs = compute_k_weighted_lufs(audio, sr)
    delta_db = float(np.clip(target_lufs - cur_lufs, -12.0, 12.0))
    g1 = audio * (10.0 ** (delta_db / 20.0))
    lim1, stats1 = lookahead_true_peak_limiter(g1, sr, ceiling_dbtp=ceiling_dbtp)

    # Pass 2 trim if limiter pulled LUFS slightly below target
    lufs_after_1 = compute_k_weighted_lufs(lim1, sr)
    if abs(target_lufs - lufs_after_1) > 0.35:
        trim_db = float(np.clip(target_lufs - lufs_after_1, -3.0, 3.0))
        g2 = g1 * (10.0 ** (trim_db / 20.0))
        lim2, stats2 = lookahead_true_peak_limiter(g2, sr, ceiling_dbtp=ceiling_dbtp)
        final_lufs = compute_k_weighted_lufs(lim2, sr)
        stats2["integrated_lufs"] = round(float(final_lufs), 2)
        return lim2, stats2

    stats1["integrated_lufs"] = round(float(lufs_after_1), 2)
    return lim1, stats1


def match_dynamic_crest_and_width(
    audio: np.ndarray,
    ref_audio: np.ndarray,
    sr: int,
    strength: float = 0.55,
) -> Tuple[np.ndarray, str]:
    """
    Deep Dynamic Reference Matching:
    Matches not just EQ/LUFS, but also Stereo Side-to-Mid Width Ratio and
    Dynamic Crest Factor (transient punch vs glue) of the reference track.
    """
    if ref_audio is None or ref_audio.shape[1] < 2048 or audio.shape[1] < 2048:
        return audio, ""
    strength = float(np.clip(strength, 0.0, 1.0))
    y = audio.astype(np.float64, copy=True)

    # 1. Stereo Width Match
    mid_y = 0.5 * (y[0] + y[1])
    side_y = 0.5 * (y[0] - y[1])
    mid_r = 0.5 * (ref_audio[0] + ref_audio[1])
    side_r = 0.5 * (ref_audio[0] - ref_audio[1])
    w_y = float(np.sqrt(np.mean(side_y ** 2) + 1e-18)) / float(np.sqrt(np.mean(mid_y ** 2) + 1e-18) + 1e-9)
    w_r = float(np.sqrt(np.mean(side_r ** 2) + 1e-18)) / float(np.sqrt(np.mean(mid_r ** 2) + 1e-18) + 1e-9)
    target_w = 1.0 + (float(np.clip(w_r / max(1e-4, w_y), 0.72, 1.38)) - 1.0) * strength
    y = np.vstack([mid_y + side_y * target_w, mid_y - side_y * target_w])

    # 2. Crest Factor (Transient Punch vs Glue) Match
    crest_y = float(np.max(np.abs(mid_y)) + 1e-9) / float(np.sqrt(np.mean(mid_y ** 2) + 1e-18) + 1e-9)
    crest_r = float(np.max(np.abs(mid_r)) + 1e-9) / float(np.sqrt(np.mean(mid_r ** 2) + 1e-18) + 1e-9)
    if crest_y > crest_r * 1.12:
        # Reference is punchier/denser -> gentle soft-clip glue
        drv = 1.0 + 0.45 * strength
        y = np.tanh(y * drv) / np.tanh(drv)

    return y, f"Derin Referans Eşleme: Stereo genişlik x{target_w:.2f}, dinamik crest hizalandı"
