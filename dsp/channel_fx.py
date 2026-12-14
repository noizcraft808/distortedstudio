"""
3. Kanal Bazlı Teknikler & 4. Bus / Aux Send Mimarisi
- 30+ alt-tür (genre/subgenre) duyarlı kanal bazlı EQ, kompresyon, doygunluk ve faz kilidi
- Ortak Aux Reverb Send Bus (Plate/Room/Hall, 300Hz HPF + 8.5kHz LPF, Vokal/Kick Sidechain Ducking)
- Ortak Aux Delay Send Bus (Slap/1-8 Ping-Pong/1-4 Throw, 400Hz HPF + 5.5kHz LPF, Ducking)
- Drum Bus, Bass Bus, Music Bus, Vocal Bus (seviye izlemeli, M/S/Bypass destekli)
- Mix sonrası / Mastering öncesi dinamik headroom (-6.0 dBFS beat-only, -3.0 dBFS beat+vokal)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .io_prep import AudioStem


def _peaking_eq(audio: np.ndarray, sr: int, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """Minimum-phase biquad peaking EQ in 64-bit float."""
    if abs(gain_db) < 0.05 or freq <= 5.0 or freq >= sr * 0.48:
        return audio
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    alpha = np.sin(w0) / (2.0 * q)
    cosw = np.cos(w0)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cosw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cosw
    a2 = 1.0 - alpha / A

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return np.vstack([signal.lfilter(b, a, audio[0]), signal.lfilter(b, a, audio[1])])


def _high_shelf(audio: np.ndarray, sr: int, freq: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    if abs(gain_db) < 0.05 or freq >= sr * 0.48:
        return audio
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    cosw = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    sqA = np.sqrt(A)
    b0 = A * ((A + 1.0) + (A - 1.0) * cosw + 2.0 * sqA * alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosw)
    b2 = A * ((A + 1.0) + (A - 1.0) * cosw - 2.0 * sqA * alpha)
    a0 = (A + 1.0) - (A - 1.0) * cosw + 2.0 * sqA * alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cosw)
    a2 = (A + 1.0) - (A - 1.0) * cosw - 2.0 * sqA * alpha
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return np.vstack([signal.lfilter(b, a, audio[0]), signal.lfilter(b, a, audio[1])])


def _butter_filter(audio: np.ndarray, sr: int, cutoff: float, btype: str, order: int = 2) -> np.ndarray:
    cutoff = float(np.clip(cutoff, 10.0, sr * 0.47))
    sos = signal.butter(order, cutoff, btype=btype, fs=sr, output="sos")
    return np.vstack([signal.sosfilt(sos, audio[0]), signal.sosfilt(sos, audio[1])])


def _mono_below(audio: np.ndarray, sr: int, freq: float = 120.0) -> np.ndarray:
    """Strictly collapse frequencies below `freq` Hz to mono using Linkwitz-Riley style split."""
    low = _butter_filter(audio, sr, freq, "lowpass", order=4)
    high = audio - low
    mono_low = 0.5 * (low[0] + low[1])
    return np.vstack([mono_low + high[0], mono_low + high[1]])


def _compress(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -18.0,
    ratio: float = 3.0,
    attack_ms: float = 20.0,
    release_ms: float = 120.0,
    makeup_match: bool = True,
) -> Tuple[np.ndarray, float]:
    """Feed-forward stereo-linked RMS/peak compressor in 64-bit float."""
    if audio.shape[1] == 0:
        return audio, 0.0
    env_in = np.maximum(np.abs(audio[0]), np.abs(audio[1]))
    att_c = np.exp(-1.0 / max(1.0, sr * attack_ms / 1000.0))
    rel_c = np.exp(-1.0 / max(1.0, sr * release_ms / 1000.0))

    b_att = [1.0 - att_c]
    a_att = [1.0, -att_c]
    b_rel = [1.0 - rel_c]
    a_rel = [1.0, -rel_c]
    fast_env = signal.lfilter(b_att, a_att, env_in)
    slow_env = signal.lfilter(b_rel, a_rel, np.maximum(env_in, fast_env))
    env = np.maximum(fast_env, slow_env)

    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
    over_db = np.maximum(0.0, env_db - threshold_db)
    gr_db = over_db * (1.0 - 1.0 / max(ratio, 1.0))
    gain_lin = 10.0 ** (-gr_db / 20.0)

    out = audio * gain_lin
    if makeup_match:
        in_rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-12
        out_rms = float(np.sqrt(np.mean(out ** 2))) + 1e-12
        out *= in_rms / out_rms
    return out, float(np.max(gr_db))


def _soft_saturate(audio: np.ndarray, drive: float = 1.2, mix: float = 0.35) -> np.ndarray:
    """Subtle odd/even harmonic saturation via tanh waveshaping with level matching."""
    if drive <= 1.01 or mix <= 0.01:
        return audio
    sat = np.tanh(audio * drive) / np.tanh(drive)
    out = (1.0 - mix) * audio + mix * sat
    in_rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-12
    out_rms = float(np.sqrt(np.mean(out ** 2))) + 1e-12
    return out * (in_rms / out_rms)


def _auto_de_resonance(audio: np.ndarray, sr: int, f_low: float = 200.0, f_high: float = 6500.0) -> Tuple[np.ndarray, List[float]]:
    """Find narrow resonant spikes in spectrum and notch them gently with narrow Q."""
    mono = 0.5 * (audio[0] + audio[1])
    f, pxx = signal.welch(mono[: min(len(mono), sr * 20)], fs=sr, nperseg=4096)
    mask = (f >= f_low) & (f <= f_high)
    if not np.any(mask):
        return audio, []
    f_sub = f[mask]
    db_sub = 10.0 * np.log10(np.maximum(pxx[mask], 1e-18))
    smooth = signal.medfilt(db_sub, kernel_size=15)
    diff = db_sub - smooth
    peaks, _ = signal.find_peaks(diff, height=5.5, distance=6)
    cut_freqs: List[float] = []
    out = audio
    for p in peaks[:3]:
        freq = float(f_sub[p])
        cut_db = -min(4.0, float(diff[p]) * 0.45)
        out = _peaking_eq(out, sr, freq, cut_db, q=6.0)
        cut_freqs.append(round(freq, 1))
    return out, cut_freqs


def _simple_plate_reverb(audio: np.ndarray, sr: int, bpm: float, wet: float = 0.15, predelay_div: float = 0.0625) -> np.ndarray:
    """Tempo-synced pre-delay + damped plate/gated reverb with 350 Hz HPF & 9 kHz LPF on return."""
    pre_ms = (60.0 / max(bpm, 60.0)) * 1000.0 * predelay_div
    pre_n = int(pre_ms * sr / 1000.0)
    tail_n = int(min(0.65, (60.0 / max(bpm, 60.0)) * 0.9) * sr)
    if tail_n < 100:
        return audio

    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 1.0, tail_n)
    ir_l = rng.standard_normal(tail_n) * np.exp(-6.0 * t)
    ir_r = rng.standard_normal(tail_n) * np.exp(-6.0 * t)
    ir_l /= np.sqrt(np.sum(ir_l ** 2)) + 1e-12
    ir_r /= np.sqrt(np.sum(ir_r ** 2)) + 1e-12

    rev_l = signal.fftconvolve(audio[0], ir_l, mode="full")[: audio.shape[1]]
    rev_r = signal.fftconvolve(audio[1], ir_r, mode="full")[: audio.shape[1]]
    rev = np.vstack([rev_l, rev_r])
    if pre_n > 0 and pre_n < rev.shape[1]:
        rev = np.pad(rev[:, :-pre_n], ((0, 0), (pre_n, 0)), mode="constant")

    rev = _butter_filter(rev, sr, 350.0, "highpass", order=2)
    rev = _butter_filter(rev, sr, 9000.0, "lowpass", order=2)
    return audio + wet * rev


# ---------------------------------------------------------------------------
# Subgenre-Specific Mix Profile Rules (30+ Subgenres)
# ---------------------------------------------------------------------------

def _get_subgenre_mix_profile(genre: str) -> Dict[str, Any]:
    """Return channel-level EQ, compression, saturation & aux-send styling for all 30+ subgenres."""
    g = (genre or "trap").strip().lower()

    # Category mapping for 34 subgenres
    cat_map = {
        "trap": "hiphop", "drill": "hiphop", "boombap": "hiphop", "jersey_club": "hiphop",
        "sexy_drill": "hiphop", "rage": "hiphop", "west_coast": "hiphop", "phonk": "hiphop", "lofi": "hiphop",
        "rnb": "rnb", "neo_soul": "rnb", "alt_rnb": "rnb", "afro_rnb": "rnb",
        "pop_mainstream": "pop", "synth_pop": "pop", "hyperpop": "pop", "indie_pop": "pop",
        "house": "electronic", "techno": "electronic", "edm_bass": "electronic", "dnb": "electronic", "trance": "electronic",
        "alt_rock": "rock", "pop_punk": "rock", "metal": "rock", "hard_rock": "rock",
        "afrobeats": "afrolatin", "amapiano": "afrolatin", "reggaeton": "afrolatin", "dancehall": "afrolatin",
        "turkce_pop": "acoustic_tr", "arabesk_trap": "acoustic_tr", "acoustic": "acoustic_tr", "jazz": "acoustic_tr",
    }
    cat = cat_map.get(g, "hiphop")

    # Defaults (Modern Hip-Hop / Trap baseline)
    cfg: Dict[str, Any] = {
        "genre": g,
        "category": cat,
        "kick_hpf": 28.0, "kick_body_hz": 55.0, "kick_body_db": 1.6, "kick_mud_hz": 320.0,
        "kick_click_hz": 3400.0, "kick_click_db": 1.8, "kick_ratio": 3.5, "kick_rel_ms": 90.0, "kick_sat": 0.25,
        "bass_hpf": 26.0, "bass_sat_low": 150.0, "bass_sat_high": 800.0, "bass_sat_mix": 0.45, "bass_ratio": 3.5,
        "snare_hpf": 110.0, "snare_body_hz": 200.0, "snare_snap_hz": 3200.0, "snare_air_db": 1.5, "snare_par_mix": 0.22,
        "hat_hpf": 250.0, "hat_deharsh_db": -2.0, "hat_air_db": -1.2,
        "melody_hpf": 140.0, "melody_air_db": 0.0, "melody_warm_sat": 0.18,
        "reverb_scale": 1.0, "delay_scale": 1.0,
        "default_reverb_char": "plate", "default_delay_char": "pingpong_8th",
        "tag": g.upper(),
    }

    if cat == "electronic":
        cfg.update({
            "kick_hpf": 32.0, "kick_body_hz": 50.0, "kick_body_db": 1.9, "kick_mud_hz": 250.0,
            "kick_click_hz": 2600.0, "kick_click_db": 1.6, "kick_ratio": 3.2, "kick_rel_ms": 62.0, "kick_sat": 0.16,
            "bass_hpf": 28.0, "bass_sat_low": 120.0, "bass_sat_high": 520.0, "bass_sat_mix": 0.22, "bass_ratio": 3.8,
            "snare_hpf": 145.0, "snare_body_hz": 220.0, "snare_snap_hz": 2600.0, "snare_air_db": 0.9, "snare_par_mix": 0.16,
            "hat_hpf": 320.0, "hat_deharsh_db": -1.5, "hat_air_db": 0.8,
            "melody_hpf": 150.0, "melody_air_db": 1.0, "melody_warm_sat": 0.14,
            "reverb_scale": 1.15, "delay_scale": 1.10,
            "default_reverb_char": "hall" if g in ("techno", "trance") else "room",
            "default_delay_char": "pingpong_8th",
        })
        if g == "techno":
            cfg["kick_body_hz"] = 48.0
            cfg["kick_click_hz"] = 2200.0
            cfg["bass_sat_mix"] = 0.20
            cfg["reverb_scale"] = 1.25
        elif g == "dnb":
            cfg["kick_hpf"] = 38.0
            cfg["kick_body_hz"] = 85.0
            cfg["snare_body_hz"] = 210.0
            cfg["snare_snap_hz"] = 3600.0
            cfg["reverb_scale"] = 0.80
        elif g == "edm_bass":
            cfg["bass_sat_mix"] = 0.55
            cfg["bass_sat_high"] = 1200.0

    elif g in ("boombap", "lofi"):
        cfg.update({
            "kick_hpf": 30.0, "kick_body_hz": 65.0, "kick_body_db": 1.7, "kick_mud_hz": 380.0,
            "kick_click_hz": 2100.0, "kick_click_db": 0.8, "kick_ratio": 2.6, "kick_rel_ms": 120.0, "kick_sat": 0.34,
            "bass_hpf": 34.0, "bass_sat_low": 100.0, "bass_sat_high": 450.0, "bass_sat_mix": 0.18, "bass_ratio": 2.8,
            "snare_hpf": 95.0, "snare_body_hz": 185.0, "snare_snap_hz": 2200.0, "snare_air_db": -1.2, "snare_par_mix": 0.18,
            "hat_hpf": 220.0, "hat_deharsh_db": -2.6, "hat_air_db": -2.0,
            "melody_hpf": 110.0, "melody_air_db": -1.6, "melody_warm_sat": 0.32,
            "reverb_scale": 0.82, "delay_scale": 0.78,
            "default_reverb_char": "room", "default_delay_char": "slap",
        })

    elif cat == "rock":
        cfg.update({
            "kick_hpf": 34.0, "kick_body_hz": 62.0, "kick_body_db": 1.4, "kick_mud_hz": 360.0,
            "kick_click_hz": 4600.0 if g == "metal" else 3600.0, "kick_click_db": 2.4, "kick_ratio": 4.0, "kick_rel_ms": 75.0, "kick_sat": 0.28,
            "bass_hpf": 35.0, "bass_sat_low": 180.0, "bass_sat_high": 1400.0, "bass_sat_mix": 0.32, "bass_ratio": 3.8,
            "snare_hpf": 105.0, "snare_body_hz": 195.0, "snare_snap_hz": 3500.0, "snare_air_db": 1.2, "snare_par_mix": 0.28,
            "hat_hpf": 280.0, "hat_deharsh_db": -2.4, "hat_air_db": -0.5,
            "melody_hpf": 105.0, "melody_air_db": 0.6, "melody_warm_sat": 0.26,
            "reverb_scale": 0.90 if g == "metal" else 1.05, "delay_scale": 0.85,
            "default_reverb_char": "room" if g == "metal" else "plate", "default_delay_char": "slap",
        })

    elif cat == "afrolatin":
        cfg.update({
            "kick_hpf": 30.0, "kick_body_hz": 58.0, "kick_body_db": 1.8, "kick_mud_hz": 300.0,
            "kick_click_hz": 2800.0, "kick_click_db": 1.4, "kick_ratio": 3.2, "kick_rel_ms": 85.0, "kick_sat": 0.22,
            "bass_hpf": 28.0, "bass_sat_low": 95.0, "bass_sat_high": 650.0, "bass_sat_mix": 0.30, "bass_ratio": 3.2,
            "snare_hpf": 120.0, "snare_body_hz": 210.0, "snare_snap_hz": 2900.0, "snare_air_db": 1.0, "snare_par_mix": 0.18,
            "hat_hpf": 280.0, "hat_deharsh_db": -1.6, "hat_air_db": 0.4,
            "melody_hpf": 130.0, "melody_air_db": 0.5, "melody_warm_sat": 0.20,
            "reverb_scale": 1.0, "delay_scale": 1.15,
            "default_reverb_char": "room", "default_delay_char": "pingpong_8th",
        })

    elif cat in ("rnb", "pop"):
        cfg.update({
            "kick_hpf": 28.0, "kick_body_hz": 54.0, "kick_body_db": 1.5, "kick_mud_hz": 310.0,
            "kick_click_hz": 3200.0, "kick_click_db": 1.4, "kick_ratio": 3.0, "kick_rel_ms": 95.0, "kick_sat": 0.20,
            "bass_hpf": 27.0, "bass_sat_low": 120.0, "bass_sat_high": 600.0, "bass_sat_mix": 0.24, "bass_ratio": 3.0,
            "snare_hpf": 115.0, "snare_body_hz": 200.0, "snare_snap_hz": 3100.0, "snare_air_db": 1.8 if cat == "pop" else 0.7, "snare_par_mix": 0.20,
            "hat_hpf": 260.0, "hat_deharsh_db": -2.0, "hat_air_db": 0.6 if cat == "pop" else -0.5,
            "melody_hpf": 125.0, "melody_air_db": 1.0 if cat == "pop" else 0.2, "melody_warm_sat": 0.22,
            "reverb_scale": 1.15, "delay_scale": 1.05,
            "default_reverb_char": "plate" if cat == "pop" else "hall", "default_delay_char": "pingpong_8th",
        })

    elif cat == "acoustic_tr":
        is_nat = g in ("acoustic", "jazz")
        cfg.update({
            "kick_hpf": 32.0, "kick_body_hz": 64.0, "kick_body_db": 1.1, "kick_mud_hz": 340.0,
            "kick_click_hz": 2400.0, "kick_click_db": 0.8, "kick_ratio": 2.2 if is_nat else 3.2, "kick_rel_ms": 115.0, "kick_sat": 0.14,
            "bass_hpf": 32.0, "bass_sat_low": 100.0, "bass_sat_high": 450.0, "bass_sat_mix": 0.12 if is_nat else 0.34, "bass_ratio": 2.4 if is_nat else 3.2,
            "snare_hpf": 100.0, "snare_body_hz": 190.0, "snare_snap_hz": 2600.0, "snare_air_db": 0.6, "snare_par_mix": 0.12 if is_nat else 0.20,
            "hat_hpf": 220.0, "hat_deharsh_db": -1.5, "hat_air_db": 0.0,
            "melody_hpf": 110.0, "melody_air_db": 0.7 if g == "turkce_pop" else 0.2, "melody_warm_sat": 0.18,
            "reverb_scale": 1.18, "delay_scale": 1.0,
            "default_reverb_char": "hall" if g in ("arabesk_trap", "jazz") else "plate", "default_delay_char": "pingpong_8th",
        })

    elif g in ("drill", "rage", "phonk"):
        cfg["bass_sat_mix"] = 0.58 if g == "rage" else 0.50
        cfg["kick_sat"] = 0.35
        cfg["snare_snap_hz"] = 3600.0
        cfg["reverb_scale"] = 0.88 if g == "drill" else 1.05
        cfg["default_reverb_char"] = "room" if g == "drill" else "plate"

    return cfg


def process_channel_by_role(
    stem: AudioStem,
    bpm: float = 140.0,
    macros: Optional[Dict[str, float]] = None,
    genre: str = "trap",
) -> None:
    """Apply role- and subgenre-specific DSP chain (skipped if stem is empty or locked)."""
    if stem.diagnostics.is_empty or stem.locked:
        return

    macros = macros or {}
    punch = float(macros.get("punch", 0.5))
    warmth = float(macros.get("warmth", 0.5))
    brightness = float(macros.get("brightness", 0.5))
    agg_808 = float(macros.get("808_aggression", 0.5))
    gcfg = _get_subgenre_mix_profile(genre)

    sr = stem.sr
    x = stem.audio
    role = stem.role
    soft_factor = 0.55 if stem.diagnostics.is_pre_limited else 1.0

    if role == "kick":
        x = _butter_filter(x, sr, gcfg["kick_hpf"], "highpass", order=2)
        x = _peaking_eq(x, sr, gcfg["kick_body_hz"], (gcfg["kick_body_db"] + 1.4 * punch) * soft_factor, q=1.2)
        x = _peaking_eq(x, sr, gcfg["kick_mud_hz"], -2.4 * soft_factor, q=1.3)
        x = _peaking_eq(x, sr, gcfg["kick_click_hz"], (gcfg["kick_click_db"] + 1.4 * punch) * soft_factor, q=1.4)
        x, gr = _compress(x, sr, threshold_db=-16.0, ratio=gcfg["kick_ratio"], attack_ms=24.0, release_ms=gcfg["kick_rel_ms"])
        x = _soft_saturate(x, drive=1.12 + 0.35 * warmth, mix=gcfg["kick_sat"] * soft_factor)
        x = _mono_below(x, sr, 120.0)
        stem.decision_log.append(
            f"Kick [{gcfg['tag']}]: {int(gcfg['kick_hpf'])}Hz HPF, {int(gcfg['kick_body_hz'])}Hz gövde, {int(gcfg['kick_click_hz'])}Hz atak, {gcfg['kick_ratio']:.1f}:1 comp (GR {gr:.1f}dB)."
        )

    elif role == "808":
        x = _butter_filter(x, sr, gcfg["bass_hpf"], "highpass", order=2)
        x = _mono_below(x, sr, 120.0)
        mid_band = _butter_filter(_butter_filter(x, sr, gcfg["bass_sat_low"], "highpass", 2), sr, gcfg["bass_sat_high"], "lowpass", 2)
        sat_mix = float(np.clip(gcfg["bass_sat_mix"] + 0.25 * (agg_808 - 0.5), 0.10, 0.85))
        sat_mid = _soft_saturate(mid_band, drive=1.25 + 1.4 * agg_808, mix=sat_mix)
        x = x + (sat_mid - mid_band) * 0.62
        stem.decision_log.append(
            f"808 [{gcfg['tag']}]: <120Hz mono, {int(gcfg['bass_sat_low'])}-{int(gcfg['bass_sat_high'])}Hz harmonik doygunluk (%{int(sat_mix*100)})."
        )

    elif role in {"snare", "clap"}:
        x = _butter_filter(x, sr, gcfg["snare_hpf"], "highpass", order=2)
        x = _peaking_eq(x, sr, gcfg["snare_body_hz"], 1.5 * soft_factor, q=1.2)
        x = _peaking_eq(x, sr, gcfg["snare_snap_hz"], (1.8 + 1.2 * punch) * soft_factor, q=1.3)
        x = _high_shelf(x, sr, 10000.0, (gcfg["snare_air_db"] + 1.2 * (brightness - 0.5)) * soft_factor)
        comp_par, _ = _compress(x, sr, threshold_db=-24.0, ratio=5.0, attack_ms=8.0, release_ms=70.0)
        pmix = float(gcfg["snare_par_mix"])
        x = (1.0 - pmix) * x + pmix * comp_par
        stem.decision_log.append(
            f"Snare/Clap [{gcfg['tag']}]: {int(gcfg['snare_body_hz'])}Hz gövde, {int(gcfg['snare_snap_hz'])}Hz çatlak, paralel comp (%{int(pmix*100)}) → Aux Reverb Send."
        )

    elif role in {"hat", "perc"}:
        x = _butter_filter(x, sr, gcfg["hat_hpf"], "highpass", order=2)
        x = _peaking_eq(x, sr, 4000.0, gcfg["hat_deharsh_db"], q=2.0)
        x = _peaking_eq(x, sr, 7500.0, gcfg["hat_air_db"] + 1.5 * (brightness - 0.5), q=1.8)
        stem.decision_log.append(f"Hi-hat/Perc [{gcfg['tag']}]: {int(gcfg['hat_hpf'])}Hz HPF, 4kHz sertlik ve 7.5kHz parlaklık dengesi.")

    elif role in {"piano", "keys"}:
        x = _butter_filter(x, sr, max(85.0, gcfg["melody_hpf"] - 35.0), "highpass", order=2)
        x = _peaking_eq(x, sr, 280.0, -1.5, q=1.0)
        x = _peaking_eq(x, sr, 2400.0, 1.0 + 1.2 * brightness + gcfg["melody_air_db"] * 0.4, q=1.1)
        x, gr = _compress(x, sr, threshold_db=-20.0, ratio=2.2, attack_ms=18.0, release_ms=140.0)
        x = _soft_saturate(x, drive=1.05 + 0.35 * warmth, mix=gcfg["melody_warm_sat"])
        stem.decision_log.append(f"Tuşlu/Piyano [{gcfg['tag']}]: 280Hz temizlik, 2.4kHz netlik, 2.2:1 comp (GR {gr:.1f}dB).")

    elif role in {"synth", "lead", "arp", "pluck", "bell"}:
        hpf = max(110.0, gcfg["melody_hpf"] + (30.0 if role in {"lead", "arp", "bell"} else 0.0))
        x = _butter_filter(x, sr, hpf, "highpass", order=2)
        x = _peaking_eq(x, sr, 320.0, -1.8, q=1.1)
        x = _peaking_eq(x, sr, 3800.0 if role == "lead" else 3000.0, 1.0 + 1.5 * (brightness - 0.5) + gcfg["melody_air_db"] * 0.6, q=1.0)
        x, gr = _compress(x, sr, threshold_db=-19.0, ratio=2.8, attack_ms=10.0, release_ms=100.0)
        x = _soft_saturate(x, drive=1.1 + 0.45 * warmth, mix=gcfg["melody_warm_sat"])
        stem.decision_log.append(f"Synth/Lead [{gcfg['tag']}]: {int(hpf)}Hz HPF, mid temizlik ve 2.8:1 kontrol.")

    elif role in {"strings", "brass", "flute_woodwind", "choir", "ethnic"}:
        x = _butter_filter(x, sr, 130.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 350.0, -1.4, q=1.0)
        x = _peaking_eq(x, sr, 2600.0, 1.0 + 1.2 * (brightness - 0.5) + gcfg["melody_air_db"] * 0.4, q=1.1)
        x, gr = _compress(x, sr, threshold_db=-21.0, ratio=2.2, attack_ms=20.0, release_ms=160.0)
        x = _soft_saturate(x, drive=1.05 + 0.3 * warmth, mix=gcfg["melody_warm_sat"])
        stem.decision_log.append(f"Akustik/Yaylı [{gcfg['tag']}]: 130Hz HPF, 2.6kHz ifade ve 2.2:1 dinamik.")

    elif role in {"guitar_clean", "guitar_heavy"}:
        x = _butter_filter(x, sr, 95.0 if role == "guitar_heavy" else 110.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 240.0, -2.0 if gcfg["category"] == "rock" else -1.6, q=1.1)
        x = _peaking_eq(x, sr, 3200.0, 1.5 * brightness + gcfg["melody_air_db"] * 0.4, q=1.0)
        x, gr = _compress(x, sr, threshold_db=-18.0, ratio=3.0, attack_ms=12.0, release_ms=110.0)
        x = _soft_saturate(x, drive=1.15 + 0.4 * warmth, mix=0.22)
        stem.decision_log.append(f"Gitar [{gcfg['tag']}]: alt-mid kontrol ve 3.2kHz belirginlik.")

    elif role in {"cymbal", "tom", "drum_loop"}:
        hpf = 250.0 if role == "cymbal" else (70.0 if role == "tom" else max(30.0, gcfg["kick_hpf"] + 5.0))
        x = _butter_filter(x, sr, hpf, "highpass", order=2)
        x, gr = _compress(x, sr, threshold_db=-16.0, ratio=2.5, attack_ms=14.0, release_ms=95.0)
        x = _soft_saturate(x, drive=1.12 + 0.3 * warmth, mix=gcfg["kick_sat"])
        stem.decision_log.append(f"Davul/Tom [{gcfg['tag']}]: {int(hpf)}Hz HPF, 2.5:1 glue (GR {gr:.1f}dB).")

    elif role in {"sub_bass", "reese_bass", "synth_bass", "bass_guitar", "bass"}:
        x = _butter_filter(x, sr, gcfg["bass_hpf"], "highpass", order=2)
        x = _mono_below(x, sr, 120.0)
        x = _peaking_eq(x, sr, 750.0 if role == "reese_bass" else 220.0, 1.0 + 1.2 * warmth, q=1.0)
        x, gr = _compress(x, sr, threshold_db=-17.0, ratio=gcfg["bass_ratio"], attack_ms=10.0, release_ms=90.0)
        x = _soft_saturate(x, drive=1.18 + 0.5 * warmth, mix=gcfg["bass_sat_mix"])
        stem.decision_log.append(f"Bas [{gcfg['tag']}]: <120Hz mono, {gcfg['bass_ratio']:.1f}:1 comp (GR {gr:.1f}dB).")

    elif role in {"melody", "vocal_sample", "vocal_lead", "vocal_double", "vocal_chorus", "vocal_harmony", "vocal_adlib"}:
        hpf = 110.0 if role in {"vocal_lead", "vocal_chorus", "vocal_double"} else gcfg["melody_hpf"]
        x = _butter_filter(x, sr, hpf, "highpass", order=2)
        x, cuts = _auto_de_resonance(x, sr, 250.0, 6000.0)
        x = _high_shelf(x, sr, 9000.0, (brightness - 0.5) * 3.0 + gcfg["melody_air_db"])
        note = f" (rezonans kesimi: {cuts} Hz)" if cuts else ""
        stem.decision_log.append(f"Melodi/Vokal [{gcfg['tag']}]: {int(hpf)}Hz HPF{note}.")

    elif role == "pad":
        x = _butter_filter(x, sr, 210.0, "highpass", order=2)
        x = _high_shelf(x, sr, 7000.0, -1.6 + gcfg["melody_air_db"] * 0.3)
        stem.decision_log.append(f"Pad/Atmosfer [{gcfg['tag']}]: 210Hz HPF, ipeksi tiz ve Aux Reverb Send.")

    elif role == "beat":
        x = _butter_filter(x, sr, 26.0, "highpass", order=2)
        stem.decision_log.append("Beat (2-Track): Orijinal miks korundu (sıfır delay/reverb, 26Hz sub temizliği + vokal cebi uyumu).")

    elif role == "fx":
        x = _butter_filter(x, sr, 50.0, "highpass", order=2)
        stem.decision_log.append("FX zinciri: 50Hz sub temizliği uygulandı.")

    stem.audio = x


def align_kick_808(
    kick: Optional[AudioStem],
    sub808: Optional[AudioStem],
    bpm: float = 140.0,
) -> None:
    """
    Kick–808 relationship:
    1. Polarity test: pick polarity maximizing 30-100 Hz summed energy
    2. Multiband 40-100 Hz sidechain ducking triggered by kick envelope
    """
    if kick is None or sub808 is None or kick.diagnostics.is_empty or sub808.diagnostics.is_empty:
        return
    if sub808.locked:
        return

    sr = kick.sr
    k_sub = _butter_filter(_butter_filter(kick.audio, sr, 30.0, "highpass", 2), sr, 100.0, "lowpass", 2)
    s_sub = _butter_filter(_butter_filter(sub808.audio, sr, 30.0, "highpass", 2), sr, 100.0, "lowpass", 2)

    e_pos = float(np.sum((k_sub + s_sub) ** 2))
    e_neg = float(np.sum((k_sub - s_sub) ** 2))
    if e_neg > e_pos * 1.03:
        sub808.audio *= -1.0
        s_sub *= -1.0
        sub808.decision_log.append("Kick-808 polarite testi: 30-100Hz toplam enerjisini artırmak için 808 fazı ters çevrildi.")

    k_env = np.maximum(np.abs(kick.audio[0]), np.abs(kick.audio[1]))
    rel_ms = np.clip((60.0 / max(bpm, 60.0)) * 1000.0 * 0.25, 60.0, 220.0)
    rel_c = np.exp(-1.0 / max(1.0, sr * rel_ms / 1000.0))
    att_c = np.exp(-1.0 / max(1.0, sr * 0.001))

    env = signal.lfilter([1.0 - rel_c], [1.0, -rel_c], signal.lfilter([1.0 - att_c], [1.0, -att_c], k_env))
    thresh = 0.08 * float(np.max(env) + 1e-12)
    sc_gain = np.where(env > thresh, 10.0 ** (-3.2 / 20.0 * np.minimum(1.0, (env - thresh) / (thresh + 1e-12))), 1.0)

    low_808 = _butter_filter(sub808.audio, sr, 100.0, "lowpass", 3)
    high_808 = sub808.audio - low_808
    sub808.audio = low_808 * sc_gain + high_808
    sub808.decision_log.append(
        f"Kick-808 40-100Hz multiband sidechain uygulandı (-3.2 dB max, release={rel_ms:.0f} ms)."
    )


# ---------------------------------------------------------------------------
# Shared Aux Send Buses (Reverb & Delay) + Group Buses (Drum/Bass/Music/Vocal)
# ---------------------------------------------------------------------------

DEFAULT_ROLE_SENDS: Dict[str, Tuple[int, int]] = {
    # role: (reverb_pct, delay_pct)
    "vocal_lead": (18, 12),
    "vocal_chorus": (24, 16),
    "vocal_double": (22, 10),
    "vocal_harmony": (32, 18),
    "vocal_adlib": (34, 38),
    "vocal_sample": (18, 14),
    "snare": (11, 0),
    "clap": (13, 0),
    "perc": (8, 4),
    "hat": (4, 0),
    "cymbal": (12, 0),
    "tom": (10, 0),
    "drum_loop": (6, 0),
    "pad": (26, 10),
    "strings": (24, 6),
    "choir": (28, 8),
    "piano": (16, 8),
    "keys": (16, 10),
    "bell": (18, 14),
    "pluck": (14, 12),
    "arp": (12, 14),
    "lead": (16, 16),
    "synth": (14, 10),
    "melody": (14, 10),
    "flute_woodwind": (20, 12),
    "brass": (14, 4),
    "ethnic": (18, 10),
    "guitar_clean": (16, 12),
    "guitar_heavy": (8, 4),
    "fx": (20, 22),
    "kick": (0, 0),
    "808": (0, 0),
    "sub_bass": (0, 0),
    "reese_bass": (0, 0),
    "synth_bass": (0, 0),
    "bass_guitar": (0, 0),
    "bass": (0, 0),
    "beat": (0, 0),
}

DRUM_ROLES = {"kick", "snare", "clap", "hat", "cymbal", "tom", "perc", "drum_loop"}
BASS_ROLES = {"808", "sub_bass", "reese_bass", "synth_bass", "bass_guitar", "bass"}
VOCAL_ROLES = {"vocal_lead", "vocal_double", "vocal_chorus", "vocal_harmony", "vocal_adlib"}


def get_bus_target_for_role(role: str) -> str:
    r = (role or "unknown").lower()
    if r in DRUM_ROLES:
        return "drum"
    if r in BASS_ROLES:
        return "bass"
    if r in VOCAL_ROLES:
        return "vocal"
    return "music"


def _compute_bus_metrics(audio: np.ndarray, gr_db: float = 0.0) -> Dict[str, Any]:
    if audio.size == 0 or np.max(np.abs(audio)) < 1e-8:
        return {"rms_db": -70.0, "peak_db": -70.0, "gr_db": round(float(gr_db), 2), "clipping": False, "active": False}
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))
    rms_db = round(float(20.0 * np.log10(max(rms, 1e-12))), 1)
    peak_db = round(float(20.0 * np.log10(max(peak, 1e-12))), 1)
    return {
        "rms_db": rms_db,
        "peak_db": peak_db,
        "gr_db": round(float(gr_db), 2),
        "clipping": bool(peak_db > -0.3),
        "active": True,
    }


def _render_aux_reverb_return(
    send_sum: np.ndarray,
    sr: int,
    bpm: float,
    char_mode: str = "plate",
    duck_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """Process shared Aux Reverb Bus with character IR, 300Hz HPF / 8.5kHz LPF, and sidechain ducking."""
    if send_sum.shape[1] == 0 or np.max(np.abs(send_sum)) < 1e-7:
        return np.zeros_like(send_sum), "Sinyal yok"

    char = (char_mode or "plate").lower()
    beat_sec = 60.0 / max(bpm, 60.0)
    if char == "room":
        decay_sec = min(0.42, beat_sec * 0.65)
        pre_div = 0.03125
        damp = 8.5
        label = "Room (Doğal & Sıkı)"
    elif char == "hall":
        decay_sec = min(1.35, beat_sec * 2.1)
        pre_div = 0.125
        damp = 4.2
        label = "Hall (Derin & Sinematik)"
    else:
        decay_sec = min(0.75, beat_sec * 1.15)
        pre_div = 0.0625
        damp = 5.8
        label = "Plate (Parlak Stüdyo)"

    tail_n = max(128, int(decay_sec * sr))
    pre_n = int((beat_sec * 1000.0 * pre_div) * sr / 1000.0)
    rng = np.random.default_rng(19 if char == "plate" else (31 if char == "room" else 47))
    t = np.linspace(0.0, 1.0, tail_n)
    ir_l = rng.standard_normal(tail_n) * np.exp(-damp * t)
    ir_r = rng.standard_normal(tail_n) * np.exp(-damp * t)
    ir_l /= np.sqrt(np.sum(ir_l ** 2)) + 1e-12
    ir_r /= np.sqrt(np.sum(ir_r ** 2)) + 1e-12

    rev_l = signal.fftconvolve(send_sum[0], ir_l, mode="full")[: send_sum.shape[1]]
    rev_r = signal.fftconvolve(send_sum[1], ir_r, mode="full")[: send_sum.shape[1]]
    rev = np.vstack([rev_l, rev_r])
    if 0 < pre_n < rev.shape[1]:
        rev = np.pad(rev[:, :-pre_n], ((0, 0), (pre_n, 0)), mode="constant")

    # Clean Return EQ: 300 Hz HPF + 8.5 kHz LPF
    rev = _butter_filter(rev, sr, 300.0, "highpass", order=2)
    rev = _butter_filter(rev, sr, 8500.0, "lowpass", order=2)

    # Sidechain Ducking from Vocal (or Kick)
    duck_note = "Sabit Return"
    if duck_ref is not None and np.max(np.abs(duck_ref)) > 1e-6:
        ref_env = np.maximum(np.abs(duck_ref[0]), np.abs(duck_ref[1]))
        rel_c = np.exp(-1.0 / max(1.0, sr * 0.14))
        env = signal.lfilter([1.0 - rel_c], [1.0, -rel_c], ref_env)
        thr = 0.10 * float(np.max(env) + 1e-12)
        duck_gain = np.where(env > thr, 10.0 ** (-3.6 / 20.0 * np.minimum(1.0, (env - thr) / (thr + 1e-12))), 1.0)
        rev *= duck_gain
        duck_note = "Vokal/Kick Sidechain Ducking (-3.6 dB)"

    return rev, f"{label} · 300Hz HPF / 8.5kHz LPF · {duck_note}"


def _render_aux_delay_return(
    send_sum: np.ndarray,
    sr: int,
    bpm: float,
    char_mode: str = "pingpong_8th",
    duck_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """Process shared Aux Delay Bus (Slap, 1/8 Ping-Pong, 1/4 Throw) with 400Hz HPF / 5.5kHz LPF & ducking."""
    n = send_sum.shape[1]
    if n == 0 or np.max(np.abs(send_sum)) < 1e-7:
        return np.zeros_like(send_sum), "Sinyal yok"

    char = (char_mode or "pingpong_8th").lower()
    beat_sec = 60.0 / max(bpm, 60.0)
    out = np.zeros_like(send_sum, dtype=np.float64)

    if char == "slap":
        d_l = max(1, int(0.088 * sr))
        d_r = max(1, int(0.112 * sr))
        if d_l < n:
            out[0, d_l:] += send_sum[0, :-d_l] * 0.58
        if d_r < n:
            out[1, d_r:] += send_sum[1, :-d_r] * 0.54
        label = "Slap Delay (88/112 ms)"
    elif char == "quarter":
        d_n = max(1, int(beat_sec * sr))
        mono_in = 0.5 * (send_sum[0] + send_sum[1])
        for tap, fb in ((1, 0.42), (2, 0.21), (3, 0.10)):
            off = d_n * tap
            if off < n:
                out[0, off:] += mono_in[:-off] * fb
                out[1, off:] += mono_in[:-off] * fb
        label = "1/4 Note Throw Delay"
    else:
        d8 = max(1, int((beat_sec * 0.5) * sr))
        mono_in = 0.5 * (send_sum[0] + send_sum[1])
        for tap, fb in ((1, 0.48), (2, 0.26), (3, 0.14), (4, 0.07)):
            off = d8 * tap
            if off < n:
                ch = 0 if (tap % 2 == 1) else 1
                out[ch, off:] += mono_in[:-off] * fb
        label = "1/8 Ping-Pong Delay"

    # Analog tape-style clean return EQ: 400 Hz HPF + 5.5 kHz LPF
    out = _butter_filter(out, sr, 400.0, "highpass", order=2)
    out = _butter_filter(out, sr, 5500.0, "lowpass", order=2)

    duck_note = "Sabit Return"
    if duck_ref is not None and np.max(np.abs(duck_ref)) > 1e-6:
        ref_env = np.maximum(np.abs(duck_ref[0]), np.abs(duck_ref[1]))
        rel_c = np.exp(-1.0 / max(1.0, sr * 0.16))
        env = signal.lfilter([1.0 - rel_c], [1.0, -rel_c], ref_env)
        thr = 0.10 * float(np.max(env) + 1e-12)
        duck_gain = np.where(env > thr, 10.0 ** (-4.0 / 20.0 * np.minimum(1.0, (env - thr) / (thr + 1e-12))), 1.0)
        out *= duck_gain
        duck_note = "Vokal Sidechain Ducking (-4.0 dB)"

    return out, f"{label} · 400Hz HPF / 5.5kHz LPF · {duck_note}"


def process_buses_and_aux(
    stems: List[AudioStem],
    bpm: float = 140.0,
    genre: str = "trap",
    macros: Optional[Dict[str, float]] = None,
    stem_sends: Optional[Dict[str, Dict[str, float]]] = None,
    aux_characters: Optional[Dict[str, str]] = None,
    bus_states: Optional[Dict[str, Dict[str, bool]]] = None,
    baked_fx_map: Optional[Dict[str, Dict[str, bool]]] = None,
) -> Tuple[Dict[str, np.ndarray], List[str], Dict[str, Any]]:
    """
    Group stems into Drum, Bass, Music, Vocal Buses AND render shared Aux Reverb & Aux Delay Send Buses.
    Returns (buses_dict, bus_logs, bus_telemetry).
    """
    macros = macros or {}
    stem_sends = stem_sends or {}
    aux_characters = aux_characters or {}
    bus_states = bus_states or {}
    baked_fx_map = baked_fx_map or {}

    warmth = float(macros.get("warmth", 0.5))
    gcfg = _get_subgenre_mix_profile(genre)
    sr = stems[0].sr if stems else 48000
    n_samples = max((st.audio.shape[1] for st in stems), default=0)
    logs: List[str] = []

    drum_bus = np.zeros((2, n_samples), dtype=np.float64)
    bass_bus = np.zeros((2, n_samples), dtype=np.float64)
    music_bus = np.zeros((2, n_samples), dtype=np.float64)
    vocal_bus = np.zeros((2, n_samples), dtype=np.float64)
    aux_rev_send = np.zeros((2, n_samples), dtype=np.float64)
    aux_dly_send = np.zeros((2, n_samples), dtype=np.float64)

    contributors: Dict[str, List[Dict[str, Any]]] = {
        "drum": [], "bass": [], "music": [], "vocal": [], "aux_reverb": [], "aux_delay": []
    }

    has_vocals = any(st.role in VOCAL_ROLES and not st.diagnostics.is_empty for st in stems)

    for st in stems:
        if st.diagnostics.is_empty:
            continue
        _slen = st.audio.shape[1]
        b_target = get_bus_target_for_role(st.role)
        if b_target == "drum":
            drum_bus[:, :_slen] += st.audio
        elif b_target == "bass":
            bass_bus[:, :_slen] += st.audio
        elif b_target == "vocal":
            vocal_bus[:, :_slen] += st.audio
        elif st.role != "beat":
            music_bus[:, :_slen] += st.audio
        else:
            # 2-Track Beat contributes to music_bus for monitoring/carving
            music_bus[:, :_slen] += st.audio

        contributors[b_target].append({
            "name": st.name,
            "role": st.role,
            "send_pct": 100,
            "detail": f"Ana grup yönlendirmesi → {b_target.upper()} BUS",
        })

        # Compute Aux Reverb & Aux Delay Send %
        def_rev, def_dly = DEFAULT_ROLE_SENDS.get(st.role, (10, 6))
        rev_pct = float(def_rev) * float(gcfg["reverb_scale"])
        dly_pct = float(def_dly) * float(gcfg["delay_scale"])

        ov = stem_sends.get(st.name) or stem_sends.get(st.role) or {}
        if "reverb" in ov and ov["reverb"] is not None:
            rev_pct = float(ov["reverb"])
        if "delay" in ov and ov["delay"] is not None:
            dly_pct = float(ov["delay"])

        # Double-reverb protection
        baked = baked_fx_map.get(st.name) or {}
        baked_note = ""
        if baked.get("baked_reverb") and rev_pct > 4.0 and "reverb" not in ov:
            rev_pct = min(rev_pct * 0.25, 4.0)
            baked_note = " (Gömülü reverb koruması)"

        rev_pct = float(np.clip(rev_pct, 0.0, 100.0))
        dly_pct = float(np.clip(dly_pct, 0.0, 100.0))

        if rev_pct >= 1.0:
            aux_rev_send[:, :_slen] += st.audio * (rev_pct / 100.0)
            contributors["aux_reverb"].append({
                "name": st.name,
                "role": st.role,
                "send_pct": int(round(rev_pct)),
                "detail": f"%{int(round(rev_pct))} Reverb Send{baked_note}",
            })
        if dly_pct >= 1.0:
            aux_dly_send[:, :_slen] += st.audio * (dly_pct / 100.0)
            contributors["aux_delay"].append({
                "name": st.name,
                "role": st.role,
                "send_pct": int(round(dly_pct)),
                "detail": f"%{int(round(dly_pct))} Delay Send",
            })

    # Bus FX Processing (respecting per-bus Bypass)
    def _is_bypassed(bname: str) -> bool:
        return bool((bus_states.get(bname) or {}).get("bypass", False))

    gr_d = gr_m = gr_v = 0.0
    drum_fx = ["2:1 Glue Comp", f"Analog Warmth ({gcfg['tag']})"]
    if np.max(np.abs(drum_bus)) > 1e-6 and not _is_bypassed("drum"):
        drum_bus, gr_d = _compress(drum_bus, sr, threshold_db=-14.0, ratio=2.0, attack_ms=28.0, release_ms=140.0)
        drum_bus = _soft_saturate(drum_bus, drive=1.1 + 0.25 * warmth, mix=0.20)
        logs.append(f"Drum Bus [{gcfg['tag']}]: 2:1 glue kompresyon (GR {gr_d:.1f}dB) ve analog doygunluk.")

    bass_fx = ["<120Hz Mono Kilidi", "Sub Faz Kontrolü"]
    if np.max(np.abs(bass_bus)) > 1e-6 and not _is_bypassed("bass"):
        bass_bus = _mono_below(bass_bus, sr, 120.0)
        logs.append(f"Bass Bus [{gcfg['tag']}]: 120Hz altı mono kilidi ve tek merkez sub yönetimi.")

    music_fx = ["1-3kHz Vokal Cebi (-1.8dB)" if has_vocals else "Enstrüman Dengesi", "1.8:1 Glue Comp"]
    if np.max(np.abs(music_bus)) > 1e-6 and not _is_bypassed("music"):
        if has_vocals:
            music_bus = _peaking_eq(music_bus, sr, 2000.0, -1.8, q=1.1)
        music_bus, gr_m = _compress(music_bus, sr, threshold_db=-16.0, ratio=1.8, attack_ms=20.0, release_ms=150.0)
        logs.append(f"Music Bus [{gcfg['tag']}]: {'1-3kHz vokal cebi + ' if has_vocals else ''}1.8:1 glue comp (GR {gr_m:.1f}dB).")

    vocal_fx = ["Opto-Glue 2.2:1 Comp", "3.5kHz Parlaklık + De-Harsh"]
    if np.max(np.abs(vocal_bus)) > 1e-6 and not _is_bypassed("vocal"):
        vocal_bus = _peaking_eq(vocal_bus, sr, 3500.0, 0.9, q=1.0)
        vocal_bus, gr_v = _compress(vocal_bus, sr, threshold_db=-17.0, ratio=2.2, attack_ms=16.0, release_ms=120.0)
        logs.append(f"Vocal Bus [{gcfg['tag']}]: 2.2:1 vokal grup glue (GR {gr_v:.1f}dB) ve 3.5kHz netlik.")

    # Duck reference: Vocal Bus if vocals exist, else Drum Kick/Bus
    duck_ref = vocal_bus if np.max(np.abs(vocal_bus)) > 1e-6 else drum_bus

    rev_char = str(aux_characters.get("reverb") or gcfg["default_reverb_char"])
    dly_char = str(aux_characters.get("delay") or gcfg["default_delay_char"])

    if _is_bypassed("aux_reverb"):
        aux_reverb = np.zeros_like(aux_rev_send)
        rev_desc = "Bypassed"
    else:
        aux_reverb, rev_desc = _render_aux_reverb_return(aux_rev_send, sr, bpm=bpm, char_mode=rev_char, duck_ref=duck_ref)
        if np.max(np.abs(aux_reverb)) > 1e-6:
            logs.append(f"Aux Reverb Bus: {rev_desc} ({len(contributors['aux_reverb'])} kanal bağlı).")

    if _is_bypassed("aux_delay"):
        aux_delay = np.zeros_like(aux_dly_send)
        dly_desc = "Bypassed"
    else:
        aux_delay, dly_desc = _render_aux_delay_return(aux_dly_send, sr, bpm=bpm, char_mode=dly_char, duck_ref=duck_ref)
        if np.max(np.abs(aux_delay)) > 1e-6:
            logs.append(f"Aux Delay Bus: {dly_desc} ({len(contributors['aux_delay'])} kanal bağlı).")

    buses = {
        "drum": drum_bus,
        "bass": bass_bus,
        "music": music_bus,
        "vocal": vocal_bus,
        "aux_reverb": aux_reverb,
        "aux_delay": aux_delay,
    }

    telemetry = {
        "drum": {
            "label": "Drum Bus",
            "fx_list": drum_fx,
            "contributors": contributors["drum"],
            **_compute_bus_metrics(drum_bus, gr_d),
        },
        "bass": {
            "label": "Bass Bus",
            "fx_list": bass_fx,
            "contributors": contributors["bass"],
            **_compute_bus_metrics(bass_bus, 0.0),
        },
        "music": {
            "label": "Music Bus",
            "fx_list": music_fx,
            "contributors": contributors["music"],
            **_compute_bus_metrics(music_bus, gr_m),
        },
        "vocal": {
            "label": "Vocal Bus",
            "fx_list": vocal_fx,
            "contributors": contributors["vocal"],
            **_compute_bus_metrics(vocal_bus, gr_v),
        },
        "aux_reverb": {
            "label": "Aux Reverb",
            "character": rev_char,
            "fx_list": [rev_desc],
            "contributors": contributors["aux_reverb"],
            **_compute_bus_metrics(aux_reverb, 0.0),
        },
        "aux_delay": {
            "label": "Aux Delay",
            "character": dly_char,
            "fx_list": [dly_desc],
            "contributors": contributors["aux_delay"],
            **_compute_bus_metrics(aux_delay, 0.0),
        },
    }

    return buses, logs, telemetry


def process_buses(
    stems: List[AudioStem],
    macros: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Backward-compatible wrapper around process_buses_and_aux."""
    buses, logs, _ = process_buses_and_aux(stems, macros=macros)
    return buses, logs


def stage_pre_master_headroom(
    audio: np.ndarray,
    has_vocals: bool = False,
) -> Tuple[np.ndarray, float, float, str]:
    """
    Stage the summed MIXED audio to exact pre-master headroom before Mastering:
      - Beat only (no vocals): -6.0 dBFS peak
      - Beat + Vocals:         -3.0 dBFS peak
    """
    target_peak_db = -3.0 if has_vocals else -6.0
    if audio.size == 0:
        return audio, -70.0, target_peak_db, "Boş sinyal; headroom atlandı."
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        return audio, -70.0, target_peak_db, "Sessiz miks; headroom atlandı."
    before_db = float(20.0 * np.log10(peak))
    gain = (10.0 ** (target_peak_db / 20.0)) / peak
    staged = audio * gain
    mode_lbl = "Beat + Vokal" if has_vocals else "Sadece Beat"
    msg = (
        f"Pre-Master Headroom ({mode_lbl}): Miks çıkışı {before_db:+.1f} dBFS → "
        f"{target_peak_db:.1f} dBFS peak seviyesine oturtuldu (Mastering hazır)."
    )
    return staged, round(before_db, 2), target_peak_db, msg
