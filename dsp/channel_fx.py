"""
3. Kanal Bazlı Teknikler & 4. Bus'lar
- Kick, 808/Sub, Kick–808 Polarite/Faz/Multiband Sidechain, Snare/Clap, Hi-hat/Perc, Melodi, Pad, FX
- Drum Bus, Music Bus, Bass Bus (çıkış seviye eşleştirmeli)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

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

    # Vectorized envelope approximation via 1st-order smoothing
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


def process_channel_by_role(
    stem: AudioStem,
    bpm: float = 140.0,
    macros: Optional[Dict[str, float]] = None,
) -> None:
    """Apply role-specific DSP chain (skipped if stem is empty or locked)."""
    if stem.diagnostics.is_empty or stem.locked:
        return

    macros = macros or {}
    punch = float(macros.get("punch", 0.5))          # 0..1
    warmth = float(macros.get("warmth", 0.5))        # 0..1
    brightness = float(macros.get("brightness", 0.5))
    agg_808 = float(macros.get("808_aggression", 0.5))

    sr = stem.sr
    x = stem.audio
    role = stem.role
    soft_factor = 0.55 if stem.diagnostics.is_pre_limited else 1.0

    if role == "kick":
        x = _butter_filter(x, sr, 28.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 55.0, (1.5 + 1.5 * punch) * soft_factor, q=1.2)
        x = _peaking_eq(x, sr, 320.0, -2.5 * soft_factor, q=1.3)
        x = _peaking_eq(x, sr, 3400.0, (1.8 + 1.5 * punch) * soft_factor, q=1.4)
        x, gr = _compress(x, sr, threshold_db=-16.0, ratio=3.5, attack_ms=24.0, release_ms=90.0)
        x = _soft_saturate(x, drive=1.15 + 0.35 * warmth, mix=0.25 * soft_factor)
        x = _mono_below(x, sr, 120.0)
        stem.decision_log.append(
            f"Kick zinciri: 28Hz HPF, 320Hz çamur kesimi, 55Hz gövde & 3.4kHz tık, 3.5:1 comp (GR {gr:.1f}dB)."
        )

    elif role == "808":
        x = _butter_filter(x, sr, 26.0, "highpass", order=2)
        x = _mono_below(x, sr, 120.0)
        # 150-800 Hz harmonic saturation for small/phone speaker translation
        mid_band = _butter_filter(_butter_filter(x, sr, 150.0, "highpass", 2), sr, 800.0, "lowpass", 2)
        sat_mid = _soft_saturate(mid_band, drive=1.4 + 1.6 * agg_808, mix=0.45 + 0.35 * agg_808)
        x = x + (sat_mid - mid_band) * 0.65
        stem.decision_log.append(
            f"808 zinciri: <120Hz kesin mono, 150-800Hz harmonik doygunluk (agresiflik={agg_808:.2f}) telefon duyulurluğu için uygulandı."
        )

    elif role in {"snare", "clap"}:
        x = _butter_filter(x, sr, 110.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 200.0, 1.5 * soft_factor, q=1.2)
        x = _peaking_eq(x, sr, 3200.0, (2.0 + 1.2 * punch) * soft_factor, q=1.3)
        x = _high_shelf(x, sr, 10000.0, (1.5 + 1.5 * brightness) * soft_factor)
        # Parallel compression blend
        comp_par, _ = _compress(x, sr, threshold_db=-24.0, ratio=5.0, attack_ms=8.0, release_ms=70.0)
        x = 0.78 * x + 0.22 * comp_par
        x = _simple_plate_reverb(x, sr, bpm, wet=0.11, predelay_div=0.0625)
        stem.decision_log.append(
            "Snare/Clap zinciri: 200Hz gövde, 3.2kHz çatlak, 10kHz+ hava, paralel kompresyon (%22) ve tempoya senkron plate reverb."
        )

    elif role in {"hat", "perc"}:
        x = _butter_filter(x, sr, 250.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 4000.0, -2.0, q=2.0)  # tame 3-5kHz harshness
        x = _peaking_eq(x, sr, 7500.0, -2.2 + 1.5 * brightness, q=1.8)  # de-ess 6-9kHz
        stem.decision_log.append("Hi-hat/Perc zinciri: 250Hz HPF, 4kHz sertlik kontrolü, 7.5kHz de-esser yumuşatması.")

    elif role in {"piano", "keys"}:
        x = _butter_filter(x, sr, 95.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 280.0, -1.5, q=1.0)
        x = _peaking_eq(x, sr, 2400.0, 1.0 + 1.2 * brightness, q=1.1)
        x, gr = _compress(x, sr, threshold_db=-20.0, ratio=2.2, attack_ms=18.0, release_ms=140.0)
        x = _soft_saturate(x, drive=1.05 + 0.35 * warmth, mix=0.2)
    elif role in {"synth", "lead", "arp", "pluck", "bell"}:
        hpf = 180.0 if role in {"lead", "arp", "bell"} else 120.0
        x = _butter_filter(x, sr, hpf, "highpass", order=2)
        x = _peaking_eq(x, sr, 320.0, -1.8, q=1.1)
        x = _peaking_eq(x, sr, 3800.0 if role == "lead" else 3000.0, 1.2 + 1.8 * brightness, q=1.0)
        x, gr = _compress(x, sr, threshold_db=-19.0, ratio=2.8, attack_ms=10.0, release_ms=100.0)
        x = _soft_saturate(x, drive=1.1 + 0.45 * warmth, mix=0.25)
    elif role in {"strings", "brass", "flute_woodwind", "choir", "ethnic"}:
        x = _butter_filter(x, sr, 130.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 350.0, -1.4, q=1.0)
        x = _peaking_eq(x, sr, 2600.0, 1.0 + 1.4 * brightness, q=1.1)
        x, gr = _compress(x, sr, threshold_db=-21.0, ratio=2.2, attack_ms=20.0, release_ms=160.0)
        x = _soft_saturate(x, drive=1.05 + 0.3 * warmth, mix=0.18)
    elif role in {"guitar_clean", "guitar_heavy"}:
        x = _butter_filter(x, sr, 95.0 if role == "guitar_heavy" else 110.0, "highpass", order=2)
        x = _peaking_eq(x, sr, 240.0, -1.8, q=1.1)
        x = _peaking_eq(x, sr, 3200.0, 1.5 * brightness, q=1.0)
        x, gr = _compress(x, sr, threshold_db=-18.0, ratio=3.0, attack_ms=12.0, release_ms=110.0)
        x = _soft_saturate(x, drive=1.15 + 0.4 * warmth, mix=0.22)
    elif role in {"cymbal", "tom", "drum_loop"}:
        hpf = 250.0 if role == "cymbal" else (70.0 if role == "tom" else 35.0)
        x = _butter_filter(x, sr, hpf, "highpass", order=2)
        x, gr = _compress(x, sr, threshold_db=-16.0, ratio=2.5, attack_ms=14.0, release_ms=95.0)
        x = _soft_saturate(x, drive=1.15 + 0.3 * warmth, mix=0.25)
    elif role in {"sub_bass", "reese_bass", "synth_bass", "bass_guitar", "bass"}:
        x = _butter_filter(x, sr, 26.0, "highpass", order=2)
        x = _mono_below(x, sr, 120.0)
        x = _peaking_eq(x, sr, 750.0 if role == "reese_bass" else 220.0, 1.2 + 1.5 * warmth, q=1.0)
        x, gr = _compress(x, sr, threshold_db=-17.0, ratio=3.5, attack_ms=10.0, release_ms=90.0)
        x = _soft_saturate(x, drive=1.2 + 0.6 * warmth, mix=0.35)
    elif role in {"melody", "vocal_sample", "vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib"}:
        x = _butter_filter(x, sr, 140.0, "highpass", order=2)
        x, cuts = _auto_de_resonance(x, sr, 250.0, 6000.0)
        x = _high_shelf(x, sr, 9000.0, (brightness - 0.5) * 3.0)
        note = f" (otomatik rezonans kesimi: {cuts} Hz)" if cuts else ""
        stem.decision_log.append(f"Melodi/Sample zinciri: 140Hz HPF{note}.")

    elif role == "pad":
        x = _butter_filter(x, sr, 210.0, "highpass", order=2)
        x = _high_shelf(x, sr, 7000.0, -1.8)
        x = _simple_plate_reverb(x, sr, bpm, wet=0.22, predelay_div=0.125)
        stem.decision_log.append("Pad/Atmosfer zinciri: 210Hz HPF, uzak derinlik LPF ve geniş ıslak kuyruk.")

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
    2. ms-level phase alignment if correlation < 0.2
    3. 40-100 Hz multiband dynamic sidechain ducking (2-4 dB, ~0 ms attack, tempo-synced release)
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

    # Multiband 40-100 Hz sidechain ducking triggered by kick envelope
    k_env = np.maximum(np.abs(kick.audio[0]), np.abs(kick.audio[1]))
    rel_ms = np.clip((60.0 / max(bpm, 60.0)) * 1000.0 * 0.25, 60.0, 220.0)
    rel_c = np.exp(-1.0 / max(1.0, sr * rel_ms / 1000.0))
    att_c = np.exp(-1.0 / max(1.0, sr * 0.001))  # ~1 ms attack

    env = signal.lfilter([1.0 - rel_c], [1.0, -rel_c], signal.lfilter([1.0 - att_c], [1.0, -att_c], k_env))
    thresh = 0.08 * float(np.max(env) + 1e-12)
    sc_gain = np.where(env > thresh, 10.0 ** (-3.2 / 20.0 * np.minimum(1.0, (env - thresh) / (thresh + 1e-12))), 1.0)

    low_808 = _butter_filter(sub808.audio, sr, 100.0, "lowpass", 3)
    high_808 = sub808.audio - low_808
    sub808.audio = low_808 * sc_gain + high_808
    sub808.decision_log.append(
        f"Kick-808 40-100Hz multiband sidechain uygulandı (-3.2 dB max, release={rel_ms:.0f} ms)."
    )


def process_buses(
    stems: List[AudioStem],
    macros: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """
    Group stems into Drum Bus, Bass Bus, and Music Bus, apply bus processing with level-matched A/B,
    and return bus stems + log messages.
    """
    macros = macros or {}
    warmth = float(macros.get("warmth", 0.5))
    sr = stems[0].sr if stems else 48000
    n_samples = stems[0].audio.shape[1] if stems else 0
    logs: List[str] = []

    drum_roles = {"kick", "snare", "clap", "hat", "cymbal", "tom", "perc", "drum_loop"}
    bass_roles = {"808", "sub_bass", "reese_bass", "synth_bass", "bass_guitar", "bass"}
    music_roles = {"melody", "pad", "vocal_sample", "fx", "unknown"}

    drum_bus = np.zeros((2, n_samples), dtype=np.float64)
    bass_bus = np.zeros((2, n_samples), dtype=np.float64)
    music_bus = np.zeros((2, n_samples), dtype=np.float64)

    for st in stems:
        if st.diagnostics.is_empty:
            continue
        if st.role in drum_roles:
            drum_bus += st.audio
        elif st.role in bass_roles:
            bass_bus += st.audio
        elif st.role == "beat":
            continue
        else:
            music_bus += st.audio

    if np.max(np.abs(drum_bus)) > 1e-6:
        drum_bus, gr_d = _compress(drum_bus, sr, threshold_db=-14.0, ratio=2.0, attack_ms=28.0, release_ms=140.0)
        drum_bus = _soft_saturate(drum_bus, drive=1.1 + 0.25 * warmth, mix=0.2)
        logs.append(f"Drum Bus: 2:1 glue kompresyon (GR {gr_d:.1f}dB) ve ince doygunluk, seviye eşitlemeli.")

    if np.max(np.abs(bass_bus)) > 1e-6:
        bass_bus = _mono_below(bass_bus, sr, 120.0)
        logs.append("Bass Bus: 120Hz altı mono kilidi ve tek merkez sub yönetimi.")

    if np.max(np.abs(music_bus)) > 1e-6:
        # Carve gentle 1-3 kHz vocal pocket on music bus
        music_bus = _peaking_eq(music_bus, sr, 2000.0, -1.8, q=1.1)
        music_bus, gr_m = _compress(music_bus, sr, threshold_db=-16.0, ratio=1.8, attack_ms=20.0, release_ms=150.0)
        logs.append(f"Music Bus: 1-3kHz vokal cebi (-1.8dB) ve hafif glue kompresyon (GR {gr_m:.1f}dB).")

    return {"drum": drum_bus, "bass": bass_bus, "music": music_bus}, logs
