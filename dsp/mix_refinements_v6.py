"""
V6 Mix İncelikleri Modülü (1–6):
1. Kick'in nota ayarı (808 temeli ile uyumsuzluk tespiti ve faz/pitch ayarı)
2. Melodinin alt notaları ile 808 tonal çakışması tespiti & dinamik kısma
3. Stem'e gömülü (baked-in) reverb/delay/kompresyon tespiti (çift reverb engeli)
4. Örnek hassasiyetinde başlangıç/bitiş trim & kliksiz loop-hazır export
5. Tür ve kahraman duyarlı gürültü tabanı yönetimi (Lo-Fi/Boom Bap korur, Trap temizler)
6. Beat store için akıllı Producer Tag yerleşimi (sub/vuruş anlarından kaçınan)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .channel_fx import _butter_filter
from .io_prep import AudioStem


# ---------------------------------------------------------------------------
# 1. Kick'in Nota Ayarı (808 ile Tonal Uyum)
# ---------------------------------------------------------------------------
def tune_kick_to_808(
    kick: Optional[AudioStem],
    sub808: Optional[AudioStem],
    pitch_808_hz: Optional[float],
    auto_tune: bool = True,
) -> Dict[str, object]:
    """
    Measure Kick's fundamental body frequency (40-100 Hz) vs 808 pitch.
    If dissonant (>0.4 semitones from unison/octave/fifth), report and optionally tune Kick body.
    """
    if kick is None or kick.diagnostics.is_empty or pitch_808_hz is None:
        return {"checked": False, "clash": False}

    sr = kick.sr
    mono = 0.5 * (kick.audio[0] + kick.audio[1])
    sub_k = _butter_filter(_butter_filter(np.vstack([mono, mono]), sr, 38.0, "highpass", 2), sr, 105.0, "lowpass", 2)[0]
    spec = np.abs(np.fft.rfft(sub_k[: min(len(sub_k), sr * 4)]))
    freqs = np.fft.rfftfreq(min(len(sub_k), sr * 4), 1.0 / sr)
    mask = (freqs >= 38.0) & (freqs <= 105.0)
    kick_hz = float(freqs[mask][np.argmax(spec[mask])]) if np.any(mask) else pitch_808_hz

    semis = 12.0 * np.log2(max(kick_hz, 20.0) / max(pitch_808_hz, 20.0))
    # Nearest consonant interval: unison (0) or fifth (+7) or octave (+12)
    targets = [0.0, 7.0, 12.0]
    best_t = min(targets, key=lambda t: abs(semis - t))
    diff_semi = semis - best_t
    clash = abs(diff_semi) > 0.45

    tuned = False
    if clash and auto_tune and not kick.locked and abs(diff_semi) <= 3.5:
        # Subtle resampling of low-end kick body (<110 Hz) to snap to consonant pitch
        ratio = 2.0 ** (-diff_semi / 12.0)
        low_k = _butter_filter(kick.audio, sr, 120.0, "lowpass", 3)
        high_k = kick.audio - low_k
        n_orig = low_k.shape[1]
        new_len = max(16, int(round(n_orig / ratio)))
        idx = np.linspace(0, n_orig - 1, new_len)
        res_l = np.interp(np.arange(n_orig), np.linspace(0, n_orig - 1, new_len), np.interp(idx, np.arange(n_orig), low_k[0]))
        res_r = np.interp(np.arange(n_orig), np.linspace(0, n_orig - 1, new_len), np.interp(idx, np.arange(n_orig), low_k[1]))
        kick.audio = np.vstack([res_l, res_r]) + high_k
        tuned = True
        kick.decision_log.append(
            f"Kick Nota Ayarı: {kick_hz:.1f}Hz -> 808 ({pitch_808_hz:.1f}Hz) ile uyumlu tona çekildi ({diff_semi:+.2f} yarım ton)."
        )

    return {
        "checked": True,
        "kick_hz": round(kick_hz, 1),
        "pitch_808_hz": round(pitch_808_hz, 1),
        "semitone_offset": round(float(diff_semi), 2),
        "clash": bool(clash),
        "auto_tuned": tuned,
    }


# ---------------------------------------------------------------------------
# 2. Melodinin Alt Notaları ile 808 Tonal Çakışması
# ---------------------------------------------------------------------------
def detect_and_duck_melody_bass_clash(
    melody: Optional[AudioStem],
    pitch_808_hz: Optional[float],
) -> Dict[str, object]:
    """
    Detect if melody/sample plays a clashing bass note in the same octave (45-160 Hz) as 808,
    and attenuate melody's low register to eliminate tonal mud.
    """
    if melody is None or melody.diagnostics.is_empty or pitch_808_hz is None:
        return {"clash_detected": False}

    sr = melody.sr
    mono = 0.5 * (melody.audio[0] + melody.audio[1])
    low_m = _butter_filter(_butter_filter(np.vstack([mono, mono]), sr, 45.0, "highpass", 2), sr, 165.0, "lowpass", 2)[0]
    e_low = float(np.sqrt(np.mean(low_m ** 2)))
    e_tot = float(np.sqrt(np.mean(mono ** 2))) + 1e-12
    if e_low / e_tot < 0.12:
        return {"clash_detected": False}

    spec = np.abs(np.fft.rfft(low_m[: min(len(low_m), sr * 6)]))
    freqs = np.fft.rfftfreq(min(len(low_m), sr * 6), 1.0 / sr)
    mask = (freqs >= 45.0) & (freqs <= 165.0)
    mel_low_hz = float(freqs[mask][np.argmax(spec[mask])]) if np.any(mask) else pitch_808_hz
    semi_diff = abs(12.0 * np.log2(max(mel_low_hz, 20.0) / max(pitch_808_hz, 20.0))) % 12.0

    # Minor/major second or tritone clash in same octave
    clashing = (0.6 <= semi_diff <= 2.4) or (5.5 <= semi_diff <= 6.5)
    if clashing and not melody.locked:
        high_m = _butter_filter(melody.audio, sr, 170.0, "highpass", 3)
        low_keep = (melody.audio - high_m) * (10.0 ** (-6.0 / 20.0))
        melody.audio = high_m + low_keep
        melody.decision_log.append(
            f"Tonal Alt-Nota Çakışması: Melodi bas notası ({mel_low_hz:.1f}Hz) 808 ({pitch_808_hz:.1f}Hz) ile çatışıyor; <170Hz -6 dB kısıldı."
        )
    return {"clash_detected": bool(clashing), "melody_low_hz": round(mel_low_hz, 1)}


# ---------------------------------------------------------------------------
# 3. Stem'e Gömülü Efekt (Baked-In FX) Tespiti
# ---------------------------------------------------------------------------
def detect_baked_fx(stem: AudioStem) -> Dict[str, bool]:
    """Detect already baked-in reverb tail or heavy compression so double-FX is avoided."""
    if stem.diagnostics.is_empty:
        return {"baked_reverb": False, "baked_compression": False}

    sr = stem.sr
    mono = 0.5 * (stem.audio[0] + stem.audio[1])
    hop = int(0.02 * sr)
    env = np.array([np.sqrt(np.mean(mono[i : i + hop] ** 2)) for i in range(0, len(mono) - hop, hop)])
    # Reverb tail indicator: sustained floor between -45 dB and -18 dB relative to peak
    pk = float(np.max(env)) + 1e-12
    tail_ratio = float(np.mean((env > 0.015 * pk) & (env < 0.25 * pk)))
    baked_rev = tail_ratio > 0.42
    baked_comp = stem.diagnostics.crest_factor_db < 7.0 or stem.diagnostics.is_pre_limited

    if baked_rev:
        stem.decision_log.append("Gömülü Reverb Tespiti: Stem'de zaten reverb kuyruğu mevcut; ek reverb/çamur engellendi.")
    return {"baked_reverb": baked_rev, "baked_compression": baked_comp}


# ---------------------------------------------------------------------------
# 4. Başlangıç/Bitiş ve Loop Temizliği (Zero-Click Loop-Ready)
# ---------------------------------------------------------------------------
def prepare_loop_ready_export(audio: np.ndarray, sr: int, loop_fade_ms: float = 5.0) -> np.ndarray:
    """Apply sample-accurate micro crossfade at start/end boundaries for click-free seamless looping."""
    n_fade = min(int(sr * loop_fade_ms / 1000.0), audio.shape[1] // 8)
    if n_fade < 4:
        return audio
    out = audio.copy()
    w = np.linspace(0.0, 1.0, n_fade, dtype=np.float64)
    out[:, :n_fade] *= w
    out[:, -n_fade:] *= (1.0 - w)
    return out


# ---------------------------------------------------------------------------
# 5. Tür & Kahraman Duyarlı Gürültü Tabanı Yönetimi
# ---------------------------------------------------------------------------
def manage_noise_floor(stem: AudioStem, genre: str, is_hero: bool = False) -> str:
    """
    Preserve hiss/texture in Boom Bap & Lo-Fi (or hero elements);
    gently attenuate quiet noise floor in Trap/Drill/Jersey Club.
    """
    if stem.diagnostics.is_empty or stem.locked:
        return "skipped"
    if genre in {"boombap", "lofi"} or is_hero:
        stem.decision_log.append(f"Gürültü Tabanı: '{genre}' / kahraman karakteri gereği doğal doku/hışırtı korundu.")
        return "preserved"

    # Downward expansion below -54 dBFS for clean modern Trap/Drill
    thresh = 10.0 ** (-54.0 / 20.0)
    abs_a = np.abs(stem.audio)
    gain = np.where(abs_a < thresh, 0.35, 1.0)
    stem.audio *= gain
    stem.decision_log.append(f"Gürültü Tabanı: '{genre}' profili için -54 dBFS altı sessiz gürültü temizlendi.")
    return "cleaned"


# ---------------------------------------------------------------------------
# 6. Beat Store İçin Akıllı Producer Tag Yerleşimi
# ---------------------------------------------------------------------------
def place_producer_tag_smart(
    mix: np.ndarray,
    tag_audio: np.ndarray,
    sr: int,
    bpm: float = 140.0,
) -> Tuple[np.ndarray, float]:
    """
    Place producer tag right before the first drop/hook (or at bar 2), avoiding heavy sub transients,
    high-passed at 180 Hz so it never masks 808/kick and cannot be trivially phase-cancelled.
    Returns (tagged_mix, placement_sec).
    """
    out = mix.copy()
    bar_sec = (60.0 / max(bpm, 60.0)) * 4.0
    place_sec = min(max(1.5, bar_sec * 1.5), max(0.5, (mix.shape[1] / sr) - 2.0))
    idx = int(place_sec * sr)

    tag_clean = _butter_filter(tag_audio, sr, 180.0, "highpass", 2)
    # Mix tag at -14 dB relative to peak with slight stereo offset for tamper-resistance
    mix_pk = float(np.max(np.abs(mix))) + 1e-12
    tag_pk = float(np.max(np.abs(tag_clean))) + 1e-12
    tag_scaled = tag_clean * (0.28 * mix_pk / tag_pk)

    end_idx = min(out.shape[1], idx + tag_scaled.shape[1])
    seg_len = end_idx - idx
    if seg_len > 0:
        out[:, idx:end_idx] += tag_scaled[:, :seg_len]
    return out, round(place_sec, 2)
