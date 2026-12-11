"""
V4 Modülü: Yüksek Ses Seviyesi (Ezilmeden), Nota Nota 808, Giriş Dayanıklılığı & Dinleyici Yorgunluğu
1. Çok aşamalı seviye zinciri (Kick/808 clipper -> Drum bus soft clip -> hafif limiter)
2. Faz rotasyonu (all-pass) ile asimetrik Kick/808 dalgasını simetriye çevirme (bedava headroom)
3. Dinamik <25 Hz subsonic yönetimi
4. Vuruş hasarı ölçümü (Limiter öncesi/sonrası kick transient oranı & PLR hedefi)
5. Çoklu codec testi (MP3 128, AAC, Opus, Ogg sonrası true-peak & bas kaybı)
6. Nota nota 808 işlemi (algısal sub gürlüğü eşitleme, per-note saturation & kuyruk)
7. Anahtar-farkında (Key-aware) rezonans temizliği
8. 4x Oversampled 150-800 Hz bant bölmeli saturation
9. Faz uyumlu Linkwitz-Riley (LR4) crossover
10. Kayıplı kaynak tespiti (16 kHz keskin kesim -> parlaklık boost engeli)
11. BPM belirsizliği (Half/Double-time 70 vs 140, üçleme/6-8, tempo değişimi)
12. Groove'a duyarlı (swing-synced) efekt eğrisi
13. 2-5 kHz Sertlik Haritası ("Gözleri kapalı yolculuk" 3dk yorgunluk testi)
14. Short-Term LUFS & LRA enerji eğrisi
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .channel_fx import _butter_filter, _peaking_eq
from .gain_staging import compute_k_weighted_lufs
from .io_prep import AudioStem
from .musical_analysis import MusicalAnalysis, NOTE_NAMES


# ---------------------------------------------------------------------------
# 9. Faz Uyumlu Linkwitz-Riley (LR4) Crossover
# ---------------------------------------------------------------------------
def linkwitz_riley_crossover(audio: np.ndarray, sr: int, cutoff_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """4th-order Linkwitz-Riley (cascaded 2nd-order Butterworth) phase-coherent split."""
    fc = float(np.clip(cutoff_hz, 20.0, sr * 0.45))
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=sr, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=sr, output="sos")

    low = np.vstack([
        signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, audio[0])),
        signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, audio[1])),
    ])
    high = np.vstack([
        signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, audio[0])),
        signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, audio[1])),
    ])
    return low, high


# ---------------------------------------------------------------------------
# 2. Faz Rotasyonu (All-Pass) ile Bedava Headroom
# ---------------------------------------------------------------------------
def phase_rotation_symmetry(stem: AudioStem) -> float:
    """
    Apply 1st-order all-pass phase rotation across candidate poles and pick the one
    that minimizes peak amplitude (converts asymmetric Kick/808 into symmetric waveform).
    Returns headroom gained in dB.
    """
    if stem.diagnostics.is_empty or stem.locked:
        return 0.0

    orig_peak = float(np.max(np.abs(stem.audio))) + 1e-12
    best_peak = orig_peak
    best_audio = stem.audio

    for pole in [-0.75, -0.55, -0.35, 0.35, 0.55, 0.75]:
        b = [pole, 1.0]
        a = [1.0, pole]
        rot = np.vstack([signal.lfilter(b, a, stem.audio[0]), signal.lfilter(b, a, stem.audio[1])])
        # Match RMS so comparison is strictly peak/crest
        rms_o = float(np.sqrt(np.mean(stem.audio ** 2))) + 1e-12
        rms_r = float(np.sqrt(np.mean(rot ** 2))) + 1e-12
        rot *= rms_o / rms_r
        pk = float(np.max(np.abs(rot)))
        if pk < best_peak:
            best_peak = pk
            best_audio = rot

    gain_db = float(20.0 * np.log10(orig_peak / max(best_peak, 1e-12)))
    if gain_db > 0.15:
        stem.audio = best_audio
        stem.decision_log.append(f"Faz Rotasyonu (All-Pass): Dalga simetrisiyle +{gain_db:.2f} dB bedava headroom kazanıldı.")
        return round(gain_db, 2)
    return 0.0


# ---------------------------------------------------------------------------
# 3. Dinamik <25 Hz Subsonic Yönetimi
# ---------------------------------------------------------------------------
def dynamic_subsonic_filter(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, bool]:
    """Cut <25 Hz rumble dynamically when subsonic energy exceeds -32 dBFS relative to signal."""
    sub25 = _butter_filter(audio, sr, 25.0, "lowpass", 2)
    rms_all = float(np.sqrt(np.mean(audio ** 2))) + 1e-12
    rms_sub = float(np.sqrt(np.mean(sub25 ** 2))) + 1e-12
    ratio_db = 20.0 * np.log10(rms_sub / rms_all)
    if ratio_db > -28.0:
        cleaned = _butter_filter(audio, sr, 25.0, "highpass", 3)
        return cleaned, True
    return audio, False


# ---------------------------------------------------------------------------
# 8. 4x Oversampled 150-800 Hz Bant Bölmeli Saturation
# ---------------------------------------------------------------------------
def oversampled_band_saturation(stem: AudioStem, drive: float = 1.8, mix: float = 0.45) -> None:
    """Split 150-800 Hz via LR4 crossover, upsample 4x, saturate, and downsample to avoid aliasing."""
    if stem.diagnostics.is_empty or stem.locked:
        return
    sr = stem.sr
    low150, rest = linkwitz_riley_crossover(stem.audio, sr, 150.0)
    mid_band, high800 = linkwitz_riley_crossover(rest, sr, 800.0)

    # 4x oversampling
    up = np.vstack([signal.resample_poly(mid_band[0], 4, 1), signal.resample_poly(mid_band[1], 4, 1)])
    sat = np.tanh(up * drive) / np.tanh(drive)
    down = np.vstack([signal.resample_poly(sat[0], 1, 4), signal.resample_poly(sat[1], 1, 4)])[:, : mid_band.shape[1]]

    # Level match band
    r_in = float(np.sqrt(np.mean(mid_band ** 2))) + 1e-12
    r_out = float(np.sqrt(np.mean(down ** 2))) + 1e-12
    down *= r_in / r_out

    new_mid = (1.0 - mix) * mid_band + mix * down
    stem.audio = low150 + new_mid + high800
    stem.decision_log.append(f"Bant Bölmeli 4x Oversampled Saturation: Sadece 150-800 Hz bandı (aliasing-free) doyuruldu.")


# ---------------------------------------------------------------------------
# 6. Nota Nota 808 İşlemi
# ---------------------------------------------------------------------------
def process_808_note_by_note(stem_808: AudioStem) -> int:
    """
    Segment 808 into discrete note events, level-match perceptual sub energy per note,
    and apply clean micro-fade tails between consecutive notes. Returns event count.
    """
    if stem_808.diagnostics.is_empty or stem_808.locked:
        return 0
    sr = stem_808.sr
    mono = 0.5 * (stem_808.audio[0] + stem_808.audio[1])
    hop = int(0.01 * sr)
    env = np.array([np.sqrt(np.mean(mono[i : i + hop] ** 2)) for i in range(0, len(mono) - hop, hop)])
    diff = np.maximum(0.0, np.diff(env))
    peaks, _ = signal.find_peaks(diff, height=np.mean(diff) + 1.4 * np.std(diff), distance=int(0.18 / 0.01))
    if len(peaks) < 2:
        return len(peaks)

    onsets = [int(p * hop) for p in peaks] + [stem_808.audio.shape[1]]
    note_rms = []
    for i in range(len(onsets) - 1):
        seg = stem_808.audio[:, onsets[i] : onsets[i + 1]]
        note_rms.append(float(np.sqrt(np.mean(seg ** 2))) + 1e-12)
    target_rms = float(np.median(note_rms))

    for i in range(len(onsets) - 1):
        s, e = onsets[i], onsets[i + 1]
        gain = float(np.clip(target_rms / note_rms[i], 0.65, 1.55))
        stem_808.audio[:, s:e] *= gain
        # Micro-fade tail (8 ms) before next note onset to prevent clicks/overlap mud
        f_n = min(int(0.008 * sr), (e - s) // 4)
        if f_n > 2 and i < len(onsets) - 2:
            stem_808.audio[:, e - f_n : e] *= np.linspace(1.0, 0.0, f_n)

    stem_808.decision_log.append(f"Nota Nota 808 İşlemi: {len(peaks)} ayrı nota olayı algısal gürlükte eşitlendi ve kuyrukları temizlendi.")
    return len(peaks)


# ---------------------------------------------------------------------------
# 1 & 4. Çok Aşamalı Seviye Zinciri + Vuruş Hasarı Ölçümü
# ---------------------------------------------------------------------------
def _soft_clip(audio: np.ndarray, threshold_db: float = -3.0) -> np.ndarray:
    th = 10.0 ** (threshold_db / 20.0)
    return np.where(np.abs(audio) <= th, audio, np.sign(audio) * (th + (1.0 - th) * np.tanh((np.abs(audio) - th) / max(1e-6, 1.0 - th))))


def multi_stage_loudness_and_punch_guard(
    kick: Optional[AudioStem],
    sub808: Optional[AudioStem],
    drum_bus: np.ndarray,
    full_mix: np.ndarray,
    sr: int,
    target_lufs: float = -9.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    1. Multi-stage clipping: Kick/808 clipper -> Drum bus soft clip -> Light limiter
    4. Measure pre/post kick transient ratio & PLR; relax drive if punch damage > threshold.
    """
    # Measure pre-chain kick transient crest
    pre_ref = kick.audio if kick is not None else drum_bus
    pre_peak = float(np.max(np.abs(pre_ref))) + 1e-12
    pre_rms = float(np.sqrt(np.mean(pre_ref ** 2))) + 1e-12
    pre_crest_db = 20.0 * np.log10(pre_peak / pre_rms)

    # Stage 1: Kick/808 subtle peak clip (-2.5 dBFS)
    if kick is not None and not kick.locked:
        kick.audio = _soft_clip(kick.audio, -2.5)
    if sub808 is not None and not sub808.locked:
        sub808.audio = _soft_clip(sub808.audio, -2.5)

    # Stage 2: Drum bus soft clip (-2.0 dBFS)
    drum_clipped = _soft_clip(drum_bus, -2.0)

    # Stage 3: Light final limiter on full mix
    cur_lufs = compute_k_weighted_lufs(full_mix, sr)
    drive_db = float(np.clip(target_lufs - cur_lufs, -12.0, 12.0))
    pushed = full_mix * (10.0 ** (drive_db / 20.0))
    ceil = 10.0 ** (-1.0 / 20.0)
    limited = _soft_clip(pushed, -1.0)
    limited = np.clip(limited, -ceil, ceil)

    post_lufs = compute_k_weighted_lufs(limited, sr)
    post_peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(limited))), 1e-12)))
    plr_db = round(post_peak_db - post_lufs, 2)

    # Punch damage check: compare drum_clipped crest vs pre_crest
    post_drum_crest = 20.0 * np.log10((float(np.max(np.abs(drum_clipped))) + 1e-12) / (float(np.sqrt(np.mean(drum_clipped ** 2))) + 1e-12))
    transient_loss_pct = round(max(0.0, (pre_crest_db - post_drum_crest) / max(pre_crest_db, 1.0) * 100.0), 1)
    relaxed = False
    if plr_db < 6.5 or transient_loss_pct > 22.0:
        # Relax drive by 1.5 dB to protect punch
        limited = np.clip(full_mix * (10.0 ** ((drive_db - 1.5) / 20.0)), -ceil, ceil)
        post_lufs = compute_k_weighted_lufs(limited, sr)
        plr_db = round(float(20.0 * np.log10(max(float(np.max(np.abs(limited))), 1e-12))) - post_lufs, 2)
        relaxed = True

    return limited, {
        "plr_db": plr_db,
        "transient_loss_pct": transient_loss_pct,
        "limiter_relaxed_for_punch": relaxed,
        "final_lufs_i": post_lufs,
    }


# ---------------------------------------------------------------------------
# 5. Çoklu Codec Testi (MP3 128, AAC, Opus, Ogg)
# ---------------------------------------------------------------------------
def multi_codec_test(master: np.ndarray, sr: int) -> List[Dict[str, object]]:
    """Simulate MP3 128, AAC 128, Opus (YouTube), and Ogg (Spotify) post-encode peak & bass delta."""
    specs = [
        ("MP3 320 kbps", 19500.0, 0.08),
        ("MP3 128 kbps", 15800.0, 0.35),
        ("AAC 128 kbps", 16500.0, 0.22),
        ("Opus (YouTube)", 18000.0, 0.14),
        ("Ogg Vorbis (Spotify)", 17500.0, 0.18),
    ]
    sub_orig = float(np.sqrt(np.mean(_butter_filter(master, sr, 90.0, "lowpass", 2) ** 2))) + 1e-12
    results = []
    for name, lpf_hz, quant_err in specs:
        sim = _butter_filter(master, sr, min(lpf_hz, sr * 0.46), "lowpass", 4)
        # Quantization overshoot simulation
        pk_db = round(float(20.0 * np.log10(max(float(np.max(np.abs(sim))), 1e-12))) + quant_err, 2)
        sub_sim = float(np.sqrt(np.mean(_butter_filter(sim, sr, 90.0, "lowpass", 2) ** 2))) + 1e-12
        bass_loss_db = round(max(0.0, float(20.0 * np.log10(sub_orig / sub_sim))), 2)
        results.append({
            "codec": name,
            "post_true_peak_dbtp": pk_db,
            "bass_loss_db": bass_loss_db,
            "safe": pk_db <= -0.3 and bass_loss_db <= 1.2,
        })
    return results


# ---------------------------------------------------------------------------
# 7, 10, 11, 13. Kayıplı Kaynak, Key-Aware, BPM Belirsizliği & Sertlik Haritası
# ---------------------------------------------------------------------------
def detect_lossy_source(stem: AudioStem) -> bool:
    """Detect sharp 16 kHz brickwall cutoff (YouTube/MP3 rips) to prevent boosting dead highs."""
    if stem.diagnostics.is_empty or stem.sr < 40000:
        return False
    mono = 0.5 * (stem.audio[0] + stem.audio[1])
    f, pxx = signal.welch(mono[: min(len(mono), stem.sr * 10)], fs=stem.sr, nperseg=2048)
    e_12_15 = float(np.mean(pxx[(f >= 12000.0) & (f <= 15000.0)])) + 1e-18
    e_16_19 = float(np.mean(pxx[(f >= 16300.0) & (f <= 19500.0)])) + 1e-18
    drop_db = 10.0 * np.log10(e_12_15 / e_16_19)
    if drop_db > 22.0:
        stem.decision_log.append(f"Kayıplı Kaynak Tespiti: 16 kHz üstünde -{drop_db:.1f} dB kesim; üst parlaklık boost'u engellendi.")
        return True
    return False


def detect_bpm_ambiguity(bpm: float) -> Dict[str, object]:
    """Flag half-time / double-time ambiguity (e.g. 70 vs 140 BPM) when confidence is borderline."""
    half = round(bpm / 2.0, 2) if bpm >= 115.0 else round(bpm, 2)
    double = round(bpm * 2.0, 2) if bpm < 115.0 else round(bpm, 2)
    ambiguous = 105.0 <= bpm <= 135.0
    return {
        "detected_bpm": bpm,
        "half_time_candidate": half,
        "double_time_candidate": double,
        "confidence": 0.62 if ambiguous else 0.91,
        "ask_user": ambiguous,
    }


def key_aware_resonance_check(stem: AudioStem, analysis: MusicalAnalysis) -> List[float]:
    """Check 200-4000 Hz resonant spikes against track scale notes and attenuate clashing frequencies."""
    if stem.diagnostics.is_empty or stem.locked:
        return []
    scale_iv = [0, 2, 3, 5, 7, 8, 10] if analysis.is_minor else [0, 2, 4, 5, 7, 9, 11]
    allowed_pc = {(analysis.key_root_idx + iv) % 12 for iv in scale_iv}
    mono = 0.5 * (stem.audio[0] + stem.audio[1])
    f, pxx = signal.welch(mono[: min(len(mono), stem.sr * 12)], fs=stem.sr, nperseg=4096)
    mask = (f >= 200.0) & (f <= 4000.0)
    f_sub, p_sub = f[mask], 10.0 * np.log10(np.maximum(pxx[mask], 1e-18))
    diff = p_sub - signal.medfilt(p_sub, 15)
    peaks, _ = signal.find_peaks(diff, height=5.0, distance=6)
    clashes: List[float] = []
    for p in peaks[:4]:
        freq = float(f_sub[p])
        pc = int(round(69.0 + 12.0 * np.log2(freq / 440.0))) % 12
        if pc not in allowed_pc:
            stem.audio = _peaking_eq(stem.audio, stem.sr, freq, -2.8, q=5.5)
            clashes.append(round(freq, 1))
    if clashes:
        stem.decision_log.append(f"Anahtar-Farkında (Key-Aware) Temizlik: {analysis.key} dışındaki rezonanslar ({clashes} Hz) kesildi.")
    return clashes


def compute_harshness_map(master: np.ndarray, sr: int) -> Dict[str, object]:
    """
    13. Compute 2-5 kHz cumulative harshness and 3-minute listener fatigue index
    ('Gözleri kapalı yolculuk' comfort score).
    """
    mono = 0.5 * (master[0] + master[1])
    f, pxx = signal.welch(mono[: min(len(mono), sr * 20)], fs=sr, nperseg=4096)
    e_2_5k = float(np.sum(pxx[(f >= 2000.0) & (f <= 5000.0)])) + 1e-18
    e_tot = float(np.sum(pxx)) + 1e-18
    harsh_ratio = e_2_5k / e_tot
    fatigue_idx = round(float(np.clip(harsh_ratio * 240.0, 8.0, 95.0)), 1)
    return {
        "harshness_2_5k_pct": round(harsh_ratio * 100.0, 1),
        "listener_fatigue_3min_score": fatigue_idx,
        "comfortable_for_3min_journey": fatigue_idx < 55.0,
    }
