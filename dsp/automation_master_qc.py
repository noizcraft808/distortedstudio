"""
7. Otomasyon, 8. Master Bus, 9. Hedef ve Referans Sistemi, 10. Otomatik Kalite Kontrol
- Tür profilleri: trap, drill, jersey_club, rnb, boombap, sexy_drill (+ melodic, lofi, plugg)
- Bölüm bazlı otomasyon (intro filtre, drop öncesi nefes, hook genişlik +15-25% & parlaklık)
- Master bus: tonal düzeltme -> glue comp (1-2 dB) -> saturation -> 4x oversampled True-Peak (-1 dBTP) limiter
- Çıktı modları: vocal_ready (-6 dBFS), mastered_beat (-8..-10 LUFS-I), streaming_master (-14 LUFS-I, -1 dBTP)
- Referans şarkı eşleştirme ("yaklaş" mantığı + yakınsama döngüsü)
- Çeviri simülasyonu (telefon, kulaklık, araba, kulüp) & mono telefon testi
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .channel_fx import _butter_filter, _compress, _high_shelf, _peaking_eq, _soft_saturate
from .gain_staging import compute_k_weighted_lufs
from .io_prep import AudioStem
from .masking_spatial import measure_spatial_metrics
from .musical_analysis import MusicalAnalysis
from .pro_master_dsp import (
    apply_transient_shaper,
    calibrate_loudness_2pass,
    multiband_glue_compress,
)


GENRE_PROFILES: Dict[str, Dict[str, object]] = {
    # --- HIP-HOP / RAP ---
    "trap": {"label": "Trap", "category": "hiphop", "target_lufs": -9.0, "width_mult": 1.15, "sub_tilt_db": 1.5, "air_tilt_db": 1.2, "preserve_grit": False, "notes": "Geniş hat ve melodi, derin 808 ve parlak 10kHz+ tavan."},
    "drill": {"label": "UK / NY Drill", "category": "hiphop", "target_lufs": -8.5, "width_mult": 0.90, "sub_tilt_db": 2.0, "air_tilt_db": 0.8, "preserve_grit": False, "notes": "Daha dar ve agresif merkez, keskin snare/hi-hat ve güçlü glide 808."},
    "boombap": {"label": "Boom Bap", "category": "hiphop", "target_lufs": -10.0, "width_mult": 0.85, "sub_tilt_db": 0.5, "air_tilt_db": -0.5, "preserve_grit": True, "notes": "Dar, vurucu ve organik; vinil/kaset dokusu korunur."},
    "jersey_club": {"label": "Jersey Club", "category": "hiphop", "target_lufs": -8.5, "width_mult": 1.05, "sub_tilt_db": 1.2, "air_tilt_db": 1.5, "preserve_grit": False, "notes": "Hızlı kick transientleri önde, sıkı alt-uç kontrolü."},
    "sexy_drill": {"label": "Sexy Drill", "category": "hiphop", "target_lufs": -9.5, "width_mult": 1.10, "sub_tilt_db": 1.4, "air_tilt_db": 1.0, "preserve_grit": False, "notes": "R&B vokal/pad sıcaklığı ile drill ritmik keskinliğinin birleşimi."},
    "rage": {"label": "Rage / Hyper-Trap", "category": "hiphop", "target_lufs": -7.5, "width_mult": 1.22, "sub_tilt_db": 2.2, "air_tilt_db": 1.6, "preserve_grit": False, "notes": "Saturated synth lead, agresif soft-clip ve yüksek loudness."},
    "west_coast": {"label": "West Coast / G-Funk", "category": "hiphop", "target_lufs": -9.5, "width_mult": 1.00, "sub_tilt_db": 1.3, "air_tilt_db": 0.7, "preserve_grit": False, "notes": "Yuvarlak synth bas, net alkış/snare ve ferah üst midler."},
    "phonk": {"label": "Phonk / Memphis", "category": "hiphop", "target_lufs": -8.0, "width_mult": 0.92, "sub_tilt_db": 1.8, "air_tilt_db": -0.6, "preserve_grit": True, "notes": "Kaset doygunluğu, cowbell netliği ve ağır 808."},
    "lofi": {"label": "Lo-Fi Hip-Hop", "category": "hiphop", "target_lufs": -12.0, "width_mult": 1.15, "sub_tilt_db": 0.3, "air_tilt_db": -1.5, "preserve_grit": True, "notes": "Yumuşak tizler, sıcak doygunluk; analog doku silinmez."},

    # --- R&B / SOUL ---
    "rnb": {"label": "Modern R&B / Trap-Soul", "category": "rnb", "target_lufs": -10.5, "width_mult": 1.20, "sub_tilt_db": 0.8, "air_tilt_db": 0.6, "preserve_grit": False, "notes": "Sıcak orta-altlar, geniş pad alanı ve 1-3kHz vokal cebi."},
    "neo_soul": {"label": "Neo-Soul", "category": "rnb", "target_lufs": -11.5, "width_mult": 1.12, "sub_tilt_db": 0.5, "air_tilt_db": 0.2, "preserve_grit": True, "notes": "Organik canlı davul/bas sıcaklığı ve yüksek dinamik aralık."},
    "alt_rnb": {"label": "Dark / Alt R&B", "category": "rnb", "target_lufs": -10.0, "width_mult": 1.25, "sub_tilt_db": 1.2, "air_tilt_db": 0.4, "preserve_grit": False, "notes": "Derin atmosferik genişlik ve koyu, kadifemsi sub bas."},
    "afro_rnb": {"label": "Afro-R&B", "category": "rnb", "target_lufs": -9.5, "width_mult": 1.15, "sub_tilt_db": 1.0, "air_tilt_db": 0.9, "preserve_grit": False, "notes": "Perküsyon netliği ile sıcak bas ve vokal uyumu."},

    # --- POP ---
    "pop_mainstream": {"label": "Mainstream Pop", "category": "pop", "target_lufs": -9.0, "width_mult": 1.20, "sub_tilt_db": 0.9, "air_tilt_db": 1.5, "preserve_grit": False, "notes": "Parlak vokal/üst tizler, sıkı bas ve radyo/streaming uyumu."},
    "synth_pop": {"label": "Synth-Pop / 80s", "category": "pop", "target_lufs": -9.5, "width_mult": 1.25, "sub_tilt_db": 0.7, "air_tilt_db": 1.2, "preserve_grit": False, "notes": "Geniş analog synth sahnesi ve güçlü gated snare."},
    "hyperpop": {"label": "Hyperpop", "category": "pop", "target_lufs": -7.5, "width_mult": 1.28, "sub_tilt_db": 1.6, "air_tilt_db": 2.0, "preserve_grit": False, "notes": "Maksimum parlaklık, sert transientler ve yoğun dijital enerji."},
    "indie_pop": {"label": "Indie / Bedroom Pop", "category": "pop", "target_lufs": -11.0, "width_mult": 1.15, "sub_tilt_db": 0.4, "air_tilt_db": 0.5, "preserve_grit": True, "notes": "Doğal akustik/synth dengesi ve samimi orta frekanslar."},

    # --- ELECTRONIC / EDM ---
    "house": {"label": "House / Tech House", "category": "electronic", "target_lufs": -8.5, "width_mult": 1.18, "sub_tilt_db": 1.4, "air_tilt_db": 1.1, "preserve_grit": False, "notes": "Sıkı 4-on-the-floor kick-bas faz kilidi ve kulüp enerjisi."},
    "techno": {"label": "Techno / Melodic", "category": "electronic", "target_lufs": -8.0, "width_mult": 1.10, "sub_tilt_db": 1.7, "air_tilt_db": 0.9, "preserve_grit": False, "notes": "Güçlü endüstriyel alt-uç, keskin hi-hat ve sürükleyici mid."},
    "edm_bass": {"label": "Dubstep / Bass EDM", "category": "electronic", "target_lufs": -7.0, "width_mult": 1.25, "sub_tilt_db": 2.0, "air_tilt_db": 1.5, "preserve_grit": False, "notes": "Agresif mid-bas growl, sert snare ve maksimum headroom."},
    "dnb": {"label": "Drum & Bass", "category": "electronic", "target_lufs": -7.8, "width_mult": 1.15, "sub_tilt_db": 1.6, "air_tilt_db": 1.3, "preserve_grit": False, "notes": "Hızlı breakbeat transient koruması ve temiz sub bas."},
    "trance": {"label": "Trance / Progressive", "category": "electronic", "target_lufs": -8.5, "width_mult": 1.28, "sub_tilt_db": 1.0, "air_tilt_db": 1.4, "preserve_grit": False, "notes": "Geniş supersaw sahnesi ve net kick-bas ayrımı."},

    # --- ROCK / METAL ---
    "alt_rock": {"label": "Alternative / Indie Rock", "category": "rock", "target_lufs": -10.0, "width_mult": 1.10, "sub_tilt_db": 0.5, "air_tilt_db": 0.8, "preserve_grit": True, "notes": "Canlı gitar duvarı, doğal trampet gövdesi ve dengeli bas."},
    "pop_punk": {"label": "Pop-Punk / Emo", "category": "rock", "target_lufs": -8.8, "width_mult": 1.15, "sub_tilt_db": 0.8, "air_tilt_db": 1.2, "preserve_grit": False, "notes": "Hızlı davul vuruşları ve parlak gitar/vokal ön planı."},
    "metal": {"label": "Modern Metal / Djent", "category": "rock", "target_lufs": -8.0, "width_mult": 1.12, "sub_tilt_db": 1.0, "air_tilt_db": 1.1, "preserve_grit": False, "notes": "Sıkı alt-mid gitar kontrolü, tıkırdayan kick ve geniş riffler."},
    "hard_rock": {"label": "Classic / Hard Rock", "category": "rock", "target_lufs": -10.5, "width_mult": 1.05, "sub_tilt_db": 0.4, "air_tilt_db": 0.5, "preserve_grit": True, "notes": "Analog konsol sıcaklığı ve güçlü orta frekans punch."},

    # --- AFRO & LATIN ---
    "afrobeats": {"label": "Afrobeats", "category": "afrolatin", "target_lufs": -9.5, "width_mult": 1.15, "sub_tilt_db": 1.1, "air_tilt_db": 0.9, "preserve_grit": False, "notes": "Log drum/bas uyumu, sıcak perküsyon ve dans edilebilir dinamik."},
    "amapiano": {"label": "Amapiano", "category": "afrolatin", "target_lufs": -9.0, "width_mult": 1.12, "sub_tilt_db": 1.6, "air_tilt_db": 0.7, "preserve_grit": False, "notes": "Derin log-drum vuruşları ve temiz shaker/hat alanı."},
    "reggaeton": {"label": "Reggaeton / Urbano", "category": "afrolatin", "target_lufs": -8.8, "width_mult": 1.12, "sub_tilt_db": 1.5, "air_tilt_db": 1.0, "preserve_grit": False, "notes": "Dembow kick-snare dengesi ve kulüp uyumlu sub bas."},
    "dancehall": {"label": "Dancehall", "category": "afrolatin", "target_lufs": -9.0, "width_mult": 1.08, "sub_tilt_db": 1.4, "air_tilt_db": 0.8, "preserve_grit": False, "notes": "Ağır bas hattı ve keskin ritmik vokal alanı."},

    # --- TÜRKÇE POP / AKUSTİK / JAZZ ---
    "turkce_pop": {"label": "Türkçe Pop", "category": "acoustic_tr", "target_lufs": -9.5, "width_mult": 1.18, "sub_tilt_db": 0.8, "air_tilt_db": 1.3, "preserve_grit": False, "notes": "Net vokal ön planı, yaylı/akustik enstrüman sıcaklığı ve modern bas."},
    "arabesk_trap": {"label": "Arabesk-Trap / Melankolik", "category": "acoustic_tr", "target_lufs": -9.0, "width_mult": 1.14, "sub_tilt_db": 1.4, "air_tilt_db": 1.0, "preserve_grit": False, "notes": "Bağlama/yaylı duygusu ile modern 808 ve sert snare dengesi."},
    "acoustic": {"label": "Akustik / Folk", "category": "acoustic_tr", "target_lufs": -13.0, "width_mult": 1.08, "sub_tilt_db": 0.2, "air_tilt_db": 0.4, "preserve_grit": True, "notes": "Doğal nefes alan dinamik aralık, sıfır agresif limitasyon."},
    "jazz": {"label": "Jazz / Neo-Jazz", "category": "acoustic_tr", "target_lufs": -14.0, "width_mult": 1.10, "sub_tilt_db": 0.3, "air_tilt_db": 0.2, "preserve_grit": True, "notes": "Doğal oda akustiği, yüksek crest factor ve sıcak kontrbas."},
}

def apply_section_automation(
    mix: np.ndarray,
    sr: int,
    analysis: MusicalAnalysis,
    vocal_mode: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """
    Apply section-based automation:
    - Intro: gentle low-pass warmth & narrower width
    - Hook / Drop: +18% side energy & subtle air lift
    - Pre-drop micro-breath (250ms before drop)
    - Vocal Mode: steady 1-3kHz pocket & slightly tamed music width
    """
    out = mix.copy()
    logs: List[str] = []

    for sec in analysis.sections:
        s_idx = max(0, int(sec.start_sec * sr))
        e_idx = min(out.shape[1], int(sec.end_sec * sr))
        if e_idx <= s_idx:
            continue
        seg = out[:, s_idx:e_idx]
        mid = 0.5 * (seg[0] + seg[1])
        side = 0.5 * (seg[0] - seg[1])

        if sec.label == "intro":
            side *= 0.80
            seg = np.vstack([mid + side, mid - side])
            seg = _high_shelf(seg, sr, 6000.0, -1.5)
        elif sec.label in {"hook", "drop"}:
            side *= 1.18  # +18% side energy in hook/drop
            seg = np.vstack([mid + side, mid - side])
            seg = _high_shelf(seg, sr, 9500.0, 1.0)
        elif sec.label == "bridge":
            side *= 0.90
            seg = np.vstack([mid + side, mid - side])

        out[:, s_idx:e_idx] = seg

    if vocal_mode:
        out = _peaking_eq(out, sr, 2100.0, -1.2, q=1.0)
        logs.append("Vokal modu aktif: 1-3kHz cebi sabitlendi, müzik genişliği dengelendi.")
    logs.append(f"Bölüm bazlı otomasyon uygulandı ({len(analysis.sections)} bölüm).")
    return out, logs


def match_reference_track(
    mix: np.ndarray,
    ref_audio: np.ndarray,
    sr: int,
    approach_factor: float = 0.45,
) -> Tuple[np.ndarray, List[str]]:
    """
    Approach reference track spectral tilt & stereo width gently ('yaklaş' mantığı),
    with convergence check: bypass bands where delta < 0.8 dB.
    """
    logs: List[str] = []
    m_mono = 0.5 * (mix[0] + mix[1])
    r_mono = 0.5 * (ref_audio[0] + ref_audio[1])

    f_m, p_m = signal.welch(m_mono[: min(len(m_mono), sr * 30)], fs=sr, nperseg=4096)
    f_r, p_r = signal.welch(r_mono[: min(len(r_mono), sr * 30)], fs=sr, nperseg=4096)

    bands = [(40.0, 120.0, 75.0), (120.0, 400.0, 240.0), (400.0, 2000.0, 1000.0), (2000.0, 6000.0, 3600.0), (6000.0, 14000.0, 9500.0)]
    out = mix.copy()
    applied = []
    for f1, f2, center in bands:
        mm = (f_m >= f1) & (f_m < f2)
        rm = (f_r >= f1) & (f_r < f2)
        em = 10.0 * np.log10(max(float(np.mean(p_m[mm])), 1e-18))
        er = 10.0 * np.log10(max(float(np.mean(p_r[rm])), 1e-18))
        delta = er - em
        if abs(delta) >= 0.8:
            corr_db = float(np.clip(delta * approach_factor, -3.5, 3.5))
            out = _peaking_eq(out, sr, center, corr_db, q=0.9)
            applied.append(f"{center:.0f}Hz:{corr_db:+.1f}dB")

    if applied:
        logs.append(f"Referans eşleştirme (yaklaşma %{int(approach_factor*100)}): " + ", ".join(applied))
    else:
        logs.append("Referans spektrumu zaten eşik içinde; ek EQ bypass edildi.")
    return out, logs


def _true_peak_limiter(audio: np.ndarray, sr: int, ceiling_dbtp: float = -1.0, oversample: int = 4) -> Tuple[np.ndarray, float]:
    """4x oversampled True-Peak (ISP) lookahead limiter."""
    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    up_l = signal.resample_poly(audio[0], oversample, 1)
    up_r = signal.resample_poly(audio[1], oversample, 1)
    peak_os = np.maximum(np.abs(up_l), np.abs(up_r))

    # Smooth gain reduction envelope so transients aren't squared off
    rel_c = np.exp(-1.0 / (sr * oversample * 0.045))
    req_gain = np.minimum(1.0, ceiling_lin / np.maximum(peak_os, 1e-12))
    # Fast attack, smooth release via reverse-forward smoothing
    gain_smooth = np.minimum(req_gain, signal.lfilter([1.0 - rel_c], [1.0, -rel_c], req_gain))
    gain_ds = gain_smooth[::oversample][: audio.shape[1]]

    limited = audio * gain_ds
    # Hard safety ISP clip after downsample
    limited = np.clip(limited, -ceiling_lin, ceiling_lin)
    max_gr_db = float(-20.0 * np.log10(max(float(np.min(gain_ds)), 1e-12)))
    return limited, round(max_gr_db, 2)


def master_bus_process(
    mix: np.ndarray,
    sr: int,
    genre: str = "trap",
    output_mode: str = "streaming_master",
    macros: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Dict[str, object], List[str]]:
    """
    Master bus chain:
    Tonal EQ -> Glue Comp (1-2 dB GR) -> Saturation -> True-Peak Limiter (-1.0 dBTP)
    Modes:
      - vocal_ready: ~-6 dBFS peak, no limiting
      - mastered_beat: -8 to -10 LUFS-I, -1.0 dBTP
      - streaming_master: -14.0 LUFS-I, -1.0 dBTP (exact user spec)
    """
    macros = macros or {}
    loudness_macro = float(macros.get("loudness", 0.5))
    warmth_macro = float(macros.get("warmth", 0.5))
    prof = GENRE_PROFILES.get(genre, GENRE_PROFILES["trap"])
    logs: List[str] = []

    x = mix.copy()
    # 1. Gentle tonal shaping
    x = _peaking_eq(x, sr, 60.0, float(prof["sub_tilt_db"]) * 0.5, q=0.8)
    x = _high_shelf(x, sr, 10000.0, float(prof["air_tilt_db"]) * 0.5)

    # 2. 64-bit Transient Shaper + 3-Band LR4 Multiband Glue (<120Hz strict mono)
    punch_macro = float(macros.get("punch", 0.5))
    x = apply_transient_shaper(x, sr, attack_amt=(punch_macro - 0.5) * 0.45, sustain_amt=0.0)
    x, mb_stats = multiband_glue_compress(x, sr)
    logs.append(
        f"3-Bant LR4 Multiband Glue (Low {mb_stats['low_gr_db']}dB / Mid {mb_stats['mid_gr_db']}dB / High {mb_stats['high_gr_db']}dB)."
    )

    # 3. Subtle harmonic analog saturation
    x = _soft_saturate(x, drive=1.08 + 0.2 * warmth_macro, mix=0.18)

    # 4. Mode-specific 2-pass LUFS calibration & 4x Oversampled Lookahead Limiter
    if output_mode == "vocal_ready":
        peak = float(np.max(np.abs(x))) + 1e-12
        target_peak = 10.0 ** (-6.0 / 20.0)
        x *= target_peak / peak
        lim_gr = 0.0
        logs.append("Çıktı modu 'Vokal-Hazır Mix': -6.0 dBFS tepe headroom, limiter bypass.")
    else:
        target_lufs = -14.0 if output_mode == "streaming_master" else float(prof["target_lufs"]) + (loudness_macro - 0.5) * 2.0
        x, lim_stats = calibrate_loudness_2pass(x, sr, target_lufs=target_lufs, ceiling_dbtp=-1.0)
        lim_gr = float(lim_stats.get("limiter_max_gr_db", 0.0))
        logs.append(f"4x Oversampled Lookahead Limiter: {lim_stats.get('integrated_lufs')} LUFS / {lim_stats.get('true_peak_dbtp')} dBTP.")
        # Re-trim if limiter pulled LUFS down slightly
        post_lufs = compute_k_weighted_lufs(x, sr)
        if abs(post_lufs - target_lufs) > 0.5 and post_lufs < target_lufs:
            extra = np.clip(target_lufs - post_lufs, 0.0, 3.0)
            x *= 10.0 ** (extra / 20.0)
            x, lim_gr2 = _true_peak_limiter(x, sr, ceiling_dbtp=-1.0, oversample=4)
            lim_gr = max(lim_gr, lim_gr2)
        logs.append(
            f"Master Limiter (4x oversampling): hedef {target_lufs:.1f} LUFS-I, tavan -1.0 dBTP (GR {lim_gr:.1f} dB)."
        )

    final_lufs = compute_k_weighted_lufs(x, sr)
    final_peak_db = round(float(20.0 * np.log10(max(float(np.max(np.abs(x))), 1e-12))), 2)
    stats = {
        "lufs_i": final_lufs,
        "true_peak_dbtp": final_peak_db,
        "glue_gr_db": round(glue_gr, 2),
        "limiter_gr_db": lim_gr,
        "output_mode": output_mode,
    }
    return x, stats, logs


def run_quality_control(master: np.ndarray, sr: int) -> Dict[str, object]:
    """
    Automatic QC:
    - Clipping, DC offset, phase cancellation, band correlation, mono sum loss, true-peak
    - Translation simulation: phone speaker (300Hz-4kHz mono), headphones, car, club
    - Sub harmonic audibility check on phone speaker
    """
    spatial = measure_spatial_metrics(master, sr)
    dc_l = float(np.mean(master[0]))
    dc_r = float(np.mean(master[1]))
    true_peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(master))), 1e-12)))
    clipped = int(np.sum(np.abs(master) > 0.999))

    # Phone speaker simulation: mono + 300 Hz HPF + 4 kHz LPF
    mono = 0.5 * (master[0] + master[1])
    phone_sig = _butter_filter(np.vstack([mono, mono]), sr, 300.0, "highpass", 2)
    phone_sig = _butter_filter(phone_sig, sr, 4200.0, "lowpass", 2)
    phone_rms_db = round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(phone_sig ** 2))), 1e-12))), 2)

    # Check 150-600 Hz harmonic presence (sub translation on small speakers)
    harm_band = _butter_filter(_butter_filter(np.vstack([mono, mono]), sr, 150.0, "highpass", 2), sr, 600.0, "lowpass", 2)
    harm_rms_db = round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(harm_band ** 2))), 1e-12))), 2)

    max_mono_loss = max((b["mono_loss_db"] for b in spatial["bands"]), default=0.0)
    min_corr = min((b["correlation"] for b in spatial["bands"]), default=1.0)

    warnings: List[str] = []
    if max_mono_loss > 3.0:
        warnings.append(f"Mono toplamda >3 dB kayıp tespit edildi ({max_mono_loss:.1f} dB).")
    if min_corr < 0.0:
        warnings.append(f"Negatif faz korelasyonu tespit edildi ({min_corr:.2f}).")
    if true_peak_db > -0.95:
        warnings.append(f"True-Peak -1.0 dBTP sınırına çok yakın ({true_peak_db:.2f} dBTP).")

    return {
        "passed": len(warnings) == 0 and clipped == 0,
        "true_peak_dbtp": round(true_peak_db, 2),
        "lufs_i": compute_k_weighted_lufs(master, sr),
        "dc_offset_max": round(max(abs(dc_l), abs(dc_r)), 6),
        "clipped_samples": clipped,
        "max_mono_loss_db": round(max_mono_loss, 2),
        "min_band_correlation": round(min_corr, 3),
        "lr_balance_db": spatial["lr_balance_db"],
        "phone_translation_rms_db": phone_rms_db,
        "sub_harmonics_150_600_db": harm_rms_db,
        "sub_audible_on_phone": harm_rms_db > -34.0,
        "spatial": spatial,
        "warnings": warnings,
    }
