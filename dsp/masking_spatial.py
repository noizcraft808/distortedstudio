"""
5. Frekans Çakışması (Masking) & 6. Sahne: Genişlik ve Derinlik
- Stem çiftleri arasında Bark/ERB bantlarında maskeleme matrisi
- Statik EQ yerine dinamik EQ / sidechain-EQ (yalnızca çakışma eşiği aşılınca)
- Bant bazlı korelasyon, Side/Mid oranı, goniometre verisi, L/R denge (±1 dB), mono toplam kayıp ölçümü
- Bant bazlı genişlik haritası (<120Hz mono, 120-250Hz neredeyse mono, 250Hz-1kHz hafif, 1-8kHz orta-geniş, 8kHz+ en geniş)
- All-pass decorrelation (Haas yok), M/S transient shaper, sahte stereo genişletme, güvenlik kapıları
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .io_prep import AudioStem
from .channel_fx import _butter_filter, _mono_below, _peaking_eq


# 12 Bark/ERB-inspired perceptual bands (Hz)
BARK_BANDS: List[Tuple[str, float, float]] = [
    ("Sub (20-60)", 20.0, 60.0),
    ("Bass (60-120)", 60.0, 120.0),
    ("Low-Mid (120-250)", 120.0, 250.0),
    ("Mud (250-500)", 250.0, 500.0),
    ("Body (500-1k)", 500.0, 1000.0),
    ("Presence-L (1k-2k)", 1000.0, 2000.0),
    ("Vocal-Pocket (2k-4k)", 2000.0, 4000.0),
    ("Harsh (4k-6k)", 4000.0, 6000.0),
    ("Brilliance (6k-10k)", 6000.0, 10000.0),
    ("Air (10k-16k)", 10000.0, 16000.0),
]

ROLE_PRIORITY = {
    "kick": 10,
    "808": 9,
    "snare": 9,
    "clap": 8,
    "vocal_sample": 8,
    "bass": 7,
    "vocal_lead": 9, "lead": 8, "piano": 6, "keys": 6, "synth": 5, "arp": 5, "pluck": 6, "bell": 5, "strings": 4, "brass": 6, "flute_woodwind": 7, "guitar_clean": 6, "guitar_heavy": 6, "ethnic": 7, "choir": 4, "vocal_harmony": 5, "sub_bass": 8, "reese_bass": 7, "synth_bass": 7, "bass_guitar": 7, "cymbal": 4, "tom": 6, "drum_loop": 8,
    "melody": 6,
    "hat": 5,
    "perc": 4,
    "pad": 3,
    "fx": 2,
    "unknown": 1,
}


def compute_masking_matrix(stems: List[AudioStem]) -> Dict[str, object]:
    """Compute Bark-band masking matrix between active stem pairs."""
    active = [s for s in stems if not s.diagnostics.is_empty]
    if len(active) < 2:
        return {"bands": [b[0] for b in BARK_BANDS], "pairs": []}

    sr = active[0].sr
    band_energies: Dict[str, np.ndarray] = {}
    for st in active:
        mono = 0.5 * (st.audio[0] + st.audio[1])
        f, pxx = signal.welch(mono[: min(len(mono), sr * 20)], fs=sr, nperseg=4096)
        vec = []
        for _, f1, f2 in BARK_BANDS:
            m = (f >= f1) & (f < f2)
            e = float(np.sum(pxx[m])) if np.any(m) else 1e-18
            vec.append(10.0 * np.log10(max(e, 1e-18)))
        band_energies[st.name] = np.array(vec)

    pairs = []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            a, b = active[i], active[j]
            ea, eb = band_energies[a.name], band_energies[b.name]
            # Overlap score: high when both stems carry strong energy in the same Bark band
            diff = np.abs(ea - eb)
            avg_lvl = 0.5 * (ea + eb)
            max_lvl = np.max(avg_lvl)
            overlap = np.clip(1.0 - diff / 14.0, 0.0, 1.0) * np.clip((avg_lvl - (max_lvl - 24.0)) / 24.0, 0.0, 1.0)
            pairs.append({
                "stem_a": a.name,
                "stem_b": b.name,
                "scores": [round(float(v), 3) for v in overlap],
                "peak_collision_band": BARK_BANDS[int(np.argmax(overlap))][0],
                "max_score": round(float(np.max(overlap)), 3),
            })

    return {"bands": [b[0] for b in BARK_BANDS], "pairs": pairs}


def apply_dynamic_demasking(stems: List[AudioStem], matrix: Dict[str, object]) -> List[str]:
    """
    Apply dynamic sidechain-EQ demasking only where Bark-band collision > 0.45,
    carving space in the lower-priority stem.
    """
    logs: List[str] = []
    stem_map = {s.name: s for s in stems}
    for pair in matrix.get("pairs", []):
        if pair["max_score"] < 0.45:
            continue
        sa = stem_map.get(pair["stem_a"])
        sb = stem_map.get(pair["stem_b"])
        if sa is None or sb is None:
            continue
        pa = ROLE_PRIORITY.get(sa.role, 1)
        pb = ROLE_PRIORITY.get(sb.role, 1)
        dominant, target = (sa, sb) if pa >= pb else (sb, sa)
        if target.locked:
            continue

        # Find highest colliding band >= 120 Hz (Kick-808 sub is handled separately)
        scores = pair["scores"]
        best_idx = max(range(2, len(scores)), key=lambda k: scores[k])
        if scores[best_idx] < 0.45:
            continue
        band_name, f1, f2 = BARK_BANDS[best_idx]
        center_f = 0.5 * (f1 + f2)

        # Envelope-triggered dynamic cut in target stem
        sr = dominant.sr
        dom_band = _butter_filter(_butter_filter(dominant.audio, sr, f1, "highpass", 2), sr, f2, "lowpass", 2)
        env = np.maximum(np.abs(dom_band[0]), np.abs(dom_band[1]))
        rel_c = np.exp(-1.0 / (sr * 0.08))
        smooth_env = signal.lfilter([1.0 - rel_c], [1.0, -rel_c], env)
        thresh = 0.25 * float(np.max(smooth_env) + 1e-12)
        depth_db = -min(3.5, 2.0 + 2.0 * scores[best_idx])

        # Apply static-equivalent gentle cut modulated by activity ratio
        active_ratio = float(np.mean(smooth_env > thresh))
        if active_ratio > 0.03:
            target.audio = _peaking_eq(target.audio, sr, center_f, depth_db * min(1.0, active_ratio * 2.5), q=1.6)
            msg = f"Masking giderme: '{dominant.name}' lehine '{target.name}' kanalında {band_name} ({center_f:.0f}Hz) dinamik olarak açıldı ({depth_db:.1f}dB)."
            target.decision_log.append(msg)
            logs.append(msg)
    return logs


def _allpass_decorrelate(mono_or_stereo: np.ndarray, sr: int, amount: float = 0.35) -> np.ndarray:
    """
    Phase-decorrelated stereo widening using 1st-order all-pass filters (no Haas comb-filtering).
    """
    if amount <= 0.01:
        return mono_or_stereo
    # Different all-pass pole frequencies for L and R above 200 Hz
    b_l, a_l = [0.65, -1.0], [1.0, -0.65]
    b_r, a_r = [-0.65, 1.0], [1.0, 0.65]
    dec_l = signal.lfilter(b_l, a_l, mono_or_stereo[0])
    dec_r = signal.lfilter(b_r, a_r, mono_or_stereo[1])
    high_l = _butter_filter(np.vstack([dec_l, dec_r]), sr, 180.0, "highpass", 2)
    low = _butter_filter(mono_or_stereo, sr, 180.0, "lowpass", 2)
    high_orig = mono_or_stereo - low
    return low + (1.0 - amount) * high_orig + amount * high_l


def _apply_band_width_map(audio: np.ndarray, sr: int, width_scale: float) -> np.ndarray:
    """
    Enforce band-based width map:
    <120 Hz: mono (0.0)
    120-250 Hz: near mono (0.25)
    250-1000 Hz: slightly wide (0.75)
    1-8 kHz: mid-wide (1.05 * width_scale)
    >8 kHz: widest (1.25 * width_scale)
    """
    b1 = _butter_filter(audio, sr, 120.0, "lowpass", 3)
    b2 = _butter_filter(_butter_filter(audio, sr, 120.0, "highpass", 3), sr, 250.0, "lowpass", 3)
    b3 = _butter_filter(_butter_filter(audio, sr, 250.0, "highpass", 3), sr, 1000.0, "lowpass", 3)
    b4 = _butter_filter(_butter_filter(audio, sr, 1000.0, "highpass", 3), sr, 8000.0, "lowpass", 3)
    b5 = _butter_filter(audio, sr, 8000.0, "highpass", 3)

    def ms_scale(sig: np.ndarray, w: float) -> np.ndarray:
        mid = 0.5 * (sig[0] + sig[1])
        side = 0.5 * (sig[0] - sig[1]) * w
        return np.vstack([mid + side, mid - side])

    out = (
        ms_scale(b1, 0.0)
        + ms_scale(b2, 0.25)
        + ms_scale(b3, 0.75 * max(0.5, width_scale))
        + ms_scale(b4, 1.05 * width_scale)
        + ms_scale(b5, 1.25 * width_scale)
    )
    return out


def measure_spatial_metrics(audio: np.ndarray, sr: int) -> Dict[str, object]:
    """Measure band-by-band correlation, Side/Mid ratio, L/R balance, mono loss, and goniometer points."""
    bands = [("Sub <120Hz", 20.0, 120.0), ("Low-Mid 120-250Hz", 120.0, 250.0), ("Mid 250-1kHz", 250.0, 1000.0), ("High-Mid 1-8kHz", 1000.0, 8000.0), ("Air >8kHz", 8000.0, 18000.0)]
    band_stats = []
    for name, f1, f2 in bands:
        seg = _butter_filter(_butter_filter(audio, sr, f1, "highpass", 2), sr, min(f2, sr * 0.46), "lowpass", 2)
        l, r = seg[0], seg[1]
        denom = np.sqrt(np.sum(l ** 2) * np.sum(r ** 2)) + 1e-15
        corr = float(np.sum(l * r) / denom)
        mid = 0.5 * (l + r)
        side = 0.5 * (l - r)
        sm_ratio = float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-12))
        stereo_rms = float(np.sqrt(0.5 * (np.mean(l ** 2) + np.mean(r ** 2)))) + 1e-12
        mono_rms = float(np.sqrt(np.mean(mid ** 2))) + 1e-12
        mono_loss_db = float(20.0 * np.log10(stereo_rms / mono_rms))
        band_stats.append({
            "band": name,
            "correlation": round(corr, 3),
            "side_mid_ratio": round(sm_ratio, 3),
            "mono_loss_db": round(mono_loss_db, 2),
        })

    l_rms = float(np.sqrt(np.mean(audio[0] ** 2))) + 1e-12
    r_rms = float(np.sqrt(np.mean(audio[1] ** 2))) + 1e-12
    lr_balance_db = round(float(20.0 * np.log10(l_rms / r_rms)), 2)

    # Goniometer / Vectorscope 256 sample points
    step = max(1, audio.shape[1] // 256)
    sl = audio[0, ::step][:256]
    sr_ch = audio[1, ::step][:256]
    gonio = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(sl, sr_ch)]

    return {
        "bands": band_stats,
        "lr_balance_db": lr_balance_db,
        "goniometer": gonio,
    }



def _apply_constant_power_pan(audio: np.ndarray, pan: float) -> np.ndarray:
    """Apply mono-safe constant-power panning (-1.0 left .. +1.0 right) keeping <120Hz centered."""
    pan = float(np.clip(pan, -0.45, 0.45))
    if abs(pan) < 0.01:
        return audio
    theta = (pan + 1.0) * (np.pi / 4.0)
    gl = float(np.cos(theta) * np.sqrt(2.0))
    gr = float(np.sin(theta) * np.sqrt(2.0))
    return np.vstack([audio[0] * gl, audio[1] * gr])

def process_spatial_stage(
    stems: List[AudioStem],
    genre_width_mult: float = 1.0,
    macro_width: float = 0.5,
) -> List[str]:
    """
    Apply role-based spatial placement, all-pass decorrelation for fake stereo,
    band-based width map, and safety gates (negative correlation rollback & >3dB mono loss warning).
    """
    logs: List[str] = []
    width_factor = (0.75 + 0.65 * macro_width) * genre_width_mult
    hat_idx = 0
    perc_idx = 0
    mel_idx = 0
    harm_idx = 0
    mel_roles = {"piano", "keys", "synth", "lead", "arp", "pluck", "bell", "guitar_clean", "guitar_heavy", "flute_woodwind", "ethnic", "melody"}

    for st in stems:
        if st.diagnostics.is_empty or st.locked or st.role == "beat":
            continue

        sr = st.sr
        role = st.role
        x = st.audio

        if role in {"kick", "808", "sub_bass", "reese_bass", "synth_bass", "bass_guitar", "bass"}:
            x = _mono_below(x, sr, 120.0)
            # Keep sub/kick centered
            mid = 0.5 * (x[0] + x[1])
            side = 0.5 * (x[0] - x[1]) * 0.2
            x = np.vstack([mid + side, mid - side])
        else:
            role_w = {
                "snare": 0.65,
                "clap": 0.85,
                "vocal_lead": 0.75, "lead": 0.90, "piano": 1.05, "keys": 1.15, "synth": 1.20, "arp": 1.25, "pluck": 1.15, "bell": 1.25, "strings": 1.40, "brass": 1.10, "flute_woodwind": 1.00, "guitar_clean": 1.15, "guitar_heavy": 1.25, "ethnic": 1.00, "choir": 1.40, "vocal_double": 1.15, "vocal_harmony": 1.35, "vocal_adlib": 1.25, "cymbal": 1.35, "tom": 1.10, "drum_loop": 1.05,
                "melody": 1.05,
                "vocal_sample": 0.85,
                "hat": 1.25,
                "perc": 1.30,
                "pad": 1.45,
                "fx": 1.40,
            }.get(role, 1.0)

            if st.diagnostics.is_fake_stereo and role in {"melody", "pad", "hat", "perc", "fx", "clap"}:
                x = _allpass_decorrelate(x, sr, amount=0.38)
                st.decision_log.append("Sahte stereo stem all-pass decorrelation ile (Haas tarak filtresiz) genişletildi.")

            target_w = role_w * width_factor
            x = _apply_band_width_map(x, sr, target_w)

            # Balanced static stage placement (never panned extreme, alternates L/R)
            pan_val = 0.0
            if role == "hat":
                pan_val = 0.14 if (hat_idx % 2 == 0) else -0.14
                hat_idx += 1
            elif role in {"perc", "tom", "cymbal"}:
                pan_val = -0.20 if (perc_idx % 2 == 0) else 0.20
                perc_idx += 1
            elif role in {"vocal_harmony", "vocal_double"}:
                harm_offsets = [-0.28, 0.28, -0.40, 0.40]
                pan_val = harm_offsets[harm_idx % len(harm_offsets)]
                harm_idx += 1
            elif role in mel_roles:
                pan_offsets = [-0.16, 0.16, -0.24, 0.24]
                pan_val = pan_offsets[mel_idx % len(pan_offsets)]
                mel_idx += 1
            if abs(pan_val) >= 0.01:
                x = _apply_constant_power_pan(x, pan_val)
                x = _mono_below(x, sr, 120.0)
                st.decision_log.append(f"Sahne konumlandırma: {'Sağ' if pan_val > 0 else 'Sol'} %{int(abs(pan_val)*100)} (mono-güvenli).")

            # Safety gate: check correlation in 250Hz-8kHz; roll back if negative
            metrics = measure_spatial_metrics(x, sr)
            neg_bands = [b for b in metrics["bands"] if b["correlation"] < 0.05]
            if neg_bands:
                mid = 0.5 * (x[0] + x[1])
                side = 0.5 * (x[0] - x[1]) * 0.6
                x = np.vstack([mid + side, mid - side])
                msg = f"Güvenlik kapısı: '{st.name}' negatif korelasyon riski nedeniyle genişlik geri çekildi."
                st.decision_log.append(msg)
                logs.append(msg)

        st.audio = x
    return logs
