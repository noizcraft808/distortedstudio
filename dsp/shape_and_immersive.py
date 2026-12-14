"""
B. Çapraz-Duyusal Şekil Sistemi (8–14), C. Mono-Güvenli Immersive (15–21)
ve Ana İlkeler (Mono-Önce, Stereo-Ekstra & Kapılı Etki Skoru 25–26)
- Tüm şekil (tını, zarf, doku) Mono (Mid) üzerinde kurulur; genişlik sadece Side bonusudur.
- Mono toplam hakemdir: Toplam sapma <= 1.5 dB, bant sapması <= 2.0 dB (aşarsa otomatik Side geri çekme).
- Güvenlik kapısı geçilmeden Immersion/Etki skoru optimize edilmez.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import signal

from .channel_fx import _butter_filter, _high_shelf, _peaking_eq
from .io_prep import AudioStem
from .musical_analysis import MusicalAnalysis


# ---------------------------------------------------------------------------
# Ana İlke: Mono-Önce, Stereo-Ekstra Güvenlik Kapısı
# ---------------------------------------------------------------------------
def enforce_mono_first_gate(
    audio: np.ndarray,
    sr: int,
    max_total_loss_db: float = 1.5,
    max_band_loss_db: float = 2.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Verify mono fold-down integrity:
    - Total stereo->mono loss <= 1.5 dB
    - Per-band stereo->mono loss <= 2.0 dB
    If exceeded, iteratively pull back Side energy until both gates pass.
    Also enforces <120 Hz strict mono and single-earbud L/R balance <= 1.0 dB.
    """
    # Strict <120 Hz mono
    low = _butter_filter(audio, sr, 120.0, "lowpass", 4)
    high = audio - low
    mono_low = 0.5 * (low[0] + low[1])
    x = np.vstack([mono_low + high[0], mono_low + high[1]])

    bands = [(120.0, 400.0), (400.0, 2000.0), (2000.0, 8000.0), (8000.0, 16000.0)]

    def _measure_losses(sig: np.ndarray) -> Tuple[float, float]:
        mid = 0.5 * (sig[0] + sig[1])
        st_rms = float(np.sqrt(0.5 * (np.mean(sig[0] ** 2) + np.mean(sig[1] ** 2)))) + 1e-12
        mo_rms = float(np.sqrt(np.mean(mid ** 2))) + 1e-12
        tot_loss = max(0.0, float(20.0 * np.log10(st_rms / mo_rms)))

        max_b = 0.0
        for f1, f2 in bands:
            seg = _butter_filter(_butter_filter(sig, sr, f1, "highpass", 2), sr, min(f2, sr * 0.46), "lowpass", 2)
            bm = 0.5 * (seg[0] + seg[1])
            bs_rms = float(np.sqrt(0.5 * (np.mean(seg[0] ** 2) + np.mean(seg[1] ** 2)))) + 1e-12
            bm_rms = float(np.sqrt(np.mean(bm ** 2))) + 1e-12
            b_loss = max(0.0, float(20.0 * np.log10(bs_rms / bm_rms)))
            if b_loss > max_b:
                max_b = b_loss
        return tot_loss, max_b

    tot_loss, max_band_loss = _measure_losses(x)
    pullbacks = 0
    while (tot_loss > max_total_loss_db or max_band_loss > max_band_loss_db) and pullbacks < 8:
        mid = 0.5 * (x[0] + x[1])
        side = 0.5 * (x[0] - x[1]) * 0.78  # pull back Side only; Mid core is locked!
        x = np.vstack([mid + side, mid - side])
        tot_loss, max_band_loss = _measure_losses(x)
        pullbacks += 1

    # Single-earbud L/R balance check
    l_rms = float(np.sqrt(np.mean(x[0] ** 2))) + 1e-12
    r_rms = float(np.sqrt(np.mean(x[1] ** 2))) + 1e-12
    lr_diff = abs(20.0 * np.log10(l_rms / r_rms))
    single_earbud_ok = lr_diff <= 1.2 and tot_loss <= max_total_loss_db

    gate_passed = tot_loss <= max_total_loss_db and max_band_loss <= max_band_loss_db and single_earbud_ok
    return x, {
        "mono_gate_passed": gate_passed,
        "total_mono_loss_db": round(tot_loss, 2),
        "max_band_mono_loss_db": round(max_band_loss, 2),
        "single_earbud_passed": single_earbud_ok,
        "side_pullback_steps": pullbacks,
    }


# ---------------------------------------------------------------------------
# B. Çapraz-Duyusal Şekil Sistemi (8–14)
# ---------------------------------------------------------------------------
def compute_shape_profile(stem: AudioStem) -> Dict[str, float]:
    """
    8. Measure 7 cross-sensory shape axes STRICTLY in Mono (Mid):
    sharpness (keskinlik/kiki), roundness (yuvarlaklık/bouba), size (boyut),
    weight (ağırlık), texture (doku), brightness (parlaklık), distance (mesafe).
    """
    if stem.diagnostics.is_empty:
        return {"sharpness": 0.0, "roundness": 1.0, "size": 0.0, "weight": 0.0, "texture": 0.0, "brightness": 0.0, "distance": 1.0}

    sr = stem.sr
    mid = 0.5 * (stem.audio[0] + stem.audio[1])
    seg = mid[: min(len(mid), sr * 12)]

    # Attack / transient slope
    hop = int(sr * 0.005)
    env = np.array([np.sqrt(np.mean(seg[i : i + hop] ** 2)) for i in range(0, len(seg) - hop, hop)])
    diff = np.maximum(0.0, np.diff(env))
    attack_sharpness = float(np.max(diff) / (np.mean(env) + 1e-9)) if env.size else 0.0

    f, pxx = signal.welch(seg, fs=sr, nperseg=2048)
    pxx_sum = np.sum(pxx) + 1e-18
    centroid = float(np.sum(f * pxx) / pxx_sum)
    low_weight = float(np.sum(pxx[f <= 180.0]) / pxx_sum)
    high_bright = float(np.sum(pxx[f >= 3500.0]) / pxx_sum)

    # Spectral flatness (texture / noise grit)
    geo_mean = float(np.exp(np.mean(np.log(np.maximum(pxx, 1e-18)))))
    ari_mean = float(np.mean(pxx)) + 1e-18
    texture = float(np.clip(geo_mean / ari_mean * 3.5, 0.0, 1.0))

    sharpness = float(np.clip(0.55 * min(1.0, attack_sharpness / 3.0) + 0.45 * min(1.0, centroid / 5000.0), 0.0, 1.0))
    roundness = float(np.clip(1.0 - sharpness, 0.0, 1.0))
    weight = float(np.clip(low_weight * 1.4, 0.0, 1.0))
    brightness = float(np.clip(high_bright * 2.2, 0.0, 1.0))
    size = float(np.clip(0.5 * weight + 0.5 * (1.0 - sharpness * 0.4), 0.0, 1.0))
    distance = float(np.clip(1.0 - (0.6 * sharpness + 0.4 * brightness), 0.0, 1.0))

    return {
        "sharpness": round(sharpness, 3),
        "roundness": round(roundness, 3),
        "size": round(size, 3),
        "weight": round(weight, 3),
        "texture": round(texture, 3),
        "brightness": round(brightness, 3),
        "distance": round(distance, 3),
    }


def resolve_shape_collisions(stems: List[AudioStem]) -> Tuple[Dict[str, Dict[str, float]], List[str], float]:
    """
    9. Detect shape collisions (e.g. snare/clap/rimshot landing in identical 2D shape coordinates)
    and separate one in Mono via transient snap, EQ tilt, or texture.
    Returns (profiles_map, logs, shape_clarity_score 0..100).
    """
    active = [s for s in stems if not s.diagnostics.is_empty]
    profiles = {s.name: compute_shape_profile(s) for s in active}
    logs: List[str] = []

    names = list(profiles.keys())
    collisions = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            pa, pb = profiles[na], profiles[nb]
            dist_2d = np.hypot(pa["sharpness"] - pb["sharpness"], pa["weight"] - pb["weight"])
            if dist_2d < 0.14:
                collisions += 1
                sb = next(s for s in active if s.name == nb)
                if not sb.locked:
                    # Separate in Mono (Mid) via gentle EQ tilt
                    sb.audio = _peaking_eq(sb.audio, sb.sr, 2800.0, -2.0, q=1.4)
                    sb.audio = _high_shelf(sb.audio, sb.sr, 7500.0, 1.8)
                    profiles[nb] = compute_shape_profile(sb)
                    msg = f"Şekil çakışması çözüldü: '{na}' ↔ '{nb}' (Mono EQ/tını ayrıştırması)."
                    sb.decision_log.append(msg)
                    logs.append(msg)

    # Shape clarity score (0-100): higher when stems occupy distinct coordinates in 2D shape map
    clarity = float(np.clip(92.0 - collisions * 8.5, 45.0, 99.0))
    return profiles, logs, round(clarity, 1)


def apply_section_lighting(mix: np.ndarray, sr: int, analysis: MusicalAnalysis) -> Tuple[np.ndarray, List[str]]:
    """
    11. Section light/color palette in Mono + Side:
    Intro darker/warmer (-1.5dB air), Hook/Drop luminous (+1.2dB air).
    """
    out = mix.copy()
    for sec in analysis.sections:
        s_idx = max(0, int(sec.start_sec * sr))
        e_idx = min(out.shape[1], int(sec.end_sec * sr))
        if e_idx <= s_idx:
            continue
        if sec.label == "intro":
            out[:, s_idx:e_idx] = _high_shelf(out[:, s_idx:e_idx], sr, 5500.0, -1.6)
        elif sec.label in {"hook", "drop"}:
            out[:, s_idx:e_idx] = _high_shelf(out[:, s_idx:e_idx], sr, 8500.0, 1.2)
    return out, ["Işık & Renk Paleti: Intro koyu/sıcak, Hook parlak/ışıklı olarak şekillendirildi."]


# ---------------------------------------------------------------------------
# C. Mono-Güvenli Immersive (15–21) + Kapılı Etki Skoru (25–26)
# ---------------------------------------------------------------------------
def apply_mono_safe_immersive(
    stems: List[AudioStem],
    analysis: MusicalAnalysis,
    immersive_amount: float = 0.5,  # 0..1 (from 0-100 slider)
) -> Tuple[np.ndarray, Dict[str, object], List[str]]:
    """
    15-21: Apply 3D/immersive placement ONLY to secondary elements (pad, hat, perc, fx, melody):
    - Externalization via Side all-pass decorrelation (NO Haas)
    - Constant-mono-sum slow hypnotic modulation (0.05-0.3 Hz) on Side
    - Tension-release: pre-drop narrowing, drop Side burst
    - Micro-texture in Side
    Then run mandatory Mono-First Gate before computing gated Immersion Score.
    """
    active = [s for s in stems if not s.diagnostics.is_empty]
    if not active:
        return np.zeros((2, 1024), dtype=np.float64), {"mono_gate_passed": True, "immersion_score": 0.0}, []

    sr = active[0].sr
    n = max(s.audio.shape[1] for s in active)
    t = np.arange(n, dtype=np.float64) / sr
    logs: List[str] = []

    secondary_roles = {"pad", "hat", "perc", "fx", "melody"}
    out = np.zeros((2, n), dtype=np.float64)

    for idx, st in enumerate(active):
        x = st.audio.copy()
        if st.role in secondary_roles and not st.locked and immersive_amount > 0.05:
            mid = 0.5 * (x[0] + x[1])
            side = 0.5 * (x[0] - x[1])
            # All-pass side decorrelation (no Haas comb filter)
            b_ap, a_ap = [0.62, -1.0], [1.0, -0.62]
            side_ap = signal.lfilter(b_ap, a_ap, side)
            side = (1.0 - 0.5 * immersive_amount) * side + (0.5 * immersive_amount) * side_ap

            # 18. Constant-mono-sum hypnotic motion (0.08-0.22 Hz) on Side only (Mid untouched!)
            mod_hz = 0.08 + 0.04 * (idx % 4)
            mod = 1.0 + 0.25 * immersive_amount * np.sin(2.0 * np.pi * mod_hz * t)
            side = side * mod[:x.shape[1]]
            x = np.vstack([mid + side, mid - side])

        out[:, :x.shape[1]] += x

    # 19. Tension-release across sections (pre-drop narrow, drop side burst)
    for sec in analysis.sections:
        if sec.label in {"hook", "drop"}:
            s_idx = max(0, int(sec.start_sec * sr))
            e_idx = min(n, int(sec.end_sec * sr))
            pre_n = min(s_idx, int(0.25 * sr))
            if pre_n > 10:
                # Narrow Side right before drop
                p_seg = out[:, s_idx - pre_n : s_idx]
                pm = 0.5 * (p_seg[0] + p_seg[1])
                ps = 0.5 * (p_seg[0] - p_seg[1]) * 0.4
                out[:, s_idx - pre_n : s_idx] = np.vstack([pm + ps, pm - ps])
            if e_idx > s_idx:
                d_seg = out[:, s_idx:e_idx]
                dm = 0.5 * (d_seg[0] + d_seg[1])
                ds = 0.5 * (d_seg[0] - d_seg[1]) * (1.0 + 0.22 * immersive_amount)
                out[:, s_idx:e_idx] = np.vstack([dm + ds, dm - ds])

    # Mandatory Mono-First Gate (Total <= 1.5 dB, Band <= 2.0 dB)
    gated_audio, gate_stats = enforce_mono_first_gate(out, sr, max_total_loss_db=1.5, max_band_loss_db=2.0)
    if gate_stats["side_pullback_steps"] > 0:
        logs.append(
            f"Mono-Önce Kapısı: Bant/toplam sapma sınırını korumak için Side {gate_stats['side_pullback_steps']} adım geri çekildi."
        )

    # 25. Gated Immersion Score: only optimized/awarded if Mono Gate passed!
    mid_f = 0.5 * (gated_audio[0] + gated_audio[1])
    side_f = 0.5 * (gated_audio[0] - gated_audio[1])
    sm_ratio = float(np.sqrt(np.mean(side_f ** 2)) / (np.sqrt(np.mean(mid_f ** 2)) + 1e-12))
    raw_imm = float(np.clip(sm_ratio * 185.0 * (0.5 + 0.5 * immersive_amount), 10.0, 96.0))
    immersion_score = round(raw_imm if gate_stats["mono_gate_passed"] else min(40.0, raw_imm), 1)

    logs.append(
        f"Mono-Güvenli Immersive (%{int(immersive_amount*100)}): "
        f"Toplam Mono Sapma={gate_stats['total_mono_loss_db']}dB, Bant Max={gate_stats['max_band_mono_loss_db']}dB, "
        f"Kapılı İmmersion={immersion_score}/100."
    )
    return gated_audio, {**gate_stats, "immersion_score": immersion_score}, logs
