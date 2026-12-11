"""
2. Gain Staging
- K-ağırlıklı / algısal ölçüm (ITU-R BS.1770-4)
- Her stem ~-18 dBFS RMS, tepe -10/-12 dBFS referansına getirilir
- Başlangıç dengesi: kick ve snare/clap önde, 808 kick ile aynı algısal seviyede, melodi destekleyici, hat'ler arkada
- Stem çıktılarına -6 dBFS headroom, mix/master çıktısına hedef LUFS (-14 veya -8..-10) ve -1 dBTP peak
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import signal

from .io_prep import AudioStem


# Role-based initial perceptual offset relative to -18 LUFS reference
ROLE_BALANCE_DB: Dict[str, float] = {
    "kick": 1.5,
    "808": 1.2,       # matched perceptually with kick
    "bass": 0.5,
    "snare": 1.0,
    "clap": 0.8,
    "vocal_sample": -0.5,
    "vocal_lead": 0.5, "lead": -0.5, "piano": -2.0, "keys": -2.5, "synth": -2.5, "arp": -3.0, "pluck": -2.5, "bell": -3.5, "strings": -3.5, "brass": -2.0, "flute_woodwind": -2.5, "guitar_clean": -2.0, "guitar_heavy": -1.5, "ethnic": -2.0, "choir": -4.0, "vocal_harmony": -3.5, "sub_bass": 0.5, "reese_bass": 0.0, "synth_bass": 0.0, "bass_guitar": 0.0, "cymbal": -3.5, "tom": -1.0, "drum_loop": 0.0,
    "melody": -2.5,
    "pad": -5.5,
    "hat": -4.5,
    "perc": -4.0,
    "fx": -3.5,
    "unknown": -2.0,
}


def _k_weighting_filter(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770-4 K-weighting (high-shelf +4dB@1.5kHz + RLB HPF@38Hz) in 64-bit float."""
    # Stage 1: High-shelf pre-filter (~+4 dB above 1500 Hz)
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b0 = (Vh + Vb * K / Q + K * K) / a0
    b1 = 2.0 * (K * K - Vh) / a0
    b2 = (Vh - Vb * K / Q + K * K) / a0
    a1 = 2.0 * (K * K - 1.0) / a0
    a2 = (1.0 - K / Q + K * K) / a0

    # Stage 2: Revised Low-frequency B-weighting (RLB) high-pass (~38 Hz)
    sos_rlb = signal.butter(2, 38.0, btype="highpass", fs=sr, output="sos")

    out = np.zeros_like(audio, dtype=np.float64)
    for ch in range(audio.shape[0]):
        y1 = signal.lfilter([b0, b1, b2], [1.0, a1, a2], audio[ch])
        out[ch] = signal.sosfilt(sos_rlb, y1)
    return out


def compute_k_weighted_lufs(audio: np.ndarray, sr: int) -> float:
    """Compute integrated LUFS (K-weighted) with -70 LUFS silence gating."""
    if audio.size == 0 or np.max(np.abs(audio)) < 1e-8:
        return -70.0
    kw = _k_weighting_filter(audio, sr)
    block_n = int(0.4 * sr)
    hop_n = int(0.1 * sr)
    if kw.shape[1] < block_n:
        ms = float(np.mean(kw ** 2))
        return float(-0.691 + 10.0 * np.log10(max(ms, 1e-12)))

    powers = []
    for i in range(0, kw.shape[1] - block_n + 1, hop_n):
        seg = kw[:, i : i + block_n]
        # Stereo channel sum of mean squares
        z = float(np.mean(seg[0] ** 2) + np.mean(seg[1] ** 2))
        lufs_b = -0.691 + 10.0 * np.log10(max(z, 1e-12))
        if lufs_b > -70.0:
            powers.append(z)
    if not powers:
        return -70.0
    avg_z = float(np.mean(powers))
    rel_thresh = -0.691 + 10.0 * np.log10(max(avg_z, 1e-12)) - 10.0
    gated = [p for p in powers if (-0.691 + 10.0 * np.log10(max(p, 1e-12))) >= rel_thresh]
    final_z = float(np.mean(gated)) if gated else avg_z
    return round(float(-0.691 + 10.0 * np.log10(max(final_z, 1e-12))), 2)


def gain_stage_stems(
    stems: List[AudioStem],
    target_rms_dbfs: float = -18.0,
    peak_ceiling_dbfs: float = -10.5,
) -> None:
    """
    Bring each stem to perceptual reference (~-18 dBFS K-weighted / RMS, peak -10/-12 dBFS),
    then apply role-based initial balance while respecting locked stems.
    """
    kick_lufs = None
    for st in stems:
        if st.diagnostics.is_empty or st.locked:
            continue

        # Measure active regions (above -50 dBFS) so sparse hits (kick/snare) aren't over-boosted
        mono = 0.5 * (st.audio[0] + st.audio[1])
        abs_m = np.abs(mono)
        active_mask = abs_m > 10 ** (-48.0 / 20.0)
        if not np.any(active_mask):
            continue

        kw = _k_weighting_filter(st.audio, st.sr)
        active_kw = kw[:, active_mask]
        active_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(active_kw ** 2))), 1e-12)))
        peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(st.audio))), 1e-12)))

        # Compute gain to reach -18 dBFS perceptual reference without exceeding peak ceiling
        gain_db = target_rms_dbfs - active_rms_db
        if peak_db + gain_db > peak_ceiling_dbfs:
            gain_db = peak_ceiling_dbfs - peak_db

        # Apply role balance
        role_offset = ROLE_BALANCE_DB.get(st.role, -2.0)
        total_gain_db = np.clip(gain_db + role_offset, -24.0, 18.0)
        st.audio *= 10.0 ** (total_gain_db / 20.0)

        new_lufs = compute_k_weighted_lufs(st.audio, st.sr)
        if st.role == "kick":
            kick_lufs = new_lufs
        st.decision_log.append(
            f"Gain staging: K-ağırlıklı aktif seviye {active_rms_db:.1f} dBFS -> {total_gain_db:+.1f} dB "
            f"(rol dengesi '{st.role}': {role_offset:+.1f} dB, çıktı {new_lufs:.1f} LUFS)."
        )

    # Match 808 perceptually to kick if both exist and 808 is unlocked
    if kick_lufs is not None:
        for st in stems:
            if st.role == "808" and not st.diagnostics.is_empty and not st.locked:
                lufs_808 = compute_k_weighted_lufs(st.audio, st.sr)
                diff = np.clip(kick_lufs - lufs_808, -6.0, 6.0)
                if abs(diff) > 0.4:
                    st.audio *= 10.0 ** (diff / 20.0)
                    st.decision_log.append(
                        f"808 algısal seviyesi Kick ile eşitlendi ({diff:+.1f} dB)."
                    )
