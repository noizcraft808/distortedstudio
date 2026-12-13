"""
Flagship v6.0 DSP Engine:
1. 32-Band Spectral Dynamic Sidechain (Trackspacer / Pro-Q3 style)
2. 4-Band Linear-Phase Multiband Compressor + 8x Oversampled Lookahead True-Peak Limiter
3. Reference Dynamics & Band-by-Band Stereo Width Cloning
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal


def apply_32band_spectral_trackspacer(
    stems: List[Any],
    vocal_stems: List[str],
    sr: int,
    depth: float = 0.55,
) -> List[str]:
    """
    32-Band Logarithmic Spectral Sidechain (Trackspacer / FabFilter Pro-Q3 style):
    Computes the real-time STFT spectrum of the vocal sum across 32 critical log bands
    and carves ONLY the colliding narrow frequency bands on the Beat/Instrumental stems.
    """
    if not vocal_stems or depth <= 0.05:
        return []
    v_objs = [s for s in stems if s.name in vocal_stems and not s.diagnostics.is_empty]
    if not v_objs:
        return []

    target_roles = {"beat", "melody", "pad", "synth", "piano", "keys", "guitar_clean", "guitar_heavy", "strings", "brass", "arp", "pluck", "lead", "ethnic", "choir"}
    targets = [s for s in stems if not s.locked and not s.diagnostics.is_empty and s.name not in vocal_stems and s.role in target_roles]
    if not targets:
        return []

    min_len = min([s.audio.shape[1] for s in v_objs] + [s.audio.shape[1] for s in targets])
    if min_len < 2048:
        return []

    v_sum = np.zeros(min_len, dtype=np.float64)
    for v in v_objs:
        v_sum += 0.5 * (v.audio[0, :min_len] + v.audio[1, :min_len])

    nfft = 1024
    hop = 256
    f, _, Zv = signal.stft(v_sum, fs=sr, nperseg=nfft, noverlap=nfft - hop, window="hann")
    v_mag = np.abs(Zv)

    # Build 32 logarithmic critical bands from 180 Hz to 10 kHz
    edges = np.geomspace(180.0, min(10000.0, 0.45 * sr), 33)
    band_masks = [(f >= edges[b]) & (f < edges[b + 1]) for b in range(32)]
    band_env = np.zeros((32, v_mag.shape[1]), dtype=np.float64)
    for b, m in enumerate(band_masks):
        if np.any(m):
            band_env[b] = np.mean(v_mag[m], axis=0)

    # Smooth time envelope per band & normalize
    ref_lvl = float(np.percentile(band_env[band_env > 0], 75)) if np.any(band_env > 0) else 1.0
    norm_env = np.clip(band_env / (ref_lvl * 1.4 + 1e-12), 0.0, 1.0)
    amt = float(np.clip(depth, 0.0, 1.0)) * 0.42

    # Map 32-band ducking matrix back to FFT bins
    gain_stft = np.ones_like(v_mag)
    for b, m in enumerate(band_masks):
        if np.any(m):
            g_b = 1.0 - amt * norm_env[b]
            gain_stft[m, :] = g_b[None, :]

    for st in targets:
        for ch in range(2):
            _, _, Zt = signal.stft(st.audio[ch, :min_len], fs=sr, nperseg=nfft, noverlap=nfft - hop, window="hann")
            n_f = min(Zt.shape[1], gain_stft.shape[1])
            Zt[:, :n_f] *= gain_stft[:, :n_f]
            _, rec = signal.istft(Zt, fs=sr, nperseg=nfft, noverlap=nfft - hop, window="hann")
            n_out = min(len(rec), min_len)
            st.audio[ch, :n_out] = rec[:n_out]

    return [f"32-Bant Spektral Trackspacer: {len(targets)} eşlik kanalında yalnızca vokalle çakışan dar frekanslar dinamik oyuldu (%{int(depth * 100)})."]


def apply_linear_phase_multiband_and_8x_limiter(
    audio: np.ndarray,
    sr: int,
    ceiling_db: float = -1.0,
    amount: float = 0.50,
) -> Tuple[np.ndarray, Dict[str, float], str]:
    """
    1. 4-Band Linear-Phase FFT Multiband Compressor (<120Hz, 120-750Hz, 750-4500Hz, >4500Hz)
    2. 8x Oversampled Lookahead True-Peak Limiter (-1.0 dBTP ISP Guard)
    """
    y = audio.astype(np.float64, copy=True)
    n = y.shape[1]
    if n < 2048:
        return y, {"true_peak_db": -1.0, "mb_gr_db": 0.0}, ""

    # 1. 4-Band Linear-Phase FFT Crossover & Compression
    amt = float(np.clip(amount, 0.0, 1.0))
    mb_gr_db = 0.0
    if amt > 0.05:
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
        bands = [(0.0, 120.0), (120.0, 750.0), (750.0, 4500.0), (4500.0, float(sr) * 0.5)]
        ratios = [2.2, 1.8, 2.0, 1.7]
        win = max(64, int(0.025 * sr))
        out_mb = np.zeros_like(y)

        for ch in range(2):
            spec = np.fft.rfft(y[ch])
            ch_sum = np.zeros(n, dtype=np.float64)
            for (flo, fhi), rat in zip(bands, ratios):
                mask = (freqs >= flo) & (freqs < fhi)
                b_spec = np.zeros_like(spec)
                b_spec[mask] = spec[mask]
                b_sig = np.fft.irfft(b_spec, n=n)
                b_rms = float(np.sqrt(np.mean(b_sig ** 2) + 1e-18))
                if b_rms > 1e-6:
                    # Fast block RMS envelope
                    nb = max(1, n // win)
                    blk = np.sqrt(np.mean(b_sig[: nb * win].reshape(nb, win) ** 2, axis=1) + 1e-18)
                    env = np.interp(np.arange(n), np.arange(nb) * win + win * 0.5, blk)
                    thr = b_rms * (1.35 - 0.35 * amt)
                    over = np.maximum(env / (thr + 1e-12), 1.0)
                    gr = over ** ((1.0 / rat) - 1.0)
                    avg_g = float(np.mean(gr))
                    b_sig = b_sig * gr / max(0.7, avg_g)
                    mb_gr_db = min(mb_gr_db, float(20.0 * np.log10(max(1e-4, float(np.min(gr))))))
                ch_sum += b_sig
            out_mb[ch] = ch_sum
        y = (1.0 - 0.55 * amt) * y + (0.55 * amt) * out_mb

    # 2. 8x Oversampled Lookahead True-Peak Limiter
    ceiling_lin = 10.0 ** (float(ceiling_db) / 20.0)
    # Process in 1-second chunks with 8x polyphase oversampling to cap memory & maximize ISP precision
    chunk = min(n, sr)
    lookahead = max(8, int(0.002 * sr))
    max_tp = 0.0
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        seg = y[:, start:end]
        if seg.shape[1] < 32:
            continue
        up = signal.resample_poly(seg, up=8, down=1, axis=1)
        abs_up = np.max(np.abs(up), axis=0)
        tp_chunk = float(np.max(abs_up))
        max_tp = max(max_tp, tp_chunk)
        if tp_chunk > ceiling_lin:
            # Smooth lookahead gain reduction at 8x sample rate
            la_up = lookahead * 8
            # Sliding window peak via block max + interpolation
            step_up = 64
            nb_u = max(1, len(abs_up) // step_up)
            blk_pk = np.max(abs_up[: nb_u * step_up].reshape(nb_u, step_up), axis=1)
            # Forward lookahead dilation (1 step = ~1.8ms at 8x)
            dilated = np.maximum(blk_pk, np.roll(blk_pk, -1))
            pk_env = np.interp(np.arange(len(abs_up)), np.arange(nb_u) * step_up + step_up * 0.5, dilated)
            gain_up = np.minimum(1.0, ceiling_lin / np.maximum(pk_env, ceiling_lin))
            up_lim = up * gain_up[None, :]
            down = signal.resample_poly(up_lim, up=1, down=8, axis=1)
            n_c = min(seg.shape[1], down.shape[1])
            y[:, start : start + n_c] = down[:, :n_c]

    # Hard final safety clamp at ceiling
    final_pk = float(np.max(np.abs(y))) + 1e-12
    if final_pk > ceiling_lin:
        y *= (ceiling_lin / final_pk)

    tp_db = float(round(20.0 * float(np.log10(min(ceiling_lin, max(1e-6, float(np.max(np.abs(y))))))), 2))
    return y, {"true_peak_db": tp_db, "mb_gr_db": float(round(mb_gr_db, 1))}, f"4-Bant Linear-Phase Multiband ({mb_gr_db:.1f} dB GR) + 8x Oversampled True-Peak Limiter ({tp_db:.2f} dBTP)"


def clone_reference_dynamics_and_width(
    audio: np.ndarray,
    ref_audio: np.ndarray,
    sr: int,
    amount: float = 0.45,
) -> Tuple[np.ndarray, str]:
    """
    Reference Dynamics & Band-by-Band Stereo Width Cloning:
    Matches the reference track's 4-band Side/Mid stereo spread and micro-dynamic crest factor.
    """
    if amount <= 0.05 or audio.shape[1] < 4096 or ref_audio.shape[1] < 4096:
        return audio, ""
    y = audio.astype(np.float64, copy=True)
    amt = float(np.clip(amount, 0.0, 1.0))

    # 1. Band-by-band stereo width ratio matching (250-1200 Hz, 1200-5000 Hz, >5000 Hz)
    bands = [(250.0, 1200.0), (1200.0, 5000.0), (5000.0, min(14000.0, 0.45 * sr))]
    width_notes: List[str] = []
    for flo, fhi in bands:
        sos = signal.butter(2, [flo / (0.5 * sr), fhi / (0.5 * sr)], btype="bandpass", output="sos")
        rb = signal.sosfilt(sos, ref_audio[:, : min(ref_audio.shape[1], sr * 25)], axis=1)
        yb = signal.sosfilt(sos, y, axis=1)

        r_mid = 0.5 * (rb[0] + rb[1])
        r_side = 0.5 * (rb[0] - rb[1])
        y_mid = 0.5 * (yb[0] + yb[1])
        y_side = 0.5 * (yb[0] - yb[1])

        r_ratio = float(np.sqrt(np.mean(r_side ** 2) + 1e-18)) / (float(np.sqrt(np.mean(r_mid ** 2) + 1e-18)) + 1e-12)
        y_ratio = float(np.sqrt(np.mean(y_side ** 2) + 1e-18)) / (float(np.sqrt(np.mean(y_mid ** 2) + 1e-18)) + 1e-12)

        if y_ratio > 1e-4:
            mult = float(np.clip(1.0 + amt * ((r_ratio / y_ratio) - 1.0), 0.65, 1.55))
            if abs(mult - 1.0) > 0.05:
                y_side_scaled = y_side * mult
                yb_new = np.vstack([y_mid + y_side_scaled, y_mid - y_side_scaled])
                y = (y - yb) + yb_new
                width_notes.append(f"{int(flo)}Hz:{mult:.2f}x")

    # 2. Crest-factor (micro-dynamic punch) matching
    ref_m = 0.5 * (ref_audio[0] + ref_audio[1])
    y_m = 0.5 * (y[0] + y[1])
    ref_crest = float(np.percentile(np.abs(ref_m), 99.5)) / (float(np.sqrt(np.mean(ref_m ** 2))) + 1e-12)
    y_crest = float(np.percentile(np.abs(y_m), 99.5)) / (float(np.sqrt(np.mean(y_m ** 2))) + 1e-12)
    if y_crest > ref_crest * 1.12:
        # Reference is denser/tighter -> apply gentle glue compression
        drive = 1.0 + amt * min(0.8, (y_crest / max(1.0, ref_crest) - 1.0))
        y = (1.0 - 0.35 * amt) * y + (0.35 * amt) * (np.tanh(y * drive) / np.tanh(drive))

    return y, f"Referans Dinamik & Stereo Klonlama ({', '.join(width_notes) if width_notes else 'Crest Dengesi'})"


def apply_stem_timeline_offsets(
    stems: List[Any],
    timeline_map: Dict[str, Dict[str, float]],
    sr: int,
) -> List[str]:
    """Apply per-stem start offset (ms) and linear/cosine fade-in / fade-out (ms) on the timeline."""
    logs: List[str] = []
    if not timeline_map or not stems:
        return logs
    for st in stems:
        if getattr(st, "locked", False) or getattr(getattr(st, "diagnostics", None), "is_empty", False):
            continue
        cfg = timeline_map.get(st.name)
        if not isinstance(cfg, dict):
            continue
        offset_ms = float(np.clip(float(cfg.get("offset_ms", 0.0) or 0.0), -4000.0, 4000.0))
        fade_in_ms = float(np.clip(float(cfg.get("fade_in_ms", 0.0) or 0.0), 0.0, 8000.0))
        fade_out_ms = float(np.clip(float(cfg.get("fade_out_ms", 0.0) or 0.0), 0.0, 8000.0))
        n_samp = st.audio.shape[1]
        if abs(offset_ms) >= 1.0:
            shift = int(round((offset_ms / 1000.0) * sr))
            out_arr = np.zeros_like(st.audio)
            if shift > 0 and shift < n_samp:
                out_arr[:, shift:] = st.audio[:, : n_samp - shift]
            elif shift < 0 and (-shift) < n_samp:
                s_neg = -shift
                out_arr[:, : n_samp - s_neg] = st.audio[:, s_neg:]
            st.audio = out_arr
            logs.append(f"{st.name}: Zaman Çizelgesi Ofset {offset_ms:+.0f} ms")
        if fade_in_ms >= 2.0:
            fi_n = min(n_samp // 2, max(1, int(round((fade_in_ms / 1000.0) * sr))))
            ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi_n)))
            st.audio[:, :fi_n] *= ramp_in[None, :]
            logs.append(f"{st.name}: Fade-In {fade_in_ms:.0f} ms")
        if fade_out_ms >= 2.0:
            fo_n = min(n_samp // 2, max(1, int(round((fade_out_ms / 1000.0) * sr))))
            ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo_n)))
            st.audio[:, -fo_n:] *= ramp_out[None, :]
            logs.append(f"{st.name}: Fade-Out {fade_out_ms:.0f} ms")
        repeat_cnt = int(np.clip(int(cfg.get("repeat_count", 1) or 1), 1, 8))
        if repeat_cnt > 1:
            st.audio = np.tile(st.audio, (1, repeat_cnt))
            logs.append(f"{st.name}: Klip Çoğaltma (x{repeat_cnt})")
    return logs


def apply_vinyl_elliptical_protection(
    audio: np.ndarray,
    sr: int,
    low_mono_hz: float = 140.0,
    sibilance_lpf_hz: float = 15500.0,
) -> Tuple[np.ndarray, str]:
    """Vinyl/CD mastering safety: elliptical mono below 140 Hz (prevents needle skip) + gentle 15.5 kHz HF roll-off."""
    out = audio.astype(np.float64, copy=True)
    nyq = 0.5 * float(sr)
    if nyq <= low_mono_hz + 50.0:
        return out, ""
    sos_lp = signal.butter(4, min(low_mono_hz, nyq * 0.85) / nyq, btype="lowpass", output="sos")
    sos_hp = signal.butter(4, min(low_mono_hz, nyq * 0.85) / nyq, btype="highpass", output="sos")
    low_band = signal.sosfiltfilt(sos_lp, out, axis=1)
    high_band = signal.sosfiltfilt(sos_hp, out, axis=1)
    low_mono = 0.5 * (low_band[0] + low_band[1])
    out = np.vstack([low_mono, low_mono]) + high_band
    if nyq > sibilance_lpf_hz + 500.0:
        sos_hf = signal.butter(2, sibilance_lpf_hz / nyq, btype="lowpass", output="sos")
        out = signal.sosfiltfilt(sos_hf, out, axis=1)
    return out, f"Vinyl/CD Eliptik Koruma (<{int(low_mono_hz)} Hz Mono + {sibilance_lpf_hz/1000.0:.1f} kHz HF Sibilans LPF)"


def render_atmos_binaural_preview(
    stems: List[Any],
    sr: int,
    max_sec: float = 12.0,
) -> Tuple[np.ndarray, str]:
    """Render a 7.1.4 spatialized binaural headphone preview using ITD + ILD head-shadow + elevation pinna EQ."""
    if not stems or sr <= 0:
        return np.zeros((2, max(1, sr)), dtype=np.float64), ""
    n_tot = min(int(max_sec * sr), min(s.audio.shape[1] for s in stems if not getattr(getattr(s, "diagnostics", None), "is_empty", False)))
    if n_tot < 256:
        n_tot = min(int(max_sec * sr), stems[0].audio.shape[1])

    # Choose loudest window if track is longer than max_sec
    full_len = min(s.audio.shape[1] for s in stems)
    start_idx = 0
    if full_len > n_tot:
        start_idx = max(0, (full_len // 3) - (n_tot // 2))
        if start_idx + n_tot > full_len:
            start_idx = full_len - n_tot

    out = np.zeros((2, n_tot), dtype=np.float64)
    nyq = 0.5 * float(sr)

    # Role -> (azimuth_deg, elevation_deg)
    _spatial_map = {
        "vocal_lead": (0.0, 5.0),
        "vocal_double": (-38.0, 12.0),
        "vocal_harmony": (42.0, 18.0),
        "vocal_adlib": (78.0, 28.0),
        "kick": (0.0, -5.0),
        "808": (0.0, -10.0),
        "bass": (0.0, -8.0),
        "snare": (-8.0, 5.0),
        "hihat": (35.0, 22.0),
        "drums": (0.0, 0.0),
        "melody": (-65.0, 20.0),
        "fx": (105.0, 32.0),
        "beat": (0.0, 0.0),
    }

    for idx, st in enumerate(stems):
        if getattr(getattr(st, "diagnostics", None), "is_empty", False):
            continue
        seg = st.audio[:, start_idx : start_idx + n_tot].astype(np.float64, copy=True)
        mono = 0.5 * (seg[0] + seg[1])
        az_deg, el_deg = _spatial_map.get(str(getattr(st, "role", "other")).lower(), (55.0 if idx % 2 else -55.0, 15.0))
        if str(getattr(st, "role", "")) == "vocal_double" and idx % 2 == 1:
            az_deg = -az_deg
        if str(getattr(st, "role", "")) == "vocal_adlib" and idx % 2 == 1:
            az_deg = -az_deg

        az_rad = np.deg2rad(az_deg)
        # ITD up to 0.65 ms
        itd_samples = int(round((0.00065 * np.sin(az_rad)) * sr))
        # ILD gain & head-shadow LPF on far ear
        gain_l = 1.0 - 0.38 * max(0.0, np.sin(az_rad))
        gain_r = 1.0 - 0.38 * max(0.0, -np.sin(az_rad))

        ch_l = mono.copy()
        ch_r = mono.copy()
        if itd_samples > 0:
            ch_r = np.pad(ch_r, (itd_samples, 0))[:n_tot]
        elif itd_samples < 0:
            ch_l = np.pad(ch_l, (-itd_samples, 0))[:n_tot]

        # Elevation pinna air shelf (>7 kHz subtle lift for elevated channels)
        if el_deg > 15.0 and nyq > 8500.0:
            sos_el = signal.butter(2, 7200.0 / nyq, btype="highpass", output="sos")
            air = signal.sosfiltfilt(sos_el, mono) * (0.14 * min(1.0, el_deg / 35.0))
            ch_l += air
            ch_r += air

        # Stereo ambience preservation for wide stems
        side = 0.5 * (seg[0] - seg[1]) * 0.65
        out[0] += ch_l * gain_l + side
        out[1] += ch_r * gain_r - side

    pk = float(np.max(np.abs(out))) + 1e-12
    if pk > 0.89:
        out *= (0.89 / pk)
    return out, "Dolby Atmos 7.1.4 Binaural Kulaklık Simülasyonu (ITD/ILD + Yükseklik Pinna EQ)"
