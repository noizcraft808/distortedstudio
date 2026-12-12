"""
1. Giriş ve Analiz Katmanı - Dosya Hazırlığı (64-bit Float İç İşlem)
- Örnekleme hızı & bit derinliği tespiti, kaliteli SRC (polyphase)
- Stem'ler arası başlangıç ofseti ve gecikme hizalaması
- Sahte stereo, ters polarite, DC offset, girişte clipping ve zaten limiter'dan geçmiş stem tespiti
- Boş kanal tespiti ve klip kenarlarında mikro fade (klik/pop temizliği)
"""

from __future__ import annotations

import math
import os
import subprocess
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal


TARGET_SR = 48000


@dataclass
class StemDiagnostics:
    original_sr: int = TARGET_SR
    original_bit_depth: int = 24
    duration_sec: float = 0.0
    is_empty: bool = False
    is_fake_stereo: bool = False
    inverted_polarity: bool = False
    dc_offset_l: float = 0.0
    dc_offset_r: float = 0.0
    input_clipped_samples: int = 0
    is_pre_limited: bool = False
    crest_factor_db: float = 12.0
    start_offset_ms: float = 0.0


@dataclass
class AudioStem:
    name: str
    filename: str
    audio: np.ndarray  # shape: (2, N), dtype: np.float64
    sr: int = TARGET_SR
    role: str = "unknown"
    locked: bool = False
    diagnostics: StemDiagnostics = field(default_factory=StemDiagnostics)
    decision_log: List[str] = field(default_factory=list)


def _probe_audio_ffmpeg(path: str) -> Tuple[int, int]:
    """Detect sample rate and bit depth using ffprobe or wave."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        try:
            with wave.open(path, "rb") as wf:
                return wf.getframerate(), wf.getsampwidth() * 8
        except Exception:
            pass
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,bits_per_raw_sample,bits_per_sample",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip().splitlines()
        sr = int(out[0]) if len(out) > 0 and out[0].isdigit() else TARGET_SR
        bd = 24
        for val in out[1:]:
            if val.isdigit() and int(val) > 0:
                bd = int(val)
                break
        return sr, bd
    except Exception:
        return TARGET_SR, 24


def load_audio_64bit(path: str, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int, int, int]:
    """
    Loads WAV or FLAC into 64-bit float stereo array shape (2, N).
    Uses wave for standard PCM WAV or ffmpeg for 24-bit/32-bit/FLAC, then high-quality polyphase SRC.
    """
    orig_sr, orig_bd = _probe_audio_ffmpeg(path)
    ext = os.path.splitext(path)[1].lower()
    audio: Optional[np.ndarray] = None

    if ext == ".wav":
        try:
            with wave.open(path, "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                if sw == 2:
                    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
                elif sw == 4:
                    data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
                elif sw == 3:
                    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                    s = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
                    s = np.where(s & 0x800000, s - 0x1000000, s)
                    data = s.astype(np.float64) / 8388608.0
                else:
                    data = None
                if data is not None:
                    data = data.reshape(-1, ch).T
                    if ch == 1:
                        data = np.vstack([data, data])
                    elif ch > 2:
                        data = data[:2]
                    audio = data
                    orig_sr = sr
                    orig_bd = sw * 8
        except Exception:
            audio = None

    if audio is None:
        # Decode via ffmpeg directly to 64-bit float (f64le) stereo PCM
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            path,
            "-ac",
            "2",
            "-ar",
            str(orig_sr),
            "-f",
            "f64le",
            "pipe:1",
        ]
        raw = subprocess.check_output(cmd)
        data = np.frombuffer(raw, dtype=np.float64).reshape(-1, 2).T.copy()
        audio = data

    if orig_sr != target_sr and audio.shape[1] > 0:
        g = math.gcd(target_sr, orig_sr)
        up = target_sr // g
        down = orig_sr // g
        left = signal.resample_poly(audio[0], up, down)
        right = signal.resample_poly(audio[1], up, down)
        audio = np.vstack([left, right]).astype(np.float64)

    return audio.astype(np.float64), target_sr, orig_sr, orig_bd


def save_wav(
    path: str,
    audio: np.ndarray,
    sr: int = TARGET_SR,
    bit_depth: int = 24,
    noise_shaped_dither: bool = True,
) -> None:
    """
    Save 64-bit float stereo audio (2, N) to 24-bit or 16-bit WAV.
    16-bit export applies TPDF + simple 1st-order noise-shaped dithering.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    interleaved = clipped.T  # (N, 2)

    if bit_depth == 16:
        scale = 32767.0
        scaled = interleaved * scale
        if noise_shaped_dither:
            # TPDF dither + 1st-order error feedback noise shaping
            rng = np.random.default_rng(42)
            tpdf = (rng.uniform(-0.5, 0.5, scaled.shape) + rng.uniform(-0.5, 0.5, scaled.shape))
            out_i16 = np.zeros_like(scaled, dtype=np.int16)
            err = np.zeros(2, dtype=np.float64)
            for i in range(scaled.shape[0]):
                val = scaled[i] + tpdf[i] - 0.5 * err
                q = np.clip(np.round(val), -32768, 32767)
                err = q - val
                out_i16[i] = q.astype(np.int16)
        else:
            out_i16 = np.clip(np.round(scaled), -32768, 32767).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(out_i16.tobytes())
    else:
        # 24-bit PCM WAV
        scale = 8388607.0
        ints = np.clip(np.round(interleaved * scale), -8388608, 8388607).astype(np.int32)
        flat = ints.reshape(-1)
        b0 = (flat & 0xFF).astype(np.uint8)
        b1 = ((flat >> 8) & 0xFF).astype(np.uint8)
        b2 = ((flat >> 16) & 0xFF).astype(np.uint8)
        packed = np.column_stack([b0, b1, b2]).tobytes()
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(3)
            wf.setframerate(sr)
            wf.writeframes(packed)


def apply_micro_fades(audio: np.ndarray, sr: int, fade_ms: float = 4.0) -> np.ndarray:
    """Apply raised-cosine micro fades at clip edges (and active region edges) to prevent clicks/pops."""
    n_fade = min(int(sr * fade_ms / 1000.0), audio.shape[1] // 4)
    if n_fade <= 1:
        return audio
    out = audio.copy()
    t = np.linspace(0.0, np.pi, n_fade, dtype=np.float64)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 0.5 * (1.0 + np.cos(t))
    out[:, :n_fade] *= fade_in
    out[:, -n_fade:] *= fade_out
    return out


def remove_dc_offset(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, float, float]:
    """Remove DC offset via mean subtraction and 10 Hz 2nd-order Butterworth HPF."""
    dc_l = float(np.mean(audio[0]))
    dc_r = float(np.mean(audio[1]))
    centered = audio - np.array([[dc_l], [dc_r]], dtype=np.float64)
    sos = signal.butter(2, 10.0, btype="highpass", fs=sr, output="sos")
    cleaned = np.vstack([
        signal.sosfiltfilt(sos, centered[0]),
        signal.sosfiltfilt(sos, centered[1]),
    ])
    return cleaned, dc_l, dc_r


def inspect_stem_health(audio: np.ndarray, sr: int) -> StemDiagnostics:
    """Detect empty channel, fake stereo, inverted polarity, clipping, and pre-limited dynamics."""
    diag = StemDiagnostics(duration_sec=audio.shape[1] / float(sr))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0

    if peak < 1e-6 or rms < 1e-6:
        diag.is_empty = True
        return diag

    diag.crest_factor_db = float(20.0 * np.log10(max(peak, 1e-12) / max(rms, 1e-12)))
    diag.input_clipped_samples = int(np.sum(np.abs(audio) >= 0.998))

    # Pre-limited stem check: low crest factor & dense near-peak ceiling
    near_peak_ratio = float(np.mean(np.abs(audio) >= 0.92 * peak))
    if diag.crest_factor_db < 6.5 and near_peak_ratio > 0.015:
        diag.is_pre_limited = True

    # Fake stereo & polarity check
    l, r = audio[0], audio[1]
    denom = np.sqrt(np.sum(l ** 2) * np.sum(r ** 2)) + 1e-15
    corr = float(np.sum(l * r) / denom)
    side_rms = float(np.sqrt(np.mean((0.5 * (l - r)) ** 2)))
    mid_rms = float(np.sqrt(np.mean((0.5 * (l + r)) ** 2)))

    if corr < -0.7:
        diag.inverted_polarity = True
    if abs(corr) > 0.9985 or (mid_rms > 1e-6 and side_rms / mid_rms < 1e-3):
        diag.is_fake_stereo = True

    return diag


def align_stem_offsets(stems: List[AudioStem], max_shift_ms: float = 15.0) -> None:
    """
    Detect and align micro start-offset / latency between rhythmic stems if an unintended
    constant DAW bounce offset exists (keeps intentional swing/groove intact).
    """
    if len(stems) < 2:
        return
    sr = stems[0].sr
    # Find earliest significant transient in each stem
    onsets_ms: List[Optional[float]] = []
    for st in stems:
        if st.diagnostics.is_empty:
            onsets_ms.append(None)
            continue
        mono = 0.5 * (st.audio[0] + st.audio[1])
        peak = np.max(np.abs(mono))
        idx = np.argmax(np.abs(mono) > 0.05 * peak)
        onsets_ms.append(idx * 1000.0 / sr)

    valid = [o for o in onsets_ms if o is not None]
    if not valid:
        return
    min_onset = min(valid)
    max_samples = int(max_shift_ms * sr / 1000.0)

    for st, onset in zip(stems, onsets_ms):
        if onset is None:
            continue
        # Only correct small sub-15ms DAW latency offsets if stem starts with silence
        delta_ms = onset - min_onset
        if 0.5 < delta_ms <= max_shift_ms:
            shift = min(int(round(delta_ms * sr / 1000.0)), max_samples)
            if shift > 0 and np.max(np.abs(st.audio[:, :shift])) < 1e-4:
                st.audio = np.pad(st.audio[:, shift:], ((0, 0), (0, shift)), mode="constant")
                st.diagnostics.start_offset_ms = delta_ms
                st.decision_log.append(f"Başlangıç gecikme ofseti ({delta_ms:.2f} ms) hizalandı.")


def prepare_stems(stems: List[AudioStem]) -> List[AudioStem]:
    """Run full Phase 1 file preparation on all stems in 64-bit float."""
    max_len = max((s.audio.shape[1] for s in stems), default=0)
    prepared: List[AudioStem] = []

    for st in stems:
        # Pad to uniform length
        if st.audio.shape[1] < max_len:
            st.audio = np.pad(st.audio, ((0, 0), (0, max_len - st.audio.shape[1])), mode="constant")

        diag = inspect_stem_health(st.audio, st.sr)
        diag.original_sr = st.diagnostics.original_sr
        diag.original_bit_depth = st.diagnostics.original_bit_depth
        st.diagnostics = diag

        if diag.is_empty:
            st.decision_log.append("Boş kanal tespit edildi; işleme dışı bırakıldı.")
            prepared.append(st)
            continue

        cleaned, dc_l, dc_r = remove_dc_offset(st.audio, st.sr)
        diag.dc_offset_l = dc_l
        diag.dc_offset_r = dc_r
        if abs(dc_l) > 1e-4 or abs(dc_r) > 1e-4:
            st.decision_log.append(f"DC offset temizlendi (L:{dc_l:.4f}, R:{dc_r:.4f}).")

        if diag.inverted_polarity:
            cleaned[1] *= -1.0
            st.decision_log.append("Sağ kanalda ters polarite tespit edildi ve düzeltildi.")

        if diag.input_clipped_samples > 0:
            # Soft-clip recovery headroom trim (-1.5 dB)
            cleaned *= 10 ** (-1.5 / 20.0)
            st.decision_log.append(
                f"Girişte {diag.input_clipped_samples} clipped örnek tespit edildi; -1.5 dB headroom açıldı."
            )

        if diag.is_pre_limited:
            st.decision_log.append(
                f"Zaten limiter'dan geçmiş stem tespit edildi (Crest: {diag.crest_factor_db:.1f} dB); dinamik işlem yumuşatıldı."
            )

        if diag.is_fake_stereo:
            st.decision_log.append("Sahte stereo tespit edildi; sahne aşamasında ekstra genişletme işaretlendi.")

        st.audio = apply_micro_fades(cleaned, st.sr, fade_ms=4.0)
        prepared.append(st)

    align_stem_offsets(prepared)
    return prepared
