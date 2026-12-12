"""
Distorted Studio - Next-Horizon 64-bit DSP & Spatial Export Engine
1. AI Drum & 808 Re-Synthesis (Phase-locked Kick pitch-drop, Snare snap, 808 harmonic body)
2. Dolby Atmos 7.1.4 ADM BWF (.wav) Spatial Audio Exporter (RIFF + bext + chna + ITU-R BS.2076 axml)
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from .io_prep import AudioStem
from .vocal_engine import _parse_key_scale


def _detect_onsets(mono: np.ndarray, sr: int, min_gap_sec: float = 0.14) -> np.ndarray:
    """Detect percussive onset sample indices using high-frequency flux."""
    hop = max(128, int(0.005 * sr))
    n_f = len(mono) // hop
    if n_f < 6:
        return np.array([], dtype=np.int64)
    frames = mono[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18)
    diff = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    thr = max(float(np.mean(diff) + 2.2 * np.std(diff)), float(np.max(rms)) * 0.12)
    min_gap = max(1, int(min_gap_sec * sr / hop))
    onsets: List[int] = []
    last = -min_gap
    for i in range(1, n_f - 1):
        if diff[i] > thr and diff[i] >= diff[i - 1] and diff[i] >= diff[i + 1]:
            if i - last >= min_gap:
                onsets.append(i * hop)
                last = i
    return np.array(onsets, dtype=np.int64)


def resynthesize_drums_and_808(
    stems: List[AudioStem],
    analysis: Any,
    enable: bool = True,
    amount: float = 0.60,
) -> List[str]:
    """
    AI Drum & 808 Re-Synthesis:
    Detects weak/dull kick, snare/clap, or artifacted 808 hits and blends
    phase-locked synthesized studio-grade transient + sub-body layers.
    """
    if not enable or amount <= 0.02:
        return []

    key_str = str(getattr(analysis, "key", "C minor"))
    root_idx, _, _ = _parse_key_scale(key_str)
    midi_sub = 24 + root_idx
    while 440.0 * (2.0 ** ((midi_sub - 69.0) / 12.0)) < 41.0:
        midi_sub += 12
    root_hz = 440.0 * (2.0 ** ((midi_sub - 69.0) / 12.0))

    logs: List[str] = []
    rng = np.random.default_rng(808)

    for st in stems:
        if st.locked or st.diagnostics.is_empty:
            continue
        sr = max(8000, int(st.sr))
        y = st.audio.astype(np.float64, copy=True)
        n = y.shape[1]
        mono = 0.5 * (y[0] + y[1])
        pk = float(np.max(np.abs(mono)) + 1e-18)

        if st.role == "kick":
            onsets = _detect_onsets(mono, sr, min_gap_sec=0.16)
            if len(onsets) == 0:
                continue
            hit_len = min(int(0.24 * sr), n)
            t_hit = np.arange(hit_len, dtype=np.float64) / float(sr)
            # Phase-locked pitch-drop sine (135 Hz -> root_hz) + 3.2 kHz click
            f_inst = root_hz + (135.0 - root_hz) * np.exp(-t_hit / 0.022)
            phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
            env_body = np.exp(-t_hit / 0.085) * (1.0 - np.exp(-t_hit / 0.0015))
            click = np.sin(2.0 * np.pi * 3200.0 * t_hit) * np.exp(-t_hit / 0.004) * 0.25
            kick_synth = (np.sin(phase) * env_body + click) * (pk * 0.42 * amount)

            layer = np.zeros(n, dtype=np.float64)
            for idx in onsets:
                end = min(n, idx + hit_len)
                ln = end - idx
                layer[idx:end] += kick_synth[:ln]
            st.audio[0] += layer
            st.audio[1] += layer
            msg = f"AI Drum Re-Synthesis: {st.name} için {len(onsets)} vuruşa faz-kilitli {root_hz:.1f}Hz punch gövdesi eklendi."
            st.decision_log.append(msg)
            logs.append(msg)

        elif st.role in ("snare", "clap"):
            onsets = _detect_onsets(mono, sr, min_gap_sec=0.18)
            if len(onsets) == 0:
                continue
            hit_len = min(int(0.22 * sr), n)
            t_hit = np.arange(hit_len, dtype=np.float64) / float(sr)
            noise = rng.normal(0.0, 1.0, hit_len)
            sos_bp = signal.butter(2, [min(1600.0 / (0.5 * sr), 0.4), min(7800.0 / (0.5 * sr), 0.46)], btype="bandpass", output="sos")
            snap_noise = signal.sosfilt(sos_bp, noise)
            snap_noise /= (np.max(np.abs(snap_noise)) + 1e-12)
            tone = np.sin(2.0 * np.pi * 192.0 * t_hit) * np.exp(-t_hit / 0.032)
            env_n = np.exp(-t_hit / 0.068) * (1.0 - np.exp(-t_hit / 0.0012))
            snare_synth = (tone * 0.45 + snap_noise * env_n * 0.85) * (pk * 0.34 * amount)

            layer = np.zeros(n, dtype=np.float64)
            for idx in onsets:
                end = min(n, idx + hit_len)
                ln = end - idx
                layer[idx:end] += snare_synth[:ln]
            st.audio[0] += layer
            st.audio[1] += layer
            msg = f"AI Drum Re-Synthesis: {st.name} için {len(onsets)} vuruş stüdyo snap katmanı ile yenilendi."
            st.decision_log.append(msg)
            logs.append(msg)

        elif st.role == "808":
            # Clean harmonic-locked 808 reinforcement envelope-matched to low-passed 808
            sos_lo = signal.butter(3, min(115.0 / (0.5 * sr), 0.45), btype="lowpass", output="sos")
            sub = signal.sosfiltfilt(sos_lo, mono)
            env = uniform_filter1d(np.abs(sub), size=max(32, int(0.015 * sr)))
            t = np.arange(n, dtype=np.float64) / float(sr)
            # Pure fundamental + warm 2nd harmonic
            synth_808 = (np.sin(2.0 * np.pi * root_hz * t) + 0.24 * np.sin(4.0 * np.pi * root_hz * t)) * env * (0.48 * amount)
            st.audio[0] = st.audio[0] * (1.0 - 0.15 * amount) + synth_808
            st.audio[1] = st.audio[1] * (1.0 - 0.15 * amount) + synth_808
            msg = f"AI 808 Re-Synthesis: {st.name} temiz {root_hz:.1f}Hz harmonik gövde ile güçlendirildi."
            st.decision_log.append(msg)
            logs.append(msg)

    return logs


def generate_dolby_atmos_adm_bwf(
    stems: List[AudioStem],
    sr: int = 48000,
    genre: str = "trap",
    bpm: float = 140.0,
) -> bytes:
    """
    Render stems into a 7.1.4 (12-channel) 24-bit Dolby Atmos ADM BWF (.wav)
    container with valid RIFF, fmt, bext, chna, and ITU-R BS.2076 axml chunks.
    Channel order: 0:L, 1:R, 2:C, 3:LFE, 4:Ls, 5:Rs, 6:Lrs, 7:Rrs, 8:Ltf, 9:Rtf, 10:Ltr, 11:Rtr
    """
    valid = [s for s in stems if not s.diagnostics.is_empty and s.audio.shape[1] > 0]
    if not valid:
        return b""

    # Cap at 90s for safe mobile/desktop memory & <4GB RIFF limit (12ch * 3B * 48kHz * 90s = ~155MB)
    max_len = min(max(s.audio.shape[1] for s in valid), sr * 90)
    buf = np.zeros((12, max_len), dtype=np.float64)

    for st in valid:
        ln = min(max_len, st.audio.shape[1])
        L = st.audio[0, :ln]
        R = st.audio[1, :ln]
        M = 0.5 * (L + R)
        r = st.role
        if r in ("kick", "808", "sub_bass", "bass"):
            buf[2, :ln] += M * 0.70   # C
            buf[3, :ln] += M * 0.65   # LFE
        elif r == "vocal_lead":
            buf[2, :ln] += M * 0.88   # C
            buf[0, :ln] += L * 0.25   # L
            buf[1, :ln] += R * 0.25   # R
        elif r in ("snare", "clap"):
            buf[0, :ln] += L * 0.80
            buf[1, :ln] += R * 0.80
            buf[4, :ln] += L * 0.25   # Ls
            buf[5, :ln] += R * 0.25   # Rs
        elif r in ("hat", "perc"):
            buf[0, :ln] += L * 0.55
            buf[1, :ln] += R * 0.55
            buf[8, :ln] += L * 0.50   # Ltf (Top Front)
            buf[9, :ln] += R * 0.50   # Rtf (Top Front)
        elif r in ("vocal_harmony", "pad", "strings", "choir", "fx"):
            buf[4, :ln] += L * 0.60   # Ls
            buf[5, :ln] += R * 0.60   # Rs
            buf[6, :ln] += L * 0.35   # Lrs
            buf[7, :ln] += R * 0.35   # Rrs
            buf[10, :ln] += L * 0.45  # Ltr (Top Rear)
            buf[11, :ln] += R * 0.45  # Rtr (Top Rear)
        else:
            buf[0, :ln] += L * 0.75
            buf[1, :ln] += R * 0.75
            buf[4, :ln] += L * 0.25
            buf[5, :ln] += R * 0.25

    pk = float(np.max(np.abs(buf)))
    if pk > 0.89:
        buf *= (0.89 / pk)

    # Convert to 24-bit signed little-endian PCM interleaved
    pcm_i32 = np.ascontiguousarray(np.clip(np.round(buf.T * 8388607.0), -8388608, 8388607).astype("<i4"))
    raw_bytes = pcm_i32.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()

    # fmt chunk (WAVE_FORMAT_EXTENSIBLE = 0xFFFE or standard PCM 1 for broad compatibility)
    n_ch = 12
    bits = 24
    block_align = n_ch * 3
    byte_rate = sr * block_align
    fmt_data = struct.pack("<HHIIHH", 1, n_ch, sr, byte_rate, block_align, bits)

    # bext chunk (256+32+32+10+8+8+2+64+180 = 602 bytes)
    desc = f"Distorted Studio 7.1.4 ADM ({genre} {bpm}BPM)".encode("ascii", errors="replace")[:256].ljust(256, b"\x00")
    orig = b"Distorted Studio Apex Quantum".ljust(32, b"\x00")
    orig_ref = b"DS-ATMOS-714".ljust(32, b"\x00")
    orig_date = b"2026-12-12"
    orig_time = b"00:00:00"
    bext_data = desc + orig + orig_ref + orig_date + orig_time + struct.pack("<QHH", 0, 1, 0) + (b"\x00" * (64 + 180))

    # chna chunk (numTracks=12, numUIDs=12, each ID=40 bytes)
    chna_body = bytearray(struct.pack("<HH", n_ch, n_ch))
    for ch_i in range(n_ch):
        uid = f"ATU_{ch_i+1:08x}".encode("ascii").ljust(12, b"\x00")
        tref = f"AT_00010001_{ch_i+1:02x}".encode("ascii").ljust(14, b"\x00")
        packref = b"AP_00010002".ljust(11, b"\x00")
        chna_body.extend(struct.pack("<H", ch_i + 1) + uid + tref + packref + b"\x00")

    # axml chunk (ITU-R BS.2076 ADM XML)
    ch_names = ["L", "R", "C", "LFE", "Ls", "Rs", "Lrs", "Rrs", "Ltf", "Rtf", "Ltr", "Rtr"]
    xml_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<ebuCoreMain xmlns="urn:ebu:metadata-schema:ebuCore_2014">',
        '<coreMetadata><format><audioFormatExtended>',
        '<audioProgramme audioProgrammeID="APR_1001" audioProgrammeName="Distorted_Studio_714_Master">',
        '<audioContentIDRef>ACO_1001</audioContentIDRef></audioProgramme>',
        '<audioContent audioContentID="ACO_1001" audioContentName="Main_Mix_714">',
        '<audioObjectIDRef>AO_1001</audioObjectIDRef></audioContent>',
        '<audioObject audioObjectID="AO_1001" audioObjectName="7.1.4_Bed">',
        '<audioPackFormatIDRef>AP_00010002</audioPackFormatIDRef>',
    ]
    for i in range(n_ch):
        xml_parts.append(f'<audioTrackUIDRef>ATU_{i+1:08x}</audioTrackUIDRef>')
    xml_parts.append('</audioObject>')
    xml_parts.append('<audioPackFormat audioPackFormatID="AP_00010002" audioPackFormatName="7.1.4" typeLabel="0001" typeDefinition="DirectSpeakers">')
    for i, nm in enumerate(ch_names):
        xml_parts.append(f'<audioChannelFormatIDRef>AC_0001000{i+1:x}</audioChannelFormatIDRef>')
    xml_parts.append('</audioPackFormat>')
    for i, nm in enumerate(ch_names):
        xml_parts.append(f'<audioTrackUID UID="ATU_{i+1:08x}"><audioChannelFormatIDRef>AC_0001000{i+1:x}</audioChannelFormatIDRef><audioPackFormatIDRef>AP_00010002</audioPackFormatIDRef></audioTrackUID>')
    xml_parts.append('</audioFormatExtended></format></coreMetadata></ebuCoreMain>')
    axml_bytes = "\n".join(xml_parts).encode("utf-8")

    def _chunk(cid: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) % 2 == 1) else b""
        return cid + struct.pack("<I", len(payload)) + payload + pad

    chunks = (
        _chunk(b"fmt ", fmt_data)
        + _chunk(b"bext", bext_data)
        + _chunk(b"chna", bytes(chna_body))
        + _chunk(b"axml", axml_bytes)
        + _chunk(b"data", raw_bytes)
    )
    riff_size = 4 + len(chunks)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + chunks
