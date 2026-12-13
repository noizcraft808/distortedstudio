"""
DAW Bridge Engine — Live DAW Detection, Ableton (.als) / FL Studio (.flp) / REAPER (.rpp)
Project Parsers, Watch-Folder Scanning, Pure-DSP Unlabeled Channel Classification,
Per-Channel Baked-FX Detection, and Bi-Directional VST3/AU IPC Telemetry/Commands.
"""

from __future__ import annotations

import gzip
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DAW_SIGNATURES: List[Dict[str, Any]] = [
    {
        "id": "fl_studio",
        "name": "FL Studio",
        "win_procs": ["fl64.exe", "fl.exe", "fl64 (scaled).exe"],
        "mac_procs": ["osxfl", "fl studio"],
        "default_dirs": [
            "~/Documents/Image-Line/FL Studio/Projects",
            "~/Documents/Image-Line/FL Studio/Audio/Recorded",
            "~/Documents/Image-Line/FL Studio/Audio/Rendered",
        ],
        "export_hint": "FL Studio: Beat Bus'a 'Distorted Bridge' takıp Play'e basabilir veya Split mixer tracks ile Köprü Klasörüne aktarabilirsin.",
    },
    {
        "id": "ableton",
        "name": "Ableton Live",
        "win_procs": ["ableton live"],
        "mac_procs": ["live"],
        "default_dirs": [
            "~/Documents/Ableton/User Library",
            "~/Music/Ableton",
        ],
        "export_hint": "Ableton Live: .als proje dosyasını seçebilir, 'Distorted Bridge' eklentisini takabilir veya All Individual Tracks dışa aktarabilirsin.",
    },
    {
        "id": "logic_pro",
        "name": "Logic Pro",
        "win_procs": [],
        "mac_procs": ["logic pro"],
        "default_dirs": [
            "~/Music/Logic",
        ],
        "export_hint": "Logic Pro: 'Distorted Bridge' AU eklentisini Beat Bus'a takıp Play'e bas veya All Tracks as Audio Files ile aktar.",
    },
    {
        "id": "reaper",
        "name": "REAPER",
        "win_procs": ["reaper.exe"],
        "mac_procs": ["reaper"],
        "default_dirs": [
            "~/Documents/REAPER Media",
        ],
        "export_hint": "REAPER: .rpp proje dosyasını seçebilir veya 'Distorted Bridge' eklentisini kanallara takıp canlı kontrol edebilirsin.",
    },
    {
        "id": "cubase",
        "name": "Cubase / Nuendo",
        "win_procs": ["cubase", "nuendo"],
        "mac_procs": ["cubase", "nuendo"],
        "default_dirs": [
            "~/Documents/Steinberg/Cubase/Projects",
        ],
        "export_hint": "Cubase: 'Distorted Bridge' VST3 eklentisini tak veya Channel Batch Export ile Köprü Klasörüne kaydet.",
    },
    {
        "id": "studio_one",
        "name": "Studio One",
        "win_procs": ["studio one.exe"],
        "mac_procs": ["studio one"],
        "default_dirs": [
            "~/Documents/Studio One/Songs",
        ],
        "export_hint": "Studio One: 'Distorted Bridge' VST3 eklentisini tak veya Song → Export Stems ile Köprü Klasörüne kaydet.",
    },
    {
        "id": "pro_tools",
        "name": "Pro Tools",
        "win_procs": ["protools.exe"],
        "mac_procs": ["pro tools"],
        "default_dirs": [
            "~/Documents/Pro Tools",
        ],
        "export_hint": "Pro Tools: Track → Commit / Bounce Selected Tracks → Köprü Klasörüne kaydet.",
    },
]

AUDIO_EXTS = {".wav", ".flac", ".aiff", ".aif", ".mp3"}
PROJECT_EXTS = {".rpp", ".als", ".flp"}


def get_default_bridge_dir(base_data_dir: Optional[str] = None) -> str:
    if base_data_dir:
        d = os.path.join(base_data_dir, "DAW_Bridge")
    else:
        d = os.path.join(os.path.expanduser("~"), "Documents", "DistortedStudio", "DAW_Bridge")
    os.makedirs(d, exist_ok=True)
    return d


def _list_running_process_names() -> List[str]:
    names: List[str] = []
    try:
        if sys.platform.startswith("win"):
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            out = subprocess.check_output(
                ["tasklist", "/FO", "CSV", "/NH"],
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                timeout=4,
            ).decode("utf-8", errors="ignore")
            for line in out.splitlines():
                line = line.strip()
                if line.startswith('"'):
                    proc = line.split('"', 2)[1].strip().lower()
                    if proc:
                        names.append(proc)
        else:
            out = subprocess.check_output(
                ["ps", "-axo", "comm"],
                stderr=subprocess.DEVNULL,
                timeout=4,
            ).decode("utf-8", errors="ignore")
            for line in out.splitlines():
                p = os.path.basename(line.strip()).lower()
                if p:
                    names.append(p)
    except Exception:
        pass
    return names


def detect_running_daws(base_data_dir: Optional[str] = None) -> Dict[str, Any]:
    procs = _list_running_process_names()
    bridge_dir = get_default_bridge_dir(base_data_dir)
    is_win = sys.platform.startswith("win")

    detected: List[Dict[str, Any]] = []
    for sig in DAW_SIGNATURES:
        targets = sig["win_procs"] if is_win else sig["mac_procs"]
        running = any(any(t in p for p in procs) for t in targets) if targets else False
        existing_dirs = []
        for raw_d in sig["default_dirs"]:
            exp = os.path.expanduser(raw_d)
            if os.path.isdir(exp):
                existing_dirs.append(exp)
        detected.append({
            "id": sig["id"],
            "name": sig["name"],
            "running": running,
            "project_dirs": existing_dirs,
            "export_hint": sig["export_hint"],
        })

    active = [d for d in detected if d["running"]]
    bridge_files = scan_bridge_folder(bridge_dir)
    return {
        "active_daws": active,
        "all_daws": detected,
        "bridge_dir": bridge_dir,
        "bridge_files": bridge_files,
    }


def scan_bridge_folder(folder_path: str) -> List[Dict[str, Any]]:
    if not folder_path or not os.path.isdir(folder_path):
        return []
    items: List[Dict[str, Any]] = []
    try:
        for fname in sorted(os.listdir(folder_path)):
            fpath = os.path.join(folder_path, fname)
            if not os.path.isfile(fpath):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext in AUDIO_EXTS or ext in PROJECT_EXTS:
                items.append({
                    "name": fname,
                    "path": fpath,
                    "ext": ext,
                    "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
                })
    except Exception:
        pass
    return items


def parse_reaper_rpp(rpp_path: str) -> List[Dict[str, Any]]:
    """Parse track names and WAV/FLAC source files from a REAPER .rpp project."""
    tracks: List[Dict[str, Any]] = []
    if not os.path.isfile(rpp_path):
        return tracks
    base_dir = os.path.dirname(os.path.abspath(rpp_path))
    try:
        with open(rpp_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return tracks

    cur_name = ""
    has_fx = False
    in_track = False
    for raw in lines:
        s = raw.strip()
        if s.startswith("<TRACK"):
            in_track = True
            cur_name = f"Track {len(tracks) + 1}"
            has_fx = False
        elif in_track and s.startswith("NAME "):
            m = re.match(r'^NAME\s+"?(.*?)"?$', s)
            if m and m.group(1).strip():
                cur_name = m.group(1).strip()
        elif in_track and s.startswith("<FXCHAIN"):
            has_fx = True
        elif in_track and s.startswith("FILE "):
            m = re.match(r'^FILE\s+"?(.*?)"?$', s)
            if m:
                fp = m.group(1).strip()
                if not os.path.isabs(fp):
                    fp = os.path.normpath(os.path.join(base_dir, fp))
                if os.path.isfile(fp) and os.path.splitext(fp)[1].lower() in AUDIO_EXTS:
                    tracks.append({"name": cur_name, "path": fp, "has_fx": has_fx})
    return tracks


def parse_ableton_als(als_path: str) -> Dict[str, Any]:
    """Parse Ableton Live .als (gzip XML) for BPM, track names, FX devices, and audio sample paths."""
    result: Dict[str, Any] = {"bpm": None, "tracks": [], "audio_files": []}
    if not os.path.isfile(als_path):
        return result
    base_dir = os.path.dirname(os.path.abspath(als_path))
    try:
        with gzip.open(als_path, "rb") as gf:
            xml_bytes = gf.read()
    except OSError:
        try:
            with open(als_path, "rb") as rf:
                xml_bytes = rf.read()
        except Exception:
            return result
    except Exception:
        return result

    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return result

    tempo_el = root.find(".//MasterTrack//Tempo/Manual")
    if tempo_el is not None and tempo_el.attrib.get("Value"):
        try:
            result["bpm"] = round(float(tempo_el.attrib["Value"]), 2)
        except Exception:
            pass

    for tr_tag in ("AudioTrack", "MidiTrack", "GroupTrack", "ReturnTrack"):
        for tr in root.findall(f".//{tr_tag}"):
            name_el = tr.find("./Name/EffectiveName")
            if name_el is None:
                name_el = tr.find("./Name/UserName")
            tname = name_el.attrib.get("Value", "").strip() if name_el is not None else tr_tag
            devices = tr.findall(".//DeviceChain/DeviceChain/Devices/*")
            has_fx = len(devices) > 0
            refs: List[str] = []
            for fref in tr.findall(".//SampleRef/FileRef"):
                rel_el = fref.find("./RelativePath")
                path_el = fref.find("./Path")
                cand = ""
                if path_el is not None and path_el.attrib.get("Value"):
                    cand = path_el.attrib["Value"]
                if (not cand or not os.path.isfile(cand)) and rel_el is not None and rel_el.attrib.get("Value"):
                    cand = os.path.normpath(os.path.join(base_dir, rel_el.attrib["Value"]))
                if cand and os.path.isfile(cand) and os.path.splitext(cand)[1].lower() in AUDIO_EXTS:
                    refs.append(cand)
                    result["audio_files"].append({"name": tname or os.path.splitext(os.path.basename(cand))[0], "path": cand, "has_fx": has_fx})
            result["tracks"].append({"name": tname, "type": tr_tag, "has_fx": has_fx, "device_count": len(devices), "files": refs})
    return result


def parse_fl_studio_flp(flp_path: str) -> Dict[str, Any]:
    """Parse FL Studio .flp binary event stream for BPM, channel names, and mixer track names."""
    result: Dict[str, Any] = {"bpm": None, "channels": [], "mixer_tracks": []}
    if not os.path.isfile(flp_path):
        return result
    try:
        data = open(flp_path, "rb").read()
    except Exception:
        return result
    if not data.startswith(b"FLhd"):
        return result

    dt_idx = data.find(b"FLdt")
    if dt_idx < 0 or dt_idx + 8 > len(data):
        return result
    dt_len = struct.unpack_from("<I", data, dt_idx + 4)[0]
    pos = dt_idx + 8
    end = min(len(data), pos + dt_len)

    def _read_varint(buf: bytes, offset: int) -> Tuple[int, int]:
        val = 0
        shift = 0
        while offset < len(buf):
            b = buf[offset]
            offset += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        return val, offset

    while pos < end:
        ev_id = data[pos]
        pos += 1
        if ev_id < 64:
            if pos >= end:
                break
            val = data[pos]
            pos += 1
        elif ev_id < 128:
            if pos + 2 > end:
                break
            val = struct.unpack_from("<H", data, pos)[0]
            pos += 2
        elif ev_id < 192:
            if pos + 4 > end:
                break
            val = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            if ev_id == 156:  # FL Studio Tempo (milli-BPM)
                bpm = val / 1000.0
                if 30.0 <= bpm <= 300.0:
                    result["bpm"] = round(bpm, 2)
        else:
            slen, pos = _read_varint(data, pos)
            if pos + slen > end:
                break
            raw_s = data[pos:pos + slen]
            pos += slen
            txt = ""
            try:
                if b"\x00" in raw_s:
                    txt = raw_s.decode("utf-16-le", errors="ignore").rstrip("\x00").strip()
                else:
                    txt = raw_s.decode("utf-8", errors="ignore").rstrip("\x00").strip()
            except Exception:
                txt = ""
            if txt:
                if ev_id in (192, 203):  # Channel / Generator name
                    result["channels"].append(txt)
                elif ev_id == 199:  # Mixer insert track name
                    result["mixer_tracks"].append(txt)
    return result


def open_folder_in_os(folder_path: str) -> bool:
    if not folder_path or not os.path.isdir(folder_path):
        return False
    try:
        if sys.platform.startswith("win"):
            os.startfile(folder_path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder_path])
        else:
            subprocess.Popen(["xdg-open", folder_path])
        return True
    except Exception:
        return False


def analyze_channel_baked_fx(audio: np.ndarray, sr: int) -> Dict[str, Any]:
    """Per-channel check for baked-in reverb/compression/limiting."""
    try:
        from .mix_refinements_v6 import detect_baked_fx
        return detect_baked_fx(audio, sr)
    except Exception:
        return {"has_baked_reverb": False, "has_baked_compression": False, "preserve_recommended": False}


def classify_stem_by_dsp(audio: np.ndarray, sr: int) -> Tuple[str, float, str]:
    """
    Pure DSP spectral + transient + formant classifier for unnamed DAW tracks
    (e.g., 'Track 1', 'Insert 4', 'Audio 02').
    Returns (role, confidence, reason).
    """
    if audio.size == 0:
        return "melody", 0.5, "Boş sinyal; varsayılan melody sınıfı."

    mono = np.mean(audio, axis=0) if audio.ndim == 2 else audio
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    peak = float(np.max(np.abs(mono)) + 1e-12)
    crest_db = 20.0 * np.log10(peak / rms)

    win_len = min(len(mono), sr * 4)
    if len(mono) > win_len:
        hop = max(1, sr // 2)
        best_i = 0
        best_e = -1.0
        for i in range(0, len(mono) - win_len + 1, hop):
            e = float(np.mean(mono[i:i + win_len] ** 2))
            if e > best_e:
                best_e = e
                best_i = i
        seg = mono[best_i:best_i + win_len]
    else:
        seg = mono

    n_fft = min(65536, max(2048, 1 << (len(seg) - 1).bit_length()))
    spec = np.abs(np.fft.rfft(seg[:n_fft] * np.hanning(min(len(seg), n_fft)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    total_e = float(np.sum(spec) + 1e-12)

    def band_ratio(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs < f_hi)
        return float(np.sum(spec[m]) / total_e)

    sub_e = band_ratio(20.0, 85.0)
    low_e = band_ratio(85.0, 220.0)
    mid_e = band_ratio(220.0, 1800.0)
    pres_e = band_ratio(1800.0, 5500.0)
    air_e = band_ratio(5500.0, 18000.0)

    frame = max(1, int(0.015 * sr))
    n_frames = len(seg) // frame
    if n_frames >= 8:
        env = np.sqrt(np.mean(seg[:n_frames * frame].reshape(n_frames, frame) ** 2, axis=1) + 1e-12)
        env_diff = np.maximum(0.0, np.diff(env))
        transient_rate = float(np.mean(env_diff > (np.mean(env) * 0.45)))
    else:
        transient_rate = 0.0

    if air_e > 0.34 and (sub_e + low_e) < 0.12:
        return "hat", 0.87, "Yüksek frekans (>5.5kHz) yoğunluğu ve keskin transient ile Hi-Hat/Zil algılandı."
    if (sub_e + low_e) > 0.58:
        if crest_db > 13.5 and transient_rate > 0.05:
            return "kick", 0.88, "Sub/Low enerji + yüksek transient tepe faktörü ile Kick algılandı."
        return "808", 0.89, "Uzayan sub-bas (<85Hz) enerjisi ile 808/Sub Bass algılandı."
    if crest_db > 14.0 and (pres_e + air_e) > 0.28 and mid_e > 0.18:
        return "snare", 0.84, "Orta-üst transient vurumu ve yüksek crest faktörü ile Snare/Clap algılandı."
    if (mid_e + pres_e) > 0.62 and crest_db < 13.0 and transient_rate > 0.03:
        return "vocal_lead", 0.78, "Vokal formant bandı (220Hz–5.5kHz) yoğunluğu ile Lead Vokal algılandı."
    if crest_db < 9.5 and transient_rate < 0.03:
        return "pad", 0.80, "Yumuşak zarf ve düşük transient oranı ile Pad/Atmosfer algılandı."
    return "melody", 0.76, "Spektral dengeye göre Enstrüman/Melodi sınıfına atandı."
