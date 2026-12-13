"""
Silent 3rd-Party VST3 / AU / CLAP / DLL Plugin Scanner & Mix Chain Augmentation.
Knows the purpose of every installed 3rd-party plugin and silently engages matching
plugins via Spotify Pedalboard (when available) only when internal DSP needs extra reinforcement.
"""
from __future__ import annotations

import json
import os
import platform
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CATALOG_PATH = os.path.join(_BASE_DIR, "models", "vst_catalog.json")

_PLUGIN_TAXONOMY: Dict[str, Tuple[str, ...]] = {
    "eq_surgical": ("pro-q", "proq", "fabfilter q", "tdr nova", "equilibrium", "kirchhoff", "soothe", "gullfoss", "smooth", "eq", "equalizer", "pultec", "api 550", "ssl e", "maag"),
    "compressor_opto": ("la-2a", "la2a", "cla-2a", "opto", "rvox", "tube-tech", "cl1b", "fairchild", "puigchild", "vari-mu"),
    "compressor_fet": ("1176", "cla-76", "fet", "distressor", "arousal", "pro-c", "proc", "ssl comp", "bus comp", "api 2500", "dbx"),
    "limiter_master": ("pro-l", "prol", "ozone", "maximizer", "l2", "l3", "invisible limiter", "limiter", "elevate", "fg-x"),
    "deesser": ("deess", "de-ess", "sibilance", "pro-ds", "spiff", "ds-1", "dyn-e"),
    "reverb_plate": ("valhalla", "vintageverb", "room", "plate", "pro-r", "lx480", "seventh heaven", "reverb", "verb", "h-reverb", "rverb", "altiverb"),
    "delay_throw": ("echoboy", "h-delay", "timeless", "delay", "echo", "repeater", "primaltap", "microshift", "doubler"),
    "saturator_tube": ("decapitator", "saturn", "black box", "hg-2", "j37", "kramer", "tape", "tube", "saturat", "radiator", "overdrive", "thermal", "culture vulture"),
    "pitch_tune": ("autotune", "auto-tune", "melodyne", "waves tune", "metatune", "little alterboy", "graillon", "pitch"),
    "denoiser_rx": ("rx ", "izotope rx", "clarity vx", "ns1", "brusfri", "dereverb", "denoise", "z-noise", "waves x-noise"),
    "stereo_imager": ("s1 ", "imager", "wider", "ozimager", "stereo", "mid-side", "m/s"),
    "bass_enhancer": ("rbass", "loair", "maxxbass", "sublab", "bark of dog", "bass"),
}


def classify_plugin_purpose(filename: str) -> str:
    raw_low = os.path.splitext(os.path.basename(filename))[0].lower()
    norm_low = raw_low.replace("_", " ").replace("-", " ")
    for cat, kws in _PLUGIN_TAXONOMY.items():
        if any(k in raw_low or k in norm_low for k in kws):
            return cat
    return "general_fx"


def default_vst_search_dirs() -> List[str]:
    sys_name = platform.system().lower()
    dirs: List[str] = []
    if "windows" in sys_name:
        dirs = [
            r"C:\Program Files\Common Files\VST3",
            r"C:\Program Files\VSTPlugins",
            r"C:\Program Files\Steinberg\VSTPlugins",
        ]
    elif "darwin" in sys_name:
        dirs = [
            "/Library/Audio/Plug-Ins/VST3",
            "/Library/Audio/Plug-Ins/Components",
            os.path.expanduser("~/Library/Audio/Plug-Ins/VST3"),
        ]
    else:
        dirs = [
            "/usr/lib/vst3",
            "/usr/local/lib/vst3",
            os.path.expanduser("~/.vst3"),
        ]
    return [d for d in dirs if os.path.isdir(d)]


def scan_vst_directory(custom_dir: Optional[str] = None) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(CATALOG_PATH), exist_ok=True)
    search_dirs: List[str] = []
    if custom_dir and custom_dir.strip() and os.path.isdir(custom_dir.strip()):
        search_dirs.append(custom_dir.strip())
    for d in default_vst_search_dirs():
        if d not in search_dirs:
            search_dirs.append(d)

    exts = (".vst3", ".component", ".clap", ".dll")
    found: List[Dict[str, Any]] = []
    seen_paths = set()

    for root_dir in search_dirs:
        for root, dirs, files in os.walk(root_dir):
            # .vst3 and .component on macOS/Windows can be bundle directories
            for d in list(dirs):
                if d.lower().endswith((".vst3", ".component")):
                    full = os.path.join(root, d)
                    if full not in seen_paths:
                        seen_paths.add(full)
                        found.append({
                            "name": os.path.splitext(d)[0],
                            "path": full,
                            "format": os.path.splitext(d)[1].lstrip(".").upper(),
                            "purpose": classify_plugin_purpose(d),
                        })
                    dirs.remove(d)
            for fn in files:
                if fn.lower().endswith(exts):
                    full = os.path.join(root, fn)
                    if full not in seen_paths:
                        seen_paths.add(full)
                        found.append({
                            "name": os.path.splitext(fn)[0],
                            "path": full,
                            "format": os.path.splitext(fn)[1].lstrip(".").upper(),
                            "purpose": classify_plugin_purpose(fn),
                        })

    payload = {
        "custom_dir": custom_dir or "",
        "scanned_dirs": search_dirs,
        "count": len(found),
        "plugins": found,
    }
    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def load_vst_catalog() -> Dict[str, Any]:
    if os.path.isfile(CATALOG_PATH):
        try:
            with open(CATALOG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"custom_dir": "", "scanned_dirs": [], "count": 0, "plugins": []}


def silently_augment_if_needed(
    audio: np.ndarray,
    sr: int,
    purpose: str,
    wet_mix: float = 0.45,
) -> np.ndarray:
    """
    Silently engages a matching 3rd-party VST3/AU plugin via pedalboard when installed
    and when internal DSP flags an extreme processing need. Fails silently back to
    original audio if pedalboard or plugin cannot load on the host OS.
    """
    cat = load_vst_catalog()
    plugins = [p for p in (cat.get("plugins") or []) if p.get("purpose") == purpose]
    if not plugins:
        return audio
    try:
        from pedalboard import load_plugin  # type: ignore
        plug_path = plugins[0]["path"]
        plugin = load_plugin(plug_path)
        x = audio.astype(np.float32)
        processed = plugin(x, sample_rate=float(sr))
        out = np.asarray(processed, dtype=np.float64)
        if out.shape == audio.shape and np.all(np.isfinite(out)):
            w = float(np.clip(wet_mix, 0.0, 1.0))
            return audio * (1.0 - w) + out * w
    except Exception:
        pass
    return audio
