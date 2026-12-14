"""
Distorted Studio - Standalone Desktop Program Launcher (Windows / macOS / Linux)
Program baslatildiginda ilk kurulumu (calisma klasorleri, DNA, ffmpeg & 64-bit DSP kontrolu)
otomatik yapar ve Distorted Studio Studio penceresini acar.
"""

from __future__ import annotations

import base64
import certifi
import cryptography
import dataclasses
import datetime
import email
import email.parser
import email.policy
import hashlib
import hmac
import http
import http.server
import imageio_ffmpeg
import io
import json
import math
import os
import platform
import re
import scipy
import scipy.ndimage
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import typing
import urllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
import webbrowser
import glob
import gzip
import traceback
import warnings
import xml.etree.ElementTree
import zipfile
from http.server import ThreadingHTTPServer

try:
    import winreg
except ImportError:
    winreg = None  # type: ignore

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys, "_MEIPASS"):
    _ROOT_DIR = sys._MEIPASS
elif os.path.exists(os.path.join(_THIS_DIR, "templates")):
    _ROOT_DIR = _THIS_DIR
elif os.path.exists(os.path.join(os.path.dirname(sys.executable), "templates")):
    _ROOT_DIR = os.path.dirname(sys.executable)
else:
    _ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in (_ROOT_DIR, os.path.join(_ROOT_DIR, "mobile_pydroid")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from mobile_pydroid import pydroid_app
except ImportError:
    import pydroid_app
from dsp.pro_master_dsp import calibrate_loudness_2pass, multiband_glue_compress


def _find_free_port(preferred: int = 8000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _first_run_setup() -> None:
    """Ensure local data folders, default DNA/presets, ffmpeg check, and 64-bit DSP self-test."""
    os.makedirs(pydroid_app.WORK_DIR, exist_ok=True)
    if not os.path.exists(pydroid_app.DNA_FILE):
        with open(pydroid_app.DNA_FILE, "w", encoding="utf-8") as f:
            json.dump(pydroid_app.DNA.profile, f, ensure_ascii=False, indent=2)

    ffmpeg_ok = bool(shutil.which("ffmpeg"))
    if not ffmpeg_ok:
        try:
            ffmpeg_ok = bool(imageio_ffmpeg.get_ffmpeg_exe())
        except Exception:
            ffmpeg_ok = False

    # Quick 64-bit float DSP self-test (0.1s synthetic buffer)
    test_sig = np.zeros((2, 4800), dtype=np.float64)
    test_sig[:, ::100] = 0.25
    mb_out, _ = multiband_glue_compress(test_sig, 48000)
    _, lim_stats = calibrate_loudness_2pass(mb_out, 48000, target_lufs=-14.0)

    print("==========================================================")
    print("Distorted Studio — 64-bit Float Studio Kurulum & Sistem Kontrolu")
    print(f"Calisma Alani   : {pydroid_app.APP_DATA_DIR}")
    print(f"DSP Motoru      : 64-bit Float (LR4 + 4x OS Lookahead) OK")
    print(f"FFmpeg (MP3/FLAC): {'Hazir' if ffmpeg_ok else 'Sistemde yok (WAV tam destekli)'}")
    print(f"Self-Test Peak  : {lim_stats.get('true_peak_dbtp', -1.0)} dBTP")
    print("==========================================================")


def _open_app_window(url: str) -> None:
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for bin_path in candidates:
        if bin_path and os.path.exists(bin_path):
            try:
                subprocess.Popen(
                    [bin_path, f"--app={url}", "--window-size=1320,860"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
    webbrowser.open(url)


def main() -> None:
    _first_run_setup()
    threading.Thread(target=pydroid_app.check_cloud_updates, daemon=True).start()
    port = _find_free_port(8000)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", port), pydroid_app.AutoMixHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Studio Aciliyor : {url}")

    # Prefer native pywebview window if available (e.g. inside compiled EXE), else app-mode browser
    try:
        import webview  # type: ignore

        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        webview.create_window("Distorted Studio — 64-bit Studio", url, width=1320, height=860)
        webview.start()
        server.shutdown()
        server.server_close()
        return
    except Exception:
        pass

    threading.Timer(0.5, lambda: _open_app_window(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDistorted Studio kapatildi.")
        server.server_close()


if __name__ == "__main__":
    main()
