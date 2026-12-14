# -*- mode: python ; coding: utf-8 -*-
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [
    (os.path.join(ROOT, "templates"), "templates"),
    (os.path.join(ROOT, "samples"), "samples"),
    (os.path.join(ROOT, "dsp"), "dsp"),
    (os.path.join(ROOT, "mobile_pydroid"), "mobile_pydroid"),
    (os.path.join(ROOT, "version.json"), "."),
    (os.path.join(ROOT, "auth_config.json"), "."),
    (os.path.join(ROOT, "producer_dna.json"), "."),
]

a = Analysis(
    [os.path.join(ROOT, "desktop_exe", "desktop_app.py")],
    pathex=[ROOT, os.path.join(ROOT, "mobile_pydroid")],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "pydroid_app",
        "mobile_pydroid.pydroid_app",
        "dsp.pro_master_dsp",
        "dsp.sampler_sequencer",
        "numpy",
        "scipy",
        "scipy.signal",
        "scipy.ndimage",
        "imageio_ffmpeg",
        "certifi",
        "cryptography",
        "webview",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="DistortedStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    icon=os.path.join(ROOT, "desktop_exe", "distorted_studio.ico"),
)
