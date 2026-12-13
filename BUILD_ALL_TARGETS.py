"""Distorted Studio - Tek Tikla Derleme Araci (Desktop EXE + JUCE VST3/AU)."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))

def build_desktop():
    spec = os.path.join(ROOT, "desktop_exe", "distorted_studio.spec")
    print("[1/2] Masaustu uygulamasi derleniyor (PyInstaller)...")
    if os.path.exists(spec):
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", spec], check=True)
    else:
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", os.path.join(ROOT, "desktop_exe", "desktop_app.py")], check=True)

def build_juce():
    juce_dir = os.environ.get("JUCE_DIR", "")
    plugin_dir = os.path.join(ROOT, "daw_plugin")
    build_dir = os.path.join(plugin_dir, "build")
    if not juce_dir:
        print("[2/2] ATLANDI: VST3/AU derlemek icin JUCE_DIR ortam degiskenine JUCE SDK yolunu tanimlayin.")
        return
    print("[2/2] JUCE VST3/AU eklentisi derleniyor...")
    subprocess.run(["cmake", "-S", plugin_dir, "-B", build_dir, f"-DJUCE_DIR={juce_dir}", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", build_dir, "--config", "Release"], check=True)

if __name__ == "__main__":
    build_desktop()
    build_juce()
    print("Derleme tamamlandi.")
