@echo off
title Distorted Studio — 64-bit Standalone Studio
cd /d "%~dp0.."
python -c "import numpy, scipy" 2>nul
if errorlevel 1 (
    echo Gerekli kutuphaneler kuruluyor ^(numpy, scipy^)...
    pip install numpy scipy
)
python desktop_exe/desktop_app.py
pause
