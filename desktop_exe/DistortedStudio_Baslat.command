#!/bin/bash
cd "$(dirname "$0")/.."
python3 -c "import numpy, scipy" 2>/dev/null || pip3 install numpy scipy
python3 desktop_exe/desktop_app.py
