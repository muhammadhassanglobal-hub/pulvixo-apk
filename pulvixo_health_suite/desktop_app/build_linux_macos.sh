#!/usr/bin/env bash
set -e
echo "=== Building Pulvixo v4.0 Standalone Desktop Binary ==="
pip install -r ../requirements.txt pillow pyinstaller
cd ..
pyinstaller --noconfirm --noconsole --onefile --add-data "assets:assets" --name Pulvixo_v4_Desktop desktop_live_app.py
echo "SUCCESS! Binary created at dist/Pulvixo_v4_Desktop"
