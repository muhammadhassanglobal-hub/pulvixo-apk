# Pulvixo Health Suite v3.0 (Offline Desktop `.exe` + Android `.apk` + Python/FastAPI)

100% On-Device Biomedical Computer Vision, Multi-Modal rPPG/rBCG, FACS Deep Learning, and FDA/IMDRF SaMD Suite — **Zero External Paid APIs Required ($0 Runtime Cost)**.

## 1. Run Offline Desktop App (Windows / macOS / Linux)
```bash
pip install -r requirements.txt pillow pyinstaller
python3 desktop_live_app.py
```
To compile a standalone single-file Windows `.exe` (no browser, no internet needed):
```bat
cd desktop_app
build_windows_exe.bat
```
Outputs: `dist/Pulvixo_v3_Desktop.exe`

## 2. Build & Install Android App (`.apk` or Instant Offline PWA)
Located in `android_app/`:
- **100% Zero-CDN Offline Engine (`android_app/www/index.html`)**: Includes **Front Selfie Contactless rPPG** AND **Rear Camera + LED Flashlight Contact Finger-PPG**!
- **Option A — Build `.apk` automatically with Capacitor + Gradle**:
  Run `android_app/build_android_apk.bat` (outputs `app-debug.apk` to install on any Android phone).
- **Option B — Native Kotlin Android Studio Shell**:
  Use `android_app/native_kotlin_shell/MainActivity.kt` + `AndroidManifest.xml` with `www/` placed in `app/src/main/assets/www/`.
- **Option C — 10-Second Direct Phone Install (PWA)**:
  Serve `android_app/www/` over Wi-Fi or HTTPS and tap **"Install App / Add to Home Screen"** in Android Chrome (works offline via `sw.js`).

## 3. Core Scientific Modules (`vitalpulse/`)
- `cv_tracker.py` — MediaPipe 478-landmark Face Mesh, `3x4` Forehead Grid, Background Flicker ROI, Camera AE/AWB Hardware Lock.
- `rppg_engine.py` — POS, CHROM, YIQ Eulerian Magnification, Quadrature Wiener Motion Filter, Consensus Kalman SQI Gate, 250 Hz Cubic-Spline HRV.
- `multimodal_v3.py` — rBCG Carotid Head-Recoil Fusion, Chest Optical-Flow Breathing, 2nd-Derivative APG (`b/a`) & Regional `iPTT`, Calibrated SpO2 RoR, Ocular `PERCLOS` & Stress Index.
- `micro_expression_dl.py` — Ekman FACS (`AU1..AU26`), 52 ARKit Blendshapes Mapper, PyTorch Bi-GRU/LSTM + Self-Attention.
- `clinical_db_and_report.py` — SQLite3 Trial Database + IEC 62304 SHA-256 Audit Hash + Printable HTML Clinical Report.

## 4. Heavy AI GPU Server (`vitalpulse/heavy_ai_engine.py`)
- **Pre-trained Facial Expression AI (ViT):** Automatically downloads `trpakov/vit-face-expression` (~340 MB) from Hugging Face on first API call and runs on NVIDIA CUDA GPU (or CPU fallback).
- **3D-CNN rPPG Architecture (`PhysNet3DCNN`):** Ready for loading pre-trained `.pth` weights.
- **Start GPU API Server:**
```bash
pip install -r requirements.txt
uvicorn api_server:app --host 0.0.0.0 --port 8000
```
- **Test in Browser:** Open `http://localhost:8000/docs` and test `/api/v2/ai/status` and `/api/v2/ai/expression`.
- **Android APK Connection:** Enter your PC or Cloud GPU server IP (`http://<SERVER-IP>:8000`) inside the **Heavy AI Server (GPU)** panel in the Android app.
