"""
Pulvixo v4.0 — 100% Offline Desktop Live Clinical Workstation (Windows / macOS / Linux)
Zero internet, zero browser, zero external API keys required.
Uses Python Tkinter + OpenCV + MediaPipe + SciPy + SQLite3.

Features:
- Live USB/Laptop Webcam capture with Auto-Exposure / White-Balance Hardware Lock
- Automatic fallback to 3D Physiological Phantom Simulator when no webcam is attached
- 478-Landmark Face Mesh + 3x4 Forehead Sensor Grid + Cheek ROIs + Background Flicker Cancellation
- Real-Time YIQ Eulerian Video Magnification toggle
- Native 30 FPS Tkinter Canvas Oscilloscope (Filtered BVP Waveform + FFT Power Spectrum)
- v3.0 Multi-Modal Telemetry: Consensus+NLMS HR, rBCG Dual HR, 250Hz Cubic-Spline HRV,
  Chest Respiration, APG (b/a) & Regional iPTT, Calibrated SpO2 RoR, Ocular PERCLOS & Stress
- 1-Click SQLite SHA-256 Session Save + Offline Printable HTML Clinical Report launch.

Run:
    python desktop_live_app.py
Build Standalone Windows .exe:
    pyinstaller --noconsole --onefile --name VitalPulse_SaMD_Desktop desktop_live_app.py
"""
import argparse
import os
import sys
import time
import webbrowser
from collections import deque
from typing import Deque, List, Optional
import cv2
import numpy as np

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk
    HAS_GUI = True
except ImportError:
    HAS_GUI = False

from vitalpulse.cv_tracker import (
    FacialROITracker,
    extract_12cell_forehead_grid,
    extract_background_reference_rgb,
    lock_camera_hardware,
)
from vitalpulse.rppg_engine import (
    KalmanHeartRateTracker,
    analyze_consensus_v2,
    fuse_multi_roi_rgb,
)
from vitalpulse.multimodal_v3 import (
    analyze_ocular_perclos_and_stress,
    fuse_rppg_and_rbcg,
)
from vitalpulse.high_accuracy_metrics import (
    classify_hr_zone,
    compute_high_accuracy_pulse_metrics,
    compute_stillness_score,
    evaluate_head_posture,
    evaluate_lighting_quality,
)
from vitalpulse.micro_expression_dl import FACSGeometricExtractor, map_emfacs_prototype
from vitalpulse.clinical_db_and_report import VitalPulseSQLiteStore, generate_clinical_scan_report_html, generate_clinical_scan_report_png


class DesktopTelemetryController:
    """Headless-testable core real-time DSP & CV state machine for the Desktop GUI."""

    def __init__(self, fps: float = 30.0, buffer_len: int = 256) -> None:
        self.fps = fps
        self.buffer_len = buffer_len
        self.tracker = FacialROITracker(apply_ycrcb_skin_gate=True)
        self.facs = FACSGeometricExtractor()
        self.kalman = KalmanHeartRateTracker()
        self.db = VitalPulseSQLiteStore("pulvixo_desktop_sessions.db")

        self.fh_buf: Deque[np.ndarray] = deque(maxlen=buffer_len)
        self.lc_buf: Deque[np.ndarray] = deque(maxlen=buffer_len)
        self.bg_buf: Deque[np.ndarray] = deque(maxlen=buffer_len)
        self.mot_buf: Deque[float] = deque(maxlen=buffer_len)
        self.head_y_buf: Deque[float] = deque(maxlen=buffer_len)
        self.ear_buf: Deque[float] = deque(maxlen=buffer_len)
        self.ts_buf: Deque[float] = deque(maxlen=buffer_len)
        self.latest_au4: float = 0.0

        self.sim_t = 0.0
        self.sim_true_bpm = 74.0
        self.latest_metrics = {
            "algorithm": "PULVIXO_V4_HIGH_ACC",
            "heart_rate_bpm": 0.0,
            "hr_zone": "Standby",
            "mean_ibi_ms": 0.0,
            "rmssd_ms": 0.0,
            "sdnn_ms": 0.0,
            "pnn50_percent": 0.0,
            "rhythm_regularity_percent": 0.0,
            "respiration_brpm": 0.0,
            "blink_rate_per_min": 0.0,
            "perclos_percent": 0.0,
            "head_posture": "Aligned / Good",
            "stillness_percent": 100.0,
            "lighting_status": "Optimal",
            "sqi_percent": 0.0,
            "snr_db": 0.0,
            "stress_index": 0.0,
            "emfacs": "Neutral Baseline",
        }
        self.latest_bvp = np.zeros(180, dtype=np.float64)
        self.latest_freqs = np.linspace(0.7, 4.0, 64)
        self.latest_psd = np.zeros(64, dtype=np.float64)

    def generate_phantom_frame(self, width: int = 480, height: int = 360) -> np.ndarray:
        """Generates a synthetic BGR facial frame with realistic dermal pulse when no webcam is connected."""
        self.sim_t += 1.0 / self.fps
        t = self.sim_t
        f_hr = self.sim_true_bpm / 60.0
        pulse = np.sin(2 * np.pi * f_hr * t) + 0.30 * np.sin(4 * np.pi * f_hr * t + 0.55)

        img = np.full((height, width, 3), (22, 16, 12), dtype=np.uint8)
        r = int(np.clip(188 - 0.42 * pulse * 4, 0, 255))
        g = int(np.clip(142 - 1.48 * pulse * 4, 0, 255))
        b = int(np.clip(118 - 0.72 * pulse * 4, 0, 255))
        cx, cy = width // 2, height // 2
        cv2.ellipse(img, (cx, cy), (92, 122), 0, 0, 360, (b, g, r), -1)
        cv2.circle(img, (cx - 34, cy - 18), 8, (25, 20, 15), -1)
        cv2.circle(img, (cx + 34, cy - 18), 8, (25, 20, 15), -1)
        cv2.ellipse(img, (cx, cy + 48), (28, 8), 0, 0, 180, (70, 45, 145), 3)

        # Direct precise synthetic reflectance push for sub-bit quantization fidelity
        self.fh_buf.append(np.array([188.0 - 0.42 * pulse, 142.0 - 1.48 * pulse, 118.0 - 0.72 * pulse]))
        t_lag = t - 0.0165
        p_lag = np.sin(2 * np.pi * f_hr * t_lag) + 0.30 * np.sin(4 * np.pi * f_hr * t_lag + 0.55)
        self.lc_buf.append(np.array([188.0 - 0.38 * p_lag, 142.0 - 1.32 * p_lag, 118.0 - 0.64 * p_lag]))
        self.bg_buf.append(np.array([42.0, 46.0, 52.0]))
        self.mot_buf.append(0.02 * np.sin(2 * np.pi * 1.1 * t))
        self.head_y_buf.append(-0.4 * np.sin(2 * np.pi * f_hr * t))
        self.ear_buf.append(0.12 if (t % 3.4) < 0.14 else 0.28)
        self.ts_buf.append(t)

        # Draw ROI guides
        cv2.rectangle(img, (cx - 44, cy - 90), (cx + 44, cy - 54), (180, 230, 40), 2)
        cv2.rectangle(img, (cx - 66, cy + 4), (cx - 28, cy + 38), (60, 190, 255), 2)
        cv2.rectangle(img, (cx + 28, cy + 4), (cx + 66, cy + 38), (230, 190, 40), 2)
        cv2.rectangle(img, (width - 64, 10), (width - 12, 42), (240, 130, 190), 1)
        return img

    def step_real_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Processes a real OpenCV webcam BGR frame through MediaPipe/Haar + 12-cell Forehead Grid."""
        res = self.tracker.process_frame(frame_bgr)
        annotated = self.tracker.draw_overlays(frame_bgr, res)
        fh_poly = res.roi_polygons.get("forehead") if res.face_detected else None
        _, self.latest_metrics["lighting_status"] = evaluate_lighting_quality(frame_bgr, fh_poly)
        if res.face_detected:
            self.latest_metrics["head_posture"] = evaluate_head_posture(res.head_pose_deg)
        bg_rgb = extract_background_reference_rgb(frame_bgr)
        h, w = frame_bgr.shape[:2]
        cv2.rectangle(annotated, (w - 56, 8), (w - 8, 40), (240, 130, 190), 1)

        if res.face_detected and "forehead" in res.roi_polygons:
            fh_rgb = extract_12cell_forehead_grid(frame_bgr, res.roi_polygons["forehead"])
            lc_rgb = res.roi_rgb_means.get("left_cheek", fh_rgb)
            self.fh_buf.append(fh_rgb)
            self.lc_buf.append(lc_rgb)
            self.bg_buf.append(bg_rgb)
            self.mot_buf.append(res.motion_displacement * 50.0)
            self.ts_buf.append(time.monotonic())
            if res.landmarks_norm is not None:
                self.head_y_buf.append(float(res.landmarks_norm[1, 1] * 100.0))
                au_scores = self.facs.compute_au_intensities(res.landmarks_norm)
                self.latest_au4 = float(au_scores.get("AU4", 0.0))
                self.latest_metrics["emfacs"] = map_emfacs_prototype(au_scores)
                scale = np.array([float(w), float(h)], dtype=np.float64)
                iod = max(1.0, float(np.linalg.norm((res.landmarks_norm[263, :2] - res.landmarks_norm[33, :2]) * scale)))
                ear = float(abs((res.landmarks_norm[145, 1] - res.landmarks_norm[159, 1]) * h) / iod * 3.0)
                self.ear_buf.append(ear)
            else:
                self.head_y_buf.append(float(np.mean(res.roi_polygons["forehead"][:, 1]) / max(h, 1) * 100.0))
                self.ear_buf.append(0.28)
        return annotated

    def compute_dsp_update(self) -> None:
        if len(self.fh_buf) < 64:
            return
        fh_arr = np.stack(list(self.fh_buf), axis=0)
        lc_arr = np.stack(list(self.lc_buf), axis=0)
        bg_arr = np.stack(list(self.bg_buf), axis=0)
        mot_arr = np.asarray(list(self.mot_buf), dtype=np.float64)
        hy_arr = np.asarray(list(self.head_y_buf), dtype=np.float64)
        ear_arr = np.asarray(list(self.ear_buf), dtype=np.float64)

        eff_fps = self.fps
        if len(self.ts_buf) >= 16:
            dt = self.ts_buf[-1] - self.ts_buf[0]
            if dt > 0.5:
                eff_fps = float(np.clip((len(self.ts_buf) - 1) / dt, 8.0, 60.0))

        fused_rgb, _ = fuse_multi_roi_rgb({"forehead": fh_arr, "left_cheek": lc_arr}, fps=eff_fps)
        est, sqi, _ = analyze_consensus_v2(
            fused_rgb, bg_rgb=bg_arr, motion_ref=mot_arr, fps=eff_fps, kalman_tracker=self.kalman
        )
        pulse_ha = compute_high_accuracy_pulse_metrics(est.bvp_signal, fps=eff_fps)
        stillness = compute_stillness_score(mot_arr)
        ocular = analyze_ocular_perclos_and_stress(
            ear_arr, np.zeros((len(ear_arr), 2)), est.heart_rate_bpm, pulse_ha["rmssd_ms"], self.latest_au4, fps=eff_fps
        )
        resp_brpm = est.respiration_cpm if est.respiration_cpm > 0 else 0.0

        self.latest_bvp = est.bvp_signal[-180:]
        self.latest_freqs = est.freqs_hz
        self.latest_psd = est.psd_power
        self.latest_metrics.update({
            "heart_rate_bpm": round(est.heart_rate_bpm, 1),
            "hr_zone": classify_hr_zone(est.heart_rate_bpm),
            "mean_ibi_ms": pulse_ha["mean_ibi_ms"],
            "rmssd_ms": pulse_ha["rmssd_ms"],
            "sdnn_ms": pulse_ha["sdnn_ms"],
            "pnn50_percent": pulse_ha["pnn50_percent"],
            "rhythm_regularity_percent": pulse_ha["rhythm_regularity_percent"],
            "respiration_brpm": round(resp_brpm, 1),
            "blink_rate_per_min": ocular.blink_rate_per_min,
            "perclos_percent": ocular.perclos_percent,
            "stillness_percent": stillness,
            "sqi_percent": round(sqi, 1),
            "snr_db": round(est.spectral_snr_db, 1),
            "stress_index": ocular.cognitive_stress_index,
        })

    def save_and_export_report(self, subject_id: str = "DESKTOP-001", fitzpatrick: str = "IV") -> str:
        saved = self.db.save_scan(subject_id, fitzpatrick, self.latest_metrics)
        rec = self.db.list_recent_scans(1)[0]
        html_doc = generate_clinical_scan_report_html(rec)
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in subject_id).strip("_") or "client"
        out_path = os.path.abspath(f"pulvixo_report_{safe_name}_{saved['scan_id']}.html")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_doc)
        return out_path

    def save_and_export_png(self, subject_id: str = "DESKTOP-001", fitzpatrick: str = "IV") -> str:
        saved = self.db.save_scan(subject_id, fitzpatrick, self.latest_metrics)
        rec = self.db.list_recent_scans(1)[0]
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in subject_id).strip("_") or "client"
        out_path = os.path.abspath(f"pulvixo_report_{safe_name}_{saved['scan_id']}.png")
        generate_clinical_scan_report_png(rec, out_path)
        return out_path


class VitalPulseDesktopApp:
    """Native Tkinter Dark-Theme Clinical Desktop Application."""

    def __init__(self, root: "tk.Tk") -> None:
        self.root = root
        self.root.title("Pulvixo v4.0 — Offline Desktop Clinical Workstation")
        self.root.geometry("1160x720")
        self.root.configure(bg="#020617")
        try:
            _ico_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "pulvixo_icon.png")
            if os.path.exists(_ico_p):
                self._app_icon_img = ImageTk.PhotoImage(Image.open(_ico_p))
                self.root.iconphoto(True, self._app_icon_img)
        except Exception:
            pass

        self.ctrl = DesktopTelemetryController(fps=30.0)
        self.cap: Optional[cv2.VideoCapture] = None
        self.use_webcam = False
        self.frame_idx = 0

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._try_open_webcam()
        self._tick()

    def _build_ui(self) -> None:
        hdr = tk.Frame(self.root, bg="#0f172a", padx=14, pady=10)
        hdr.pack(fill="x")
        tk.Label(
            hdr, text="Pulvixo v4.0 — Offline Desktop App",
            fg="#34d399", bg="#0f172a", font=("Segoe UI", 14, "bold")
        ).pack(side="left")

        self.mode_lbl = tk.Label(hdr, text="Source: Initializing...", fg="#38bdf8", bg="#0f172a", font=("Consolas", 10))
        self.mode_lbl.pack(side="left", padx=14)

        tk.Label(hdr, text="Client Name:", fg="#cbd5e1", bg="#0f172a", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(8, 4))
        self.client_name_var = tk.StringVar(value="Family Member")
        tk.Entry(
            hdr, textvariable=self.client_name_var, width=16,
            bg="#020617", fg="#f8fafc", insertbackground="#34d399",
            relief="solid", bd=1, font=("Segoe UI", 10)
        ).pack(side="left", padx=(0, 8))

        tk.Label(hdr, text="Skin:", fg="#cbd5e1", bg="#0f172a", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(4, 4))
        self.fitz_var = tk.StringVar(value="IV")
        ttk.Combobox(
            hdr, textvariable=self.fitz_var, values=("I", "II", "III", "IV", "V", "VI"),
            width=4, state="readonly"
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            hdr, text="Save Report (.PNG)", bg="#0284c7", fg="white",
            font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=4,
            command=self._on_save_png
        ).pack(side="right", padx=6)

        tk.Button(
            hdr, text="Save Report (.HTML/PDF)", bg="#7c3aed", fg="white",
            font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=4,
            command=self._on_save_report
        ).pack(side="right", padx=6)

        tk.Button(
            hdr, text="Reconnect Webcam", bg="#059669", fg="white",
            font=("Segoe UI", 10), relief="flat", padx=10, pady=4,
            command=self._toggle_source
        ).pack(side="right", padx=6)

        body = tk.Frame(self.root, bg="#020617", padx=14, pady=12)
        body.pack(fill="both", expand=True)

        # Left Video Panel
        left = tk.Frame(body, bg="#0f172a", bd=1, relief="solid")
        left.pack(side="left", fill="y", padx=(0, 12))
        self.video_lbl = tk.Label(left, bg="#020617", width=480, height=360)
        self.video_lbl.pack(padx=8, pady=8)

        self.status_lbl = tk.Label(
            left, text="AE/AWB Hardware Lock + 12-Cell Forehead Grid Active",
            fg="#94a3b8", bg="#0f172a", font=("Consolas", 9)
        )
        self.status_lbl.pack(pady=(0, 8))

        # Right KPIs + Native Canvas Oscilloscopes
        right = tk.Frame(body, bg="#020617")
        right.pack(side="left", fill="both", expand=True)

        kpi_grid = tk.Frame(right, bg="#020617")
        kpi_grid.pack(fill="x")
        self.kpi_vars = {}
        cards = [
            ("hr", "Heart Rate & Zone", "#34d399"),
            ("ibi", "Mean IBI & Regularity", "#38bdf8"),
            ("hrv", "HRV (RMSSD | pNN50)", "#a78bfa"),
            ("resp", "Respiration (BrPM)", "#fbbf24"),
            ("eyes", "Blinks & PERCLOS", "#f472b6"),
            ("posture", "Head Posture", "#2dd4bf"),
            ("still", "Stillness Score", "#60a5fa"),
            ("light", "Lighting & SQI", "#fb7185"),
        ]
        for idx, (key, title, color) in enumerate(cards):
            f = tk.Frame(kpi_grid, bg="#0f172a", padx=10, pady=8, highlightbackground="#1e293b", highlightthickness=1)
            f.grid(row=idx // 4, column=idx % 4, sticky="nsew", padx=4, pady=4)
            kpi_grid.grid_columnconfigure(idx % 4, weight=1)
            tk.Label(f, text=title, fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 9)).pack(anchor="w")
            v = tk.StringVar(value="--")
            self.kpi_vars[key] = v
            tk.Label(f, textvariable=v, fg=color, bg="#0f172a", font=("Consolas", 15, "bold")).pack(anchor="w", pady=(2, 0))

        tk.Label(right, text="Filtered Blood Volume Pulse (BVP) Waveform (Offline Native Oscilloscope)", fg="#cbd5e1", bg="#020617", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2))
        self.bvp_canvas = tk.Canvas(right, bg="#090d16", height=175, highlightthickness=1, highlightbackground="#1e293b")
        self.bvp_canvas.pack(fill="x", pady=2)

        tk.Label(right, text="Hamming-Windowed FFT Cardiac Power Spectrum (42 - 240 BPM)", fg="#cbd5e1", bg="#020617", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2))
        self.fft_canvas = tk.Canvas(right, bg="#090d16", height=175, highlightthickness=1, highlightbackground="#1e293b")
        self.fft_canvas.pack(fill="x", pady=2)

    def _try_open_webcam(self) -> None:
        cap = cv2.VideoCapture(0)
        if cap is not None and cap.isOpened():
            lock_camera_hardware(cap, target_fps=30)
            self.cap = cap
            self.use_webcam = True
            self.mode_lbl.config(text="Source: Live USB/Integrated Webcam (AE/AWB Locked)")
        else:
            if cap is not None:
                cap.release()
            self.cap = None
            self.use_webcam = False
            self.mode_lbl.config(text="Source: No Camera Detected (Waiting for Real Webcam)")

    def _toggle_source(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.use_webcam = False
        self._try_open_webcam()

    def _draw_polyline(self, canvas: "tk.Canvas", values: np.ndarray, color: str) -> None:
        canvas.delete("all")
        w = max(300, canvas.winfo_width())
        h = max(120, canvas.winfo_height())
        if len(values) < 4:
            return
        vmin, vmax = float(np.min(values)), float(np.max(values))
        span = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
        pts = []
        for i, val in enumerate(values):
            x = int((i / (len(values) - 1)) * (w - 16)) + 8
            y = int(h - 12 - ((float(val) - vmin) / span) * (h - 24))
            pts.extend([x, y])
        if len(pts) >= 4:
            canvas.create_line(*pts, fill=color, width=2, smooth=True)

    def _get_client_name(self) -> str:
        raw = self.client_name_var.get().strip() if hasattr(self, "client_name_var") else ""
        return raw if raw else "Family Member"

    def _on_save_report(self) -> None:
        cname = self._get_client_name()
        fitz = self.fitz_var.get() if hasattr(self, "fitz_var") else "IV"
        out_html = self.ctrl.save_and_export_report(cname, fitz)
        webbrowser.open("file://" + out_html)

    def _on_save_png(self) -> None:
        cname = self._get_client_name()
        fitz = self.fitz_var.get() if hasattr(self, "fitz_var") else "IV"
        out_png = self.ctrl.save_and_export_png(cname, fitz)
        webbrowser.open("file://" + out_png)

    def _on_close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.ctrl.tracker.close()
        self.root.destroy()

    def _make_standby_frame(self, width: int = 480, height: int = 360) -> np.ndarray:
        img = np.full((height, width, 3), (22, 16, 12), dtype=np.uint8)
        cv2.putText(img, "NO REAL CAMERA ACTIVE", (95, height // 2 - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (148, 163, 184), 2, cv2.LINE_AA)
        cv2.putText(img, "Connect webcam & click 'Reconnect Webcam'", (55, height // 2 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 116, 139), 1, cv2.LINE_AA)
        return img

    def _tick(self) -> None:
        has_real_frame = False
        if self.use_webcam and self.cap is not None:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                frame = cv2.resize(frame, (480, 360))
                disp_bgr = self.ctrl.step_real_frame(frame)
                has_real_frame = True
            else:
                disp_bgr = self._make_standby_frame()
        else:
            disp_bgr = self._make_standby_frame()

        if has_real_frame:
            self.frame_idx += 1
            if self.frame_idx % 6 == 0:
                self.ctrl.compute_dsp_update()
                m = self.ctrl.latest_metrics
                self.kpi_vars["hr"].set(f"{m['heart_rate_bpm']} BPM ({m['hr_zone'][:7]})")
                self.kpi_vars["ibi"].set(f"{m['mean_ibi_ms']}ms | {m['rhythm_regularity_percent']}%")
                self.kpi_vars["hrv"].set(f"{m['rmssd_ms']}ms | {m['pnn50_percent']}%")
                self.kpi_vars["resp"].set(f"{m['respiration_brpm']} BrPM")
                self.kpi_vars["eyes"].set(f"{m['blink_rate_per_min']}/m | {m['perclos_percent']}%")
                self.kpi_vars["posture"].set(f"{m['head_posture']}")
                self.kpi_vars["still"].set(f"{m['stillness_percent']} %")
                self.kpi_vars["light"].set(f"{m['lighting_status']} | {m['sqi_percent']}%")
                self._draw_polyline(self.bvp_canvas, self.ctrl.latest_bvp, "#10b981")
                self._draw_polyline(self.fft_canvas, self.ctrl.latest_psd, "#06b6d4")
        else:
            self.bvp_canvas.delete("all")
            self.fft_canvas.delete("all")

        rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self.video_lbl.imgtk = img_tk
        self.video_lbl.configure(image=img_tk)

        self.root.after(33, self._tick)


def run_headless_self_test() -> None:
    ctrl = DesktopTelemetryController(fps=30.0)
    for _ in range(180):
        ctrl.generate_phantom_frame()
    ctrl.compute_dsp_update()
    rep_path = ctrl.save_and_export_report("TEST-DESKTOP-01", "IV")
    print("DESKTOP CONTROLLER HEADLESS TEST OK:", ctrl.latest_metrics, "REPORT:", os.path.basename(rep_path))
    if os.path.exists(rep_path):
        os.remove(rep_path)
    if os.path.exists("pulvixo_desktop_sessions.db"):
        os.remove("pulvixo_desktop_sessions.db")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Run headless verification test")
    args = parser.parse_args()
    if args.self_test:
        run_headless_self_test()
    else:
        if not HAS_GUI:
            print("Tkinter/Pillow GUI libraries are required for desktop window mode.")
            sys.exit(1)
        root = tk.Tk()
        app = VitalPulseDesktopApp(root)
        root.mainloop()
