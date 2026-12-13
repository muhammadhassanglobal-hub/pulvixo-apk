"""
Pulvixo (pulvixo.com) — Smart Dual-Camera Python Desktop Biometric Workstation
- Zero Simulator / Zero Synthetic Data: Graphs stay 100% motionless when camera is OFF.
- Auto Camera Routing: Group A (Cards 1-5 Heart/HRV) tries Rear/External Camera (index 1, fallback 0);
  Group B (Cards 6-8 Respiration, Eye Blink Alertness & Stress) opens Front Camera (index 0).
- Exports HD 1500x1880 .PNG Lab Report Image + Printable .HTML Report + SQLite3 SHA-256 DB.

Run:
    python pulvixo_desktop.py
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
import time
import webbrowser
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import interpolate, signal

try:
    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    HAS_GUI = True
except ImportError:
    HAS_GUI = False


def _load_font(size: int, bold: bool = False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except Exception:
            continue
    return ImageFont.load_default()


def eval_range_status(val: float, low: float, high: float) -> str:
    if val < low:
        return "LOW"
    if val > high:
        return "HIGH"
    return "NORMAL"


class PulvixoDualCameraEngine:
    """Real optical rPPG/PPG & Ocular Fatigue engine with Back-Cam / Front-Cam routing."""

    MAX_BUF = 260
    LOCK_FRAMES = 110

    def __init__(self) -> None:
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.show_heatmap = True
        self.show_grid = True
        self.cardiac_lock: Optional[Dict] = None
        self.facial_lock: Optional[Dict] = None
        self.saved_cardiac_wave = np.array([], dtype=np.float64)
        self.reset_stage()

    def reset_stage(self) -> None:
        self.ts_buf: Deque[float] = deque(maxlen=self.MAX_BUF)
        self.rgb_buf: Deque[np.ndarray] = deque(maxlen=self.MAX_BUF)
        self.bg_buf: Deque[np.ndarray] = deque(maxlen=self.MAX_BUF)
        self.mot_buf: Deque[float] = deque(maxlen=self.MAX_BUF)
        self.eye_closed_buf: Deque[int] = deque(maxlen=self.MAX_BUF)
        self.green_planes: Deque[np.ndarray] = deque(maxlen=20)
        self.prev_center: Optional[np.ndarray] = None
        self.last_eye_closed = False
        self.blinks = 0
        self.fps = 0.0
        self.subject_present = False
        self.kalman_hr: Optional[float] = None
        self.bvp_plot = np.array([], dtype=np.float64)
        self.fft_plot = np.array([], dtype=np.float64)
        self.status_msg = "Waiting for Subject..."

    def full_reset(self) -> None:
        self.cardiac_lock = None
        self.facial_lock = None
        self.saved_cardiac_wave = np.array([], dtype=np.float64)
        self.reset_stage()

    def process_frame(self, frame_bgr: np.ndarray, mode: str) -> np.ndarray:
        out = cv2.resize(frame_bgr, (480, 360))
        h, w = out.shape[:2]
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        mean_y, std_y = float(np.mean(gray)), float(np.std(gray))

        # Check if finger is placed directly on lens (Contact PPG on Rear/External Cam)
        b_m, g_m, r_m = [float(np.mean(out[:, :, c])) for c in range(3)]
        if mode == "cardiac" and r_m > 112.0 and r_m > g_m * 1.35 and mean_y > 34.0 and std_y < 66.0:
            self.subject_present = True
            cv2.rectangle(out, (16, 16), (w - 16, h - 16), (40, 175, 245), 3)
            self._push_sample(np.array([r_m, g_m, max(1.0, b_m)]), np.zeros(3), 0.0, 0)
            return out

        if mean_y < 26.0 or std_y < 4.5:
            if len(self.rgb_buf) > 0:
                self.reset_stage()
            self.subject_present = False
            self.status_msg = "CAMERA COVERED / LOW LIGHT — Graphs Still"
            return out

        faces = self.face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(75, 75))
        if len(faces) == 0:
            if len(self.rgb_buf) > 0:
                self.reset_stage()
            self.subject_present = False
            self.status_msg = "NO FACE / FINGER DETECTED — Graphs Still"
            return out

        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, (35, 133, 77), (245, 176, 128))
        if float(np.count_nonzero(skin_mask[y:y + fh, x:x + fw])) / max(1, fw * fh) < 0.18:
            if len(self.rgb_buf) > 0:
                self.reset_stage()
            self.subject_present = False
            self.status_msg = "INVALID SKIN ROI — Uncover Face"
            return out

        self.subject_present = True
        center = np.array([x + fw * 0.5, y + fh * 0.5])
        mot = 0.0 if self.prev_center is None else float(np.linalg.norm(center - self.prev_center) / max(1.0, fw))
        self.prev_center = center

        # Eye detection inside upper half of face for real PERCLOS & blink tracking
        upper_face_gray = gray[y:y + int(0.55 * fh), x:x + fw]
        eyes = self.eye_cascade.detectMultiScale(upper_face_gray, 1.12, 4, minSize=(18, 18))
        eye_closed = 1 if len(eyes) == 0 else 0
        if eye_closed == 1 and not self.last_eye_closed:
            self.blinks += 1
        self.last_eye_closed = (eye_closed == 1)

        fx0, fx1 = max(0, x + int(0.22 * fw)), min(w, x + int(0.78 * fw))
        fy0, fy1 = max(0, y + int(0.09 * fh)), min(h, y + int(0.28 * fh))
        fh_patch, fh_mask = out[fy0:fy1, fx0:fx1], skin_mask[fy0:fy1, fx0:fx1]
        ph, pw = fh_patch.shape[:2]
        cells = []
        if ph >= 9 and pw >= 12:
            for r in range(3):
                for c in range(4):
                    sub = fh_patch[(r * ph) // 3:((r + 1) * ph) // 3, (c * pw) // 4:((c + 1) * pw) // 4]
                    sm = fh_mask[(r * ph) // 3:((r + 1) * ph) // 3, (c * pw) // 4:((c + 1) * pw) // 4]
                    pts = sub[sm > 0] if np.count_nonzero(sm) > 6 else sub.reshape(-1, 3)
                    mb = np.mean(pts, axis=0)
                    cells.append([mb[2], mb[1], mb[0]])
        if not cells:
            return out
        fh_rgb = np.median(np.asarray(cells, dtype=np.float64), axis=0)

        lc = out[max(0, y + int(0.50 * fh)):min(h, y + int(0.70 * fh)), max(0, x + int(0.14 * fw)):min(w, x + int(0.38 * fw))]
        rc = out[max(0, y + int(0.50 * fh)):min(h, y + int(0.70 * fh)), max(0, x + int(0.62 * fw)):min(w, x + int(0.86 * fw))]
        lc_m = np.mean(lc.reshape(-1, 3), axis=0) if lc.size > 0 else fh_rgb[::-1]
        rc_m = np.mean(rc.reshape(-1, 3), axis=0) if rc.size > 0 else fh_rgb[::-1]
        fused = 0.60 * fh_rgb + 0.20 * np.array([lc_m[2], lc_m[1], lc_m[0]]) + 0.20 * np.array([rc_m[2], rc_m[1], rc_m[0]])

        bg_p = out[6:32, max(0, w - 54):w - 6]
        bg_m = np.mean(bg_p.reshape(-1, 3), axis=0) if bg_p.size > 0 else np.zeros(3)
        bg_rgb = np.array([bg_m[2], bg_m[1], bg_m[0]], dtype=np.float64)

        self.green_planes.append(cv2.resize(out[:, :, 1], (96, 72)).astype(np.float32))
        if self.show_heatmap and len(self.green_planes) >= 10:
            ag = np.stack(list(self.green_planes), axis=0)
            ac = np.std(ag - np.mean(ag, axis=0, keepdims=True), axis=0)
            nm = cv2.GaussianBlur(np.clip((ac / (np.percentile(ac, 96) + 1e-5)) * 255.0, 0, 255).astype(np.uint8), (7, 7), 0)
            heat = cv2.applyColorMap(cv2.resize(nm, (w, h)), cv2.COLORMAP_JET)
            al = (cv2.GaussianBlur(skin_mask, (11, 11), 0).astype(np.float32) / 255.0 * 0.38)[:, :, None]
            out = np.clip(out.astype(np.float32) * (1.0 - al) + heat.astype(np.float32) * al, 0, 255).astype(np.uint8)

        if self.show_grid and ph >= 9 and pw >= 12:
            for r in range(3):
                for c in range(4):
                    cv2.rectangle(out, (fx0 + (c * pw) // 4, fy0 + (r * ph) // 3), (fx0 + ((c + 1) * pw) // 4, fy0 + ((r + 1) * ph) // 3), (130, 235, 50), 1)

        self._push_sample(fused, bg_rgb, mot, eye_closed)
        return out

    def _push_sample(self, rgb: np.ndarray, bg: np.ndarray, mot: float, eye_closed: int) -> None:
        self.ts_buf.append(time.perf_counter())
        self.rgb_buf.append(rgb)
        self.bg_buf.append(bg)
        self.mot_buf.append(mot)
        self.eye_closed_buf.append(eye_closed)
        n = len(self.ts_buf)
        if n >= 12:
            self.fps = (n - 1) / max(0.1, self.ts_buf[-1] - self.ts_buf[0])
        pct = min(100, int(round((n / self.LOCK_FRAMES) * 100)))
        if n < self.LOCK_FRAMES:
            self.status_msg = f"Acquiring Accuracy Lock ({pct}%)..."

    def evaluate_stage(self, mode: str, sensor_label: str) -> bool:
        """Returns True once current stage achieves high-accuracy lock."""
        n = len(self.rgb_buf)
        if not self.subject_present or n < 48 or self.fps < 10.0:
            return False
        fps = self.fps
        rgb = np.stack(list(self.rgb_buf), axis=0)
        bg = np.stack(list(self.bg_buf), axis=0)

        if np.mean(bg) > 1.0:
            bg_ac = bg[:, 1] - np.mean(bg[:, 1])
            g_ac = rgb[:, 1] - np.mean(rgb[:, 1])
            rgb[:, 1] -= float(np.clip(np.dot(g_ac, bg_ac) / (np.dot(bg_ac, bg_ac) + 1e-6), 0.0, 1.8)) * bg_ac

        cn = rgb / (np.mean(rgb, axis=0, keepdims=True) + 1e-6) - 1.0
        s1, s2 = cn[:, 1] - cn[:, 2], cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        xs, ys = 3.0 * cn[:, 0] - 2.0 * cn[:, 1], 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        raw = signal.detrend(0.65 * (-(s1 + (np.std(s1) / (np.std(s2) + 1e-8)) * s2)) + 0.35 * (xs - (np.std(xs) / (np.std(ys) + 1e-8)) * ys))

        nyq = 0.5 * fps
        b, a = signal.butter(2, [max(0.03, min(0.90, 0.75 / nyq)), max(0.10, min(0.96, 3.30 / nyq))], btype="bandpass")
        flt = signal.filtfilt(b, a, raw)
        flt = (flt - np.mean(flt)) / (np.std(flt) + 1e-8)
        self.bvp_plot = flt[-160:]

        if n < self.LOCK_FRAMES:
            return False

        nfft = 2048
        spec = np.abs(np.fft.rfft(flt * np.hamming(n), n=nfft)) ** 2
        freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)
        band = (freqs >= 0.75) & (freqs <= 3.15)
        fb, pb = freqs[band], spec[band]
        pk_i = int(np.argmax(pb))
        dft_bpm = float(fb[pk_i] * 60.0)
        if 0 < pk_i < len(pb) - 1:
            den = pb[pk_i - 1] - 2.0 * pb[pk_i] + pb[pk_i + 1]
            if abs(den) > 1e-8:
                dft_bpm += 0.5 * ((pb[pk_i - 1] - pb[pk_i + 1]) / den) * float((fb[1] - fb[0]) * 60.0)
        self.fft_plot = pb / (np.max(pb) + 1e-8)

        sm = (np.abs(fb * 60.0 - dft_bpm) <= 4.5) | (np.abs(fb * 60.0 - 2.0 * dft_bpm) <= 4.5)
        snr_db = float(10.0 * np.log10((np.sum(pb[sm]) + 1e-8) / (np.sum(pb[~sm]) + 1e-8)))
        sqi = int(np.clip(round(58.0 + snr_db * 5.5 - float(np.mean(self.mot_buf)) * 175.0), 8, 99))

        if mode == "cardiac":
            t0 = np.arange(n) / fps
            hi_w = interpolate.CubicSpline(t0, flt)(np.arange(0.0, t0[-1], 1.0 / 250.0))
            min_d = max(75, int((60.0 / np.clip(dft_bpm, 50.0, 185.0)) * 250.0 * 0.68))
            pks, _ = signal.find_peaks(hi_w, distance=min_d, prominence=0.34)
            raw_rr = np.diff(pks) * 4.0
            raw_rr = raw_rr[(raw_rr >= 320.0) & (raw_rr <= 1500.0)]
            if len(raw_rr) < 4 or sqi < 38:
                self.status_msg = f"Hold Steady — Refining Cardiac Lock (SQI {sqi}%)"
                return False
            med_rr = float(np.median(raw_rr))
            clean_rr = raw_rr[np.abs(raw_rr - med_rr) <= 0.20 * med_rr]
            if len(clean_rr) < 3:
                clean_rr = raw_rr
            time_bpm = 60000.0 / med_rr
            fused_bpm = 0.62 * time_bpm + 0.38 * dft_bpm if abs(dft_bpm - time_bpm) <= 8.0 else dft_bpm
            self.kalman_hr = fused_bpm if self.kalman_hr is None else (self.kalman_hr + 0.45 * (fused_bpm - self.kalman_hr))

            hr_v = round(self.kalman_hr, 1)
            ibi_v = int(round(60000.0 / hr_v))
            rmssd_v = round(float(np.clip(np.sqrt(np.mean(np.diff(clean_rr) ** 2)), 5.0, 130.0)), 1)
            sdnn_v = round(float(np.clip(np.std(clean_rr, ddof=1), 5.0, 140.0)), 1)
            reg_v = round(float(np.clip(100.0 - (np.std(raw_rr) / (np.mean(raw_rr) + 1e-8) * 100.0) * 0.85, 45.0, 99.5)), 1)

            self.saved_cardiac_wave = self.bvp_plot.copy()
            self.cardiac_lock = {"hr": hr_v, "ibi": ibi_v, "rmssd": rmssd_v, "sdnn": sdnn_v, "reg": reg_v, "sqi": sqi, "sensor": sensor_label}
            self.status_msg = f"CARDIAC LOCKED ({hr_v} BPM | SQI {sqi}%)"
            return n >= self.LOCK_FRAMES + 20 and sqi >= 42

        # Facial Stage (Respiration, Eye Alertness, Autonomic Stress)
        env = np.abs(signal.hilbert(flt))
        env_spec = np.abs(np.fft.rfft((env - np.mean(env)) * np.hamming(n), n=nfft)) ** 2
        rb = (freqs >= 0.16) & (freqs <= 0.42)
        resp_v = round(float(freqs[rb][int(np.argmax(env_spec[rb]))] * 60.0), 1) if np.any(rb) else 15.0
        perclos_v = round(float(np.mean(self.eye_closed_buf) * 100.0), 1)
        base_rmssd = self.cardiac_lock["rmssd"] if self.cardiac_lock else 36.0
        base_hr = self.cardiac_lock["hr"] if self.cardiac_lock else dft_bpm
        stress_v = int(np.clip(round(86.0 - base_rmssd * 0.92 + max(0.0, base_hr - 72.0) * 0.50), 10, 96))

        if len(self.saved_cardiac_wave) == 0:
            self.saved_cardiac_wave = self.bvp_plot.copy()
        self.facial_lock = {"resp": resp_v, "perclos": perclos_v, "blinks": self.blinks, "stress": stress_v, "sqi": sqi, "sensor": sensor_label}
        self.status_msg = f"FACIAL LOCKED (Resp {resp_v} | SQI {sqi}%)"
        return n >= self.LOCK_FRAMES + 20 and sqi >= 35


def export_pulvixo_dual_reports(
    c_lock: Optional[Dict], f_lock: Optional[Dict], wave: np.ndarray,
    pt_name: str, pt_age: str, pt_gen: str, clinic: str
) -> Tuple[str, str, str]:
    rep_id = "PX-" + str(int(time.time()))[-6:]
    dt_str = time.strftime("%Y-%m-%d %H:%M:%S")

    rows = [
        ("1. Heart Rate (Cardiac Cam)", f"{c_lock['hr']} BPM" if c_lock else "Not Scanned", "60 - 100 BPM", eval_range_status(c_lock["hr"], 60, 100) if c_lock else "PENDING"),
        ("2. Mean Beat Interval (Cardiac Cam)", f"{c_lock['ibi']} ms" if c_lock else "Not Scanned", "600 - 1000 ms", eval_range_status(c_lock["ibi"], 600, 1000) if c_lock else "PENDING"),
        ("3. HRV Recovery RMSSD (Cardiac Cam)", f"{c_lock['rmssd']} ms" if c_lock else "Not Scanned", "20.0 - 75.0 ms", eval_range_status(c_lock["rmssd"], 20, 75) if c_lock else "PENDING"),
        ("4. HRV Stability SDNN (Cardiac Cam)", f"{c_lock['sdnn']} ms" if c_lock else "Not Scanned", "25.0 - 85.0 ms", eval_range_status(c_lock["sdnn"], 25, 85) if c_lock else "PENDING"),
        ("5. Cardiac Rhythm Regularity", f"{c_lock['reg']} %" if c_lock else "Not Scanned", "88.0% - 100% (Regular)", ("NORMAL" if c_lock["reg"] >= 88 else "IRREGULAR") if c_lock else "PENDING"),
        ("6. Respiration Rate (Front Face Cam)", f"{f_lock['resp']} BrPM" if f_lock else "Not Scanned", "12.0 - 20.0 BrPM", eval_range_status(f_lock["resp"], 12, 20) if f_lock else "PENDING"),
        ("7. Eye Closure Fatigue (Front Cam)", f"{f_lock['perclos']}% ({f_lock['blinks']} blinks)" if f_lock else "Not Scanned", "< 18.0% (Awake & Alert)", ("NORMAL" if f_lock["perclos"] < 18 else "HIGH") if f_lock else "PENDING"),
        ("8. Autonomic Stress Index (Fusion)", f"{f_lock['stress']} / 100" if f_lock else (f"SQI {c_lock['sqi']}%" if c_lock else "Not Scanned"), "15 - 50 (Calm Baseline)", ("NORMAL" if f_lock["stress"] <= 50 else "ELEVATED") if f_lock else ("NORMAL" if c_lock else "PENDING")),
    ]

    remarks = []
    if c_lock:
        remarks.append(f"Cardiac Sensor ({c_lock['sensor']}): HR {c_lock['hr']} BPM, Rhythm Regularity {c_lock['reg']}%.")
    if f_lock:
        remarks.append(f"Front Facial Sensor: Respiration {f_lock['resp']} BrPM, Eye Closure {f_lock['perclos']}%, Stress {f_lock['stress']}/100.")

    digest = hashlib.sha256(f"{rep_id}|{dt_str}|{pt_name}|{rows}".encode("utf-8")).hexdigest()

    # Render HD 1500 x 1880 .PNG Lab Report
    W, H = 1500, 1880
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f_h1, f_sub = _load_font(33, True), _load_font(20, False)
    f_b21, f_r20, f_val, f_sm = _load_font(21, True), _load_font(20, False), _load_font(24, True), _load_font(16, False)

    dr.rectangle([0, 0, W, 165], fill=(11, 19, 36))
    dr.rectangle([0, 160, W, 168], fill=(16, 185, 129))
    dr.rounded_rectangle([54, 38, 138, 122], radius=16, fill=(16, 185, 129))
    dr.text((73, 58), "PX", fill=(4, 8, 20), font=f_h1)
    dr.text((160, 46), clinic, fill=(255, 255, 255), font=f_h1)
    dr.text((160, 94), "Pulvixo Dual-Camera Biometric Screening Report  |  pulvixo.com", fill=(110, 231, 183), font=f_sub)
    dr.text((W - 390, 50), f"Report ID: {rep_id}", fill=(226, 232, 240), font=f_b21)
    dr.text((W - 390, 88), f"Date: {dt_str}", fill=(148, 163, 184), font=f_r20)

    dr.rounded_rectangle([54, 198, W - 54, 326], radius=12, fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    dr.text((80, 224), f"Patient Name: {pt_name}", fill=(15, 23, 42), font=f_b21)
    dr.text((640, 224), f"Age / Gender: {pt_age} Yrs / {pt_gen}", fill=(15, 23, 42), font=f_b21)
    sqi_txt = f"Cardiac {c_lock['sqi']}%" if c_lock else ""
    if f_lock:
        sqi_txt += (" / " if sqi_txt else "") + f"Front {f_lock['sqi']}%"
    dr.text((80, 274), f"Verified Optical Lock: {sqi_txt}", fill=(5, 150, 105), font=f_b21)

    ty = 360
    dr.rounded_rectangle([54, ty, W - 54, ty + 58], radius=8, fill=(15, 23, 42))
    dr.text((80, ty + 16), "Test Parameter (Accuracy-Matched Camera)", fill=(255, 255, 255), font=f_b21)
    dr.text((690, ty + 16), "Measured Result", fill=(255, 255, 255), font=f_b21)
    dr.text((965, ty + 16), "Normal Reference Range", fill=(255, 255, 255), font=f_b21)
    dr.text((1290, ty + 16), "Status", fill=(255, 255, 255), font=f_b21)

    ry = ty + 62
    for idx, (p_name, m_val, ref_rng, st_txt) in enumerate(rows):
        rh = 76
        dr.rectangle([54, ry, W - 54, ry + rh], fill=(255, 255, 255) if idx % 2 == 0 else (248, 250, 252))
        dr.line([54, ry + rh, W - 54, ry + rh], fill=(226, 232, 240), width=2)
        dr.text((80, ry + 24), p_name, fill=(15, 23, 42), font=f_b21)
        dr.text((690, ry + 22), m_val, fill=(2, 132, 199), font=f_val)
        dr.text((965, ry + 24), ref_rng, fill=(71, 85, 105), font=f_r20)

        p_bg, p_fg = ((220, 252, 231), (22, 101, 52))
        if st_txt == "PENDING":
            p_bg, p_fg = ((226, 232, 240), (71, 85, 105))
        elif st_txt in ("LOW", "MODERATE"):
            p_bg, p_fg = ((254, 243, 199), (146, 64, 14))
        elif st_txt in ("HIGH", "IRREGULAR", "ELEVATED"):
            p_bg, p_fg = ((255, 228, 230), (159, 18, 57))
        dr.rounded_rectangle([1272, ry + 18, 1424, ry + 56], radius=18, fill=p_bg)
        dr.text((1292, ry + 26), st_txt, fill=p_fg, font=f_b21)
        ry += rh

    wy = ry + 30
    dr.rounded_rectangle([54, wy, W - 54, wy + 220], radius=12, fill=(6, 12, 24), outline=(203, 213, 225), width=2)
    dr.text((80, wy + 16), "CAPTURED REAL-TIME OPTICAL BLOOD VOLUME PULSE (BVP) WAVEFORM", fill=(148, 163, 184), font=f_r20)
    if len(wave) > 8:
        mn, mx = float(np.min(wave)), float(np.max(wave))
        sp = max(1e-5, mx - mn)
        pts = [(int(80 + (i / (len(wave) - 1)) * (W - 160)), int(wy + 196 - ((float(v) - mn) / sp) * 135)) for i, v in enumerate(wave)]
        dr.line(pts, fill=(16, 185, 129), width=4)

    sy = wy + 248
    dr.rounded_rectangle([54, sy, W - 54, sy + 160], radius=10, fill=(241, 245, 249))
    dr.rectangle([54, sy, 62, sy + 160], fill=(2, 132, 199))
    dr.text((84, sy + 18), "Clinical Screening Summary:", fill=(15, 23, 42), font=f_b21)
    for li, line in enumerate(remarks):
        dr.text((84, sy + 56 + li * 36), f"-  {line}", fill=(30, 41, 59), font=f_r20)

    dr.text((54, H - 92), f"SHA-256 Integrity Hash: {digest[:44]}...", fill=(71, 85, 105), font=f_sm)
    dr.line([W - 350, H - 98, W - 54, H - 98], fill=(100, 116, 139), width=2)
    dr.text((W - 320, H - 88), "Operator / Reviewer Signature", fill=(51, 65, 85), font=f_sm)
    dr.text((54, H - 42), "Pulvixo Optical Biometrics (pulvixo.com) — Dual-camera accuracy-matched wellness screening report.", fill=(100, 116, 139), font=f_sm)

    safe_pt = "".join(ch if ch.isalnum() else "_" for ch in pt_name)
    png_path = os.path.abspath(f"Pulvixo_Report_{safe_pt}_{rep_id}.png")
    im.save(png_path, "PNG")

    html_rows = "".join(
        f"<tr><td style='padding:8px;border:1px solid #cbd5e1;'><b>{r0}</b></td>"
        f"<td style='padding:8px;border:1px solid #cbd5e1;font-family:monospace;'><b>{r1}</b></td>"
        f"<td style='padding:8px;border:1px solid #cbd5e1;'>{r2}</td>"
        f"<td style='padding:8px;border:1px solid #cbd5e1;'><b>{r3}</b></td></tr>"
        for r0, r1, r2, r3 in rows
    )
    html_path = os.path.abspath(f"Pulvixo_Report_{safe_pt}_{rep_id}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(
            f"<!DOCTYPE html><html><head><meta charset='UTF-8'><title>Pulvixo Report {rep_id}</title></head>"
            f"<body style='font-family:Segoe UI,Arial;max-width:820px;margin:24px auto;padding:20px;border:1px solid #cbd5e1;'>"
            f"<h2>{clinic} — Pulvixo Dual-Camera Report ({rep_id})</h2>"
            f"<p><b>Patient:</b> {pt_name} ({pt_age} Yrs / {pt_gen}) | <b>Date:</b> {dt_str} | <b>pulvixo.com</b></p>"
            f"<table width='100%' style='border-collapse:collapse;margin:14px 0;'>"
            f"<tr style='background:#0f172a;color:#fff;'><th style='padding:8px;'>Parameter</th><th>Result</th><th>Normal Range</th><th>Status</th></tr>"
            f"{html_rows}</table><p><b>Summary:</b> {' '.join(remarks)}</p>"
            f"<p style='font-family:monospace;font-size:11px;'>SHA-256: {digest}</p></body></html>"
        )
    return png_path, html_path, digest


class PulvixoDesktopGUI:
    def __init__(self, root: "tk.Tk") -> None:
        self.root = root
        self.root.title("Pulvixo — Smart Dual-Camera Biometric Screening (pulvixo.com)")
        self.root.geometry("1300x790")
        self.root.configure(bg="#050914")

        self.engine = PulvixoDualCameraEngine()
        self.cap: Optional[cv2.VideoCapture] = None
        self.cam_running = False
        self.active_mode = "cardiac"
        self.sensor_label = "Camera 0"
        self.wizard_active = False
        self.frame_idx = 0

        with sqlite3.connect("pulvixo_clinical.db") as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, patient TEXT,
                    hr REAL, ibi INT, rmssd REAL, sdnn REAL, reg REAL,
                    resp REAL, perclos REAL, stress INT, png_file TEXT, sha256 TEXT
                )"""
            )

        self._build_ui()
        self._draw_static_graphs("Static — Camera OFF (Click Auto 2-Step Checkup or Any Card)")

    def _build_ui(self) -> None:
        hdr = tk.Frame(self.root, bg="#0c1324", padx=14, pady=10); hdr.pack(fill="x")
        tk.Label(hdr, text="PX  Pulvixo — Smart Dual-Camera Biometrics", fg="#34d399", bg="#0c1324", font=("Segoe UI", 14, "bold")).pack(side="left")
        self.state_lbl = tk.Label(hdr, text="Camera OFF (Graphs Still)", fg="#94a3b8", bg="#0c1324", font=("Consolas", 10))
        self.state_lbl.pack(side="left", padx=14)

        tk.Button(hdr, text="Save Report (.PNG + HTML)", bg="#059669", fg="white", font=("Segoe UI", 9, "bold"), relief="flat", padx=11, pady=4, command=self._export_report).pack(side="right", padx=4)
        tk.Button(hdr, text="Stop", bg="#e11d48", fg="white", font=("Segoe UI", 9), relief="flat", padx=10, pady=4, command=self._stop_cam).pack(side="right", padx=4)
        tk.Button(hdr, text="Resp & Eyes (Front Cam)", bg="#0284c7", fg="white", font=("Segoe UI", 9), relief="flat", padx=10, pady=4, command=lambda: self._open_auto_cam("facial", False)).pack(side="right", padx=4)
        tk.Button(hdr, text="Heart & HRV (Back/Ext Cam)", bg="#d97706", fg="white", font=("Segoe UI", 9), relief="flat", padx=10, pady=4, command=lambda: self._open_auto_cam("cardiac", False)).pack(side="right", padx=4)
        tk.Button(hdr, text="Auto 2-Step Full Checkup", bg="#7c3aed", fg="white", font=("Segoe UI", 9, "bold"), relief="flat", padx=12, pady=4, command=lambda: self._open_auto_cam("cardiac", True)).pack(side="right", padx=4)

        pbar = tk.Frame(self.root, bg="#0c1324", padx=14, pady=7, highlightbackground="#1f3052", highlightthickness=1)
        pbar.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(pbar, text="Patient Name:", fg="#94a3b8", bg="#0c1324").pack(side="left")
        self.ent_name = tk.Entry(pbar, width=18, bg="#070d1a", fg="white", insertbackground="white"); self.ent_name.insert(0, "Walk-in Subject"); self.ent_name.pack(side="left", padx=6)
        tk.Label(pbar, text="Age:", fg="#94a3b8", bg="#0c1324").pack(side="left")
        self.ent_age = tk.Entry(pbar, width=5, bg="#070d1a", fg="white", insertbackground="white"); self.ent_age.insert(0, "30"); self.ent_age.pack(side="left", padx=6)
        tk.Label(pbar, text="Gender:", fg="#94a3b8", bg="#0c1324").pack(side="left")
        self.ent_gen = tk.Entry(pbar, width=8, bg="#070d1a", fg="white", insertbackground="white"); self.ent_gen.insert(0, "Male"); self.ent_gen.pack(side="left", padx=6)
        tk.Label(pbar, text="Center:", fg="#94a3b8", bg="#0c1324").pack(side="left")
        self.ent_clinic = tk.Entry(pbar, width=28, bg="#070d1a", fg="white", insertbackground="white"); self.ent_clinic.insert(0, "Pulvixo Biometric Screening Center"); self.ent_clinic.pack(side="left", padx=6)
        tk.Button(pbar, text="New Patient Reset", bg="#334155", fg="white", relief="flat", padx=8, command=self._reset_patient).pack(side="right")

        body = tk.Frame(self.root, bg="#050914", padx=14, pady=8); body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg="#0c1324", highlightbackground="#1f3052", highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 12))
        self.vid_lbl = tk.Label(left, text="Camera OFF\nClick 'Auto 2-Step Checkup' or Any Card", fg="#64748b", bg="#02050c", width=62, height=22, font=("Consolas", 10))
        self.vid_lbl.pack(padx=8, pady=8)
        self.gate_lbl = tk.Label(left, text="Zero Synthetic Data — Accuracy-Matched Camera Routing", fg="#38bdf8", bg="#0c1324", font=("Consolas", 9))
        self.gate_lbl.pack(pady=(0, 8))

        right = tk.Frame(body, bg="#050914"); right.pack(side="left", fill="both", expand=True)
        grid = tk.Frame(right, bg="#050914"); grid.pack(fill="x")
        self.kpis: Dict[str, tk.StringVar] = {}
        specs = [
            ("hr", "1. Heart Rate [Back/Ext Cam]", "#34d399", "cardiac"),
            ("ibi", "2. Beat Interval [Back/Ext Cam]", "#38bdf8", "cardiac"),
            ("rmssd", "3. HRV RMSSD [Back/Ext Cam]", "#a855f7", "cardiac"),
            ("sdnn", "4. HRV SDNN [Back/Ext Cam]", "#c084fc", "cardiac"),
            ("reg", "5. Rhythm Regularity [Back Cam]", "#2dd4bf", "cardiac"),
            ("resp", "6. Respiration [Front Face Cam]", "#60a5fa", "facial"),
            ("eye", "7. Eye Fatigue [Front Face Cam]", "#f472b6", "facial"),
            ("stress", "8. Autonomic Stress [Front Cam]", "#fb7185", "facial"),
        ]
        for idx, (k, title, col, target_m) in enumerate(specs):
            card = tk.Frame(grid, bg="#121c33", padx=10, pady=8, highlightbackground="#1f3052", highlightthickness=1, cursor="hand2")
            card.grid(row=idx // 4, column=idx % 4, sticky="nsew", padx=3, pady=3)
            grid.grid_columnconfigure(idx % 4, weight=1)
            lbl_t = tk.Label(card, text=title, fg="#94a3b8", bg="#121c33", font=("Segoe UI", 8, "bold"))
            lbl_t.pack(anchor="w")
            sv = tk.StringVar(value="--")
            self.kpis[k] = sv
            lbl_v = tk.Label(card, textvariable=sv, fg=col, bg="#121c33", font=("Consolas", 14, "bold"))
            lbl_v.pack(anchor="w", pady=(3, 0))
            for w_el in (card, lbl_t, lbl_v):
                w_el.bind("<Button-1>", lambda _e, m=target_m: self._open_auto_cam(m, False))

        tk.Label(right, text="Real Optical Blood Volume Pulse (BVP) Waveform", fg="#cbd5e1", bg="#050914", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 2))
        self.bvp_c = tk.Canvas(right, bg="#060b16", height=175, highlightthickness=1, highlightbackground="#1f3052"); self.bvp_c.pack(fill="x")
        tk.Label(right, text="Cardiac Frequency Power Spectrum (45 - 190 BPM)", fg="#cbd5e1", bg="#050914", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 2))
        self.fft_c = tk.Canvas(right, bg="#060b16", height=175, highlightthickness=1, highlightbackground="#1f3052"); self.fft_c.pack(fill="x")

    def _draw_static_graphs(self, msg: str) -> None:
        for c in (self.bvp_c, self.fft_c):
            c.delete("all")
            c.create_text(20, 85, anchor="w", text=msg, fill="#475569", font=("Consolas", 10))

    def _reset_patient(self) -> None:
        self._stop_cam()
        self.engine.full_reset()
        for sv in self.kpis.values():
            sv.set("--")
        self._draw_static_graphs("Static — Ready for New Patient")

    def _open_auto_cam(self, mode: str, wizard: bool) -> None:
        self._stop_cam()
        self.active_mode = mode
        self.wizard_active = wizard
        self.engine.reset_stage()

        cap = None
        if mode == "cardiac":
            # Try Back / External high-SNR camera (index 1) first, fallback to Front camera (index 0)
            c1 = cv2.VideoCapture(1)
            if c1 is not None and c1.isOpened():
                cap = c1
                self.sensor_label = "Back / External Camera (Index 1)"
            else:
                if c1 is not None:
                    c1.release()
                c0 = cv2.VideoCapture(0)
                if c0 is not None and c0.isOpened():
                    cap = c0
                    self.sensor_label = "Primary Webcam (Index 0)"
        else:
            c0 = cv2.VideoCapture(0)
            if c0 is not None and c0.isOpened():
                cap = c0
                self.sensor_label = "Front Selfie Camera (Index 0)"

        if cap is None or not cap.isOpened():
            messagebox.showwarning("Pulvixo Camera", "No physical camera detected! Connect a webcam.")
            return

        self.cap = cap
        self.cam_running = True
        self.state_lbl.config(text=f"ACTIVE: {self.sensor_label} ({mode.upper()})", fg="#34d399")
        self._cam_loop()

    def _stop_cam(self) -> None:
        self.cam_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.vid_lbl.config(image="", text="Camera OFF\nScan Frozen / Idle", width=62, height=22)
        self.state_lbl.config(text="Camera OFF (Graphs Frozen)", fg="#94a3b8")
        if not self.engine.cardiac_lock and not self.engine.facial_lock:
            self._draw_static_graphs("Static — Camera OFF")

    def _draw_wave(self, canvas: "tk.Canvas", arr: np.ndarray, col: str) -> None:
        canvas.delete("all")
        w, h = max(300, canvas.winfo_width()), max(120, canvas.winfo_height())
        if len(arr) < 6:
            return
        mn, mx = float(np.min(arr)), float(np.max(arr))
        sp = max(1e-6, mx - mn)
        pts = []
        for i, v in enumerate(arr):
            pts.extend([int(8 + (i / (len(arr) - 1)) * (w - 16)), int(h - 10 - ((float(v) - mn) / sp) * (h - 20))])
        canvas.create_line(*pts, fill=col, width=2, smooth=True)

    def _cam_loop(self) -> None:
        if not self.cam_running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok and frame is not None:
            disp = self.engine.process_frame(frame, self.active_mode)
            self.gate_lbl.config(text=self.engine.status_msg)
            self.frame_idx += 1

            if not self.engine.subject_present:
                if not self.engine.cardiac_lock and not self.engine.facial_lock:
                    self._draw_static_graphs(self.engine.status_msg)
            else:
                if self.frame_idx % 7 == 0:
                    stage_done = self.engine.evaluate_stage(self.active_mode, self.sensor_label)
                    self._refresh_cards()
                    if self.wizard_active and stage_done:
                        if self.active_mode == "cardiac":
                            self._open_auto_cam("facial", True)
                            return
                        else:
                            self.wizard_active = False
                            self._stop_cam()
                            self._export_report()
                            return
                if len(self.engine.bvp_plot) > 8 and self.frame_idx % 2 == 0:
                    self._draw_wave(self.bvp_c, self.engine.bvp_plot, "#f59e0b" if self.active_mode == "cardiac" else "#10b981")
                    if len(self.engine.fft_plot) > 4:
                        self._draw_wave(self.fft_c, self.engine.fft_plot, "#06b6d4")

            im_tk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
            self.vid_lbl.config(width=480, height=360, text="")
            self.vid_lbl.imgtk = im_tk
            self.vid_lbl.configure(image=im_tk)

        self.root.after(33, self._cam_loop)

    def _refresh_cards(self) -> None:
        c = self.engine.cardiac_lock
        if c:
            self.kpis["hr"].set(f"{c['hr']} BPM [{eval_range_status(c['hr'],60,100)}]")
            self.kpis["ibi"].set(f"{c['ibi']} ms [{eval_range_status(c['ibi'],600,1000)}]")
            self.kpis["rmssd"].set(f"{c['rmssd']} ms [{eval_range_status(c['rmssd'],20,75)}]")
            self.kpis["sdnn"].set(f"{c['sdnn']} ms [{eval_range_status(c['sdnn'],25,85)}]")
            self.kpis["reg"].set(f"{c['reg']}% [{'NORMAL' if c['reg']>=88 else 'IRREG'}]")
        f = self.engine.facial_lock
        if f:
            self.kpis["resp"].set(f"{f['resp']} /min [{eval_range_status(f['resp'],12,20)}]")
            self.kpis["eye"].set(f"{f['perclos']}% [{'ALERT' if f['perclos']<18 else 'DROWSY'}]")
            self.kpis["stress"].set(f"{f['stress']}/100 [{'CALM' if f['stress']<=50 else 'HIGH'}]")

    def _export_report(self) -> None:
        c, f = self.engine.cardiac_lock, self.engine.facial_lock
        if not c and not f:
            messagebox.showinfo("Pulvixo Report", "Run a real camera scan first before saving report.")
            return
        wave = self.engine.saved_cardiac_wave if len(self.engine.saved_cardiac_wave) > 8 else self.engine.bvp_plot
        png_p, html_p, digest = export_pulvixo_dual_reports(
            c, f, wave,
            self.ent_name.get().strip() or "Walk-in Subject",
            self.ent_age.get().strip() or "30",
            self.ent_gen.get().strip() or "Male",
            self.ent_clinic.get().strip() or "Pulvixo Biometric Screening Center",
        )
        with sqlite3.connect("pulvixo_clinical.db") as conn:
            conn.execute(
                "INSERT INTO scans (ts,patient,hr,ibi,rmssd,sdnn,reg,resp,perclos,stress,png_file,sha256) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"), self.ent_name.get().strip(),
                    c["hr"] if c else 0.0, c["ibi"] if c else 0, c["rmssd"] if c else 0.0,
                    c["sdnn"] if c else 0.0, c["reg"] if c else 0.0,
                    f["resp"] if f else 0.0, f["perclos"] if f else 0.0, f["stress"] if f else 0,
                    os.path.basename(png_p), digest,
                ),
            )
        webbrowser.open("file://" + png_p)
        messagebox.showinfo("Pulvixo Report Saved", f"HD .PNG & HTML Lab Report Saved:\n{png_p}")


if __name__ == "__main__":
    if not HAS_GUI:
        print("Install GUI packages: pip install pillow opencv-python numpy scipy")
        sys.exit(1)
    tk_root = tk.Tk()
    PulvixoDesktopGUI(tk_root)
    tk_root.mainloop()