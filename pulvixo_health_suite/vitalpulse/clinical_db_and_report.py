"""
Module 6 (Pulvixo v4.0): IEC 62304 Traceable SQLite3 Session Database & High-Accuracy Lab Report Generator
- Stores multi-subject scan sessions with Fitzpatrick skin-tone stratification (I-VI)
- Computes tamper-evident SHA-256 cryptographic audit hashes over canonical JSON records
- Exports Lab-Style Printable HTML/PDF and WhatsApp-ready PNG reports containing ONLY high-accuracy metrics.
"""
from datetime import datetime, timezone
import hashlib
import html
import json
import sqlite3
from typing import Any, Dict, List


class VitalPulseSQLiteStore:
    """SQLite3 persistence store with SHA-256 record integrity hashing."""

    def __init__(self, db_path: str = "pulvixo_sessions.db") -> None:
        self.db_path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS clinical_scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_utc TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    fitzpatrick_type TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    heart_rate_bpm REAL NOT NULL,
                    sqi_percent REAL NOT NULL,
                    rmssd_ms REAL NOT NULL,
                    respiration_brpm REAL NOT NULL,
                    perclos_percent REAL NOT NULL,
                    stress_index REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    sha256_audit_hash TEXT NOT NULL
                )
            """)
            conn.commit()

    @staticmethod
    def compute_sha256_hash(record_payload: Dict[str, Any]) -> str:
        canonical = json.dumps(record_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save_scan(
        self,
        subject_id: str,
        fitzpatrick_type: str,
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        envelope = {
            "created_utc": ts,
            "subject_id": subject_id,
            "fitzpatrick_type": fitzpatrick_type,
            "software_version": "Pulvixo v4.0 High-Accuracy",
            "metrics": metrics,
        }
        audit_hash = self.compute_sha256_hash(envelope)
        payload_str = json.dumps(envelope, sort_keys=True)

        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO clinical_scans (
                    created_utc, subject_id, fitzpatrick_type, algorithm,
                    heart_rate_bpm, sqi_percent, rmssd_ms, respiration_brpm,
                    perclos_percent, stress_index, payload_json, sha256_audit_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    subject_id,
                    fitzpatrick_type,
                    str(metrics.get("algorithm", "PULVIXO_V4")),
                    float(metrics.get("heart_rate_bpm", 0.0)),
                    float(metrics.get("sqi_percent", 0.0)),
                    float(metrics.get("rmssd_ms", 0.0)),
                    float(metrics.get("respiration_brpm", 0.0)),
                    float(metrics.get("perclos_percent", 0.0)),
                    float(metrics.get("stress_index", 0.0)),
                    payload_str,
                    audit_hash,
                ),
            )
            scan_id = int(cur.lastrowid)
            conn.commit()

        return {"scan_id": scan_id, "created_utc": ts, "sha256_audit_hash": audit_hash}

    def verify_scan_integrity(self, scan_id: int) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json, sha256_audit_hash FROM clinical_scans WHERE id = ?",
                (scan_id,),
            ).fetchone()
            if not row:
                return False
            payload = json.loads(row[0])
            return self.compute_sha256_hash(payload) == row[1]

    def list_recent_scans(self, limit: int = 25) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, created_utc, subject_id, fitzpatrick_type, algorithm, heart_rate_bpm, "
                "sqi_percent, rmssd_ms, respiration_brpm, perclos_percent, stress_index, "
                "payload_json, sha256_audit_hash FROM clinical_scans ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    p = json.loads(d.get("payload_json", "{}"))
                    for k, v in p.get("metrics", {}).items():
                        d.setdefault(k, v)
                except Exception:
                    pass
                out.append(d)
            return out


def _evaluate_lab_status(value: float, low: float | None, high: float | None) -> tuple[str, str]:
    if low is not None and value < low:
        return ("Low", "st-low")
    if high is not None and value > high:
        return ("High", "st-high")
    return ("Normal", "st-ok")


def _extract_v4_rows(scan_record: Dict[str, Any]) -> List[tuple]:
    def _f(key: str, default: float = 0.0) -> float:
        try:
            return float(scan_record.get(key, default))
        except (TypeError, ValueError):
            return default

    hr = _f("heart_rate_bpm", 0.0)
    hr_zone = str(scan_record.get("hr_zone", "Resting Normal"))
    mean_ibi = _f("mean_ibi_ms", round(60000.0 / hr, 1) if hr > 30 else 0.0)
    rmssd = _f("rmssd_ms", 0.0)
    pnn50 = _f("pnn50_percent", 0.0)
    reg = _f("rhythm_regularity_percent", 0.0)
    resp = _f("respiration_brpm", 0.0)
    blinks = _f("blink_rate_per_min", 0.0)
    perclos = _f("perclos_percent", 0.0)
    posture = str(scan_record.get("head_posture", "Aligned / Good"))
    stillness = _f("stillness_percent", 0.0)
    lighting = str(scan_record.get("lighting_status", "Optimal"))
    sqi = _f("sqi_percent", 0.0)

    hr_st, hr_cls = _evaluate_lab_status(hr, 60.0, 100.0)
    ibi_st, ibi_cls = _evaluate_lab_status(mean_ibi, 600.0, 1000.0)
    hrv_st, hrv_cls = _evaluate_lab_status(rmssd, 20.0, 70.0)
    pnn_st, pnn_cls = ("Good", "st-ok") if pnn50 >= 10.0 else ("Low HRV", "st-warn")
    reg_st, reg_cls = ("Steady", "st-ok") if reg >= 80.0 else (("Fair", "st-warn") if reg >= 65.0 else ("Irregular", "st-high"))
    resp_st, resp_cls = _evaluate_lab_status(resp, 12.0, 20.0)
    eye_st, eye_cls = ("Alert", "st-ok") if perclos <= 15.0 else ("Drowsy Alert", "st-high")
    pos_st, pos_cls = ("Good", "st-ok") if "Aligned" in posture else ("Adjust Pose", "st-warn")
    stl_st, stl_cls = ("Stable", "st-ok") if stillness >= 75.0 else ("Moving", "st-warn")
    lgt_st, lgt_cls = ("Optimal", "st-ok") if (lighting == "Optimal" and sqi >= 70.0) else ("Check Light", "st-warn")

    return [
        ("Heart Rate & Zone", f"{hr:.1f} BPM ({hr_zone})", "60 - 100 BPM", hr_st, hr_cls),
        ("Mean Beat Interval (IBI)", f"{mean_ibi:.1f} ms", "600 - 1000 ms", ibi_st, ibi_cls),
        ("HRV (RMSSD)", f"{rmssd:.1f} ms", "20 - 70 ms", hrv_st, hrv_cls),
        ("HRV (pNN50)", f"{pnn50:.1f} %", ">= 10 %", pnn_st, pnn_cls),
        ("Pulse Rhythm Regularity", f"{reg:.1f} %", ">= 80 %", reg_st, reg_cls),
        ("Respiration Rate", f"{resp:.1f} BrPM", "12 - 20 BrPM", resp_st, resp_cls),
        ("Blink Rate & PERCLOS", f"{blinks:.1f}/m | {perclos:.1f}%", "10-20/m | <15%", eye_st, eye_cls),
        ("Head Posture Ergonomics", posture, "Aligned", pos_st, pos_cls),
        ("Stillness / Motion Score", f"{stillness:.1f} %", ">= 75 %", stl_st, stl_cls),
        ("Lighting & Signal (SQI)", f"{lighting} | {sqi:.1f}%", "Optimal | >=70%", lgt_st, lgt_cls),
    ]


def generate_clinical_scan_report_html(scan_record: Dict[str, Any]) -> str:
    """Generates a print-ready High-Accuracy Lab-Style HTML Report."""
    esc = lambda v: html.escape(str(v))
    rows = _extract_v4_rows(scan_record)
    rows_html = "\n".join(
        f'<tr><td><strong>{esc(p)}</strong></td><td class="num">{esc(v)}</td>'
        f'<td class="range">{esc(r)}</td><td class="status-cell"><span class="badge {c}">{esc(s)}</span></td></tr>'
        for p, v, r, s, c in rows
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Pulvixo v4.0 High-Accuracy Lab Report — {esc(scan_record.get('subject_id', 'FAMILY-01'))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; color: #0f172a; max-width: 880px; margin: 24px auto; padding: 24px; line-height: 1.5; background: #ffffff; }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 3px solid #0f172a; padding-bottom: 12px; margin-bottom: 18px; }}
  h1 {{ font-size: 21px; margin: 0 0 4px; color: #0f172a; }}
  .subtitle {{ font-size: 12px; color: #475569; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 14px; font-size: 12px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 18px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 9px 10px; text-align: left; }}
  th {{ background: #0f172a; color: #ffffff; font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.4px; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  .num {{ text-align: right; font-family: monospace; font-weight: 700; font-size: 13.5px; }}
  .range {{ text-align: center; font-family: monospace; color: #475569; font-size: 12px; }}
  .status-cell {{ text-align: center; }}
  .badge {{ display: inline-block; padding: 2px 9px; border-radius: 99px; font-size: 11px; font-weight: 700; }}
  .st-ok {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .st-warn {{ background: #fef9c3; color: #854d0e; border: 1px solid #fde047; }}
  .st-low {{ background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }}
  .st-high {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
  .hash {{ font-family: monospace; font-size: 11px; background: #f8fafc; border: 1px solid #cbd5e1; padding: 9px 12px; border-radius: 6px; word-break: break-all; }}
  .disc {{ font-size: 11px; color: #64748b; margin-top: 14px; border-top: 1px solid #e2e8f0; padding-top: 10px; }}
  .print-btn {{ background: #0f172a; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; }}
  @media print {{ .print-btn {{ display: none; }} body {{ margin: 0; padding: 12px; }} }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Pulvixo v4.0 — High-Accuracy Biometric Lab Report</h1>
      <div class="subtitle">Camera-Verified Optical rPPG, HRV, Ocular &amp; Ergonomic Telemetry  |  pulvixo.com</div>
    </div>
    <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
  </div>
  <div class="meta-grid">
    <div><strong>Client Name:</strong> {esc(scan_record.get('subject_id'))}</div>
    <div><strong>Fitzpatrick Type:</strong> {esc(scan_record.get('fitzpatrick_type'))}</div>
    <div><strong>Date / Time (UTC):</strong> {esc(scan_record.get('created_utc'))}</div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Biometric Parameter</th>
        <th style="text-align:right">Result</th>
        <th style="text-align:center">Normal Range</th>
        <th style="text-align:center">Status</th>
      </tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
  <div class="hash"><strong>IEC 62304 SHA-256 Audit Hash:</strong> {esc(scan_record.get('sha256_audit_hash'))}</div>
  <div class="disc">
    <strong>Wellness Notice:</strong> Generated by Pulvixo v4.0 using high-accuracy camera-verified metrics (unreliable camera SpO2/BP proxies removed).
    For personal &amp; family wellness tracking; confirm abnormal readings with a certified clinical device.
  </div>
</body>
</html>"""


def generate_clinical_scan_report_png(scan_record: Dict[str, Any], out_path: str) -> str:
    """Generates a high-resolution, WhatsApp-ready Lab-Style PNG report using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    def _load_font(size: int, bold: bool = False):
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        for path in candidates:
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
        return ImageFont.load_default()

    W, H = 1040, 1340
    img = Image.new("RGB", (W, H), "#ffffff")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(29, bold=True)
    f_sub = _load_font(16, bold=False)
    f_sec = _load_font(16, bold=True)
    f_th = _load_font(15, bold=True)
    f_td = _load_font(15, bold=False)
    f_td_b = _load_font(15, bold=True)
    f_badge = _load_font(14, bold=True)
    f_small = _load_font(13, bold=False)

    draw.rectangle([0, 0, W, 126], fill="#0f172a")
    draw.text((44, 28), "PULVIXO v4.0 — High-Accuracy Wellness Lab Report", fill="#34d399", font=f_title)
    draw.text((44, 72), "Camera-Verified Optical rPPG, HRV, Ocular & Ergonomic Telemetry  |  pulvixo.com", fill="#cbd5e1", font=f_sub)

    draw.rounded_rectangle([44, 150, W - 44, 218], radius=10, fill="#f8fafc", outline="#cbd5e1", width=2)
    subj = str(scan_record.get("subject_id", "FAMILY-001"))
    fitz = str(scan_record.get("fitzpatrick_type", "IV"))
    ts = str(scan_record.get("created_utc", ""))
    draw.text((64, 172), f"Client Name: {subj}", fill="#0f172a", font=f_sec)
    draw.text((380, 172), f"Skin Type: {fitz}", fill="#0f172a", font=f_sec)
    draw.text((620, 172), f"UTC: {ts}", fill="#0f172a", font=f_sec)

    rows = _extract_v4_rows(scan_record)
    badge_colors = {
        "st-ok": ("#dcfce7", "#166534", "#86efac"),
        "st-warn": ("#fef9c3", "#854d0e", "#fde047"),
        "st-low": ("#dbeafe", "#1e40af", "#93c5fd"),
        "st-high": ("#fee2e2", "#991b1b", "#fca5a5"),
    }

    y = 244
    draw.rectangle([44, y, W - 44, y + 46], fill="#0f172a")
    draw.text((64, y + 14), "BIOMETRIC PARAMETER", fill="#ffffff", font=f_th)
    draw.text((360, y + 14), "RESULT", fill="#ffffff", font=f_th)
    draw.text((620, y + 14), "NORMAL RANGE", fill="#ffffff", font=f_th)
    draw.text((825, y + 14), "STATUS", fill="#ffffff", font=f_th)
    y += 46

    row_h = 72
    for idx, (param, val, rng, st_txt, st_cls) in enumerate(rows):
        bg = "#f8fafc" if idx % 2 == 1 else "#ffffff"
        draw.rectangle([44, y, W - 44, y + row_h], fill=bg, outline="#e2e8f0", width=1)
        draw.text((64, y + 24), param, fill="#0f172a", font=f_td_b)
        draw.text((360, y + 24), val, fill="#0f172a", font=f_td_b)
        draw.text((620, y + 24), rng, fill="#475569", font=f_td)

        bg_c, fg_c, bd_c = badge_colors.get(st_cls, ("#e2e8f0", "#0f172a", "#cbd5e1"))
        draw.rounded_rectangle([808, y + 18, W - 62, y + 54], radius=16, fill=bg_c, outline=bd_c, width=2)
        draw.text((824, y + 27), st_txt, fill=fg_c, font=f_badge)
        y += row_h

    y += 26
    audit_hash = str(scan_record.get("sha256_audit_hash", ""))
    draw.rounded_rectangle([44, y, W - 44, y + 72], radius=8, fill="#f8fafc", outline="#cbd5e1", width=2)
    draw.text((64, y + 14), "IEC 62304 SHA-256 Audit Hash:", fill="#0f172a", font=f_th)
    draw.text((64, y + 40), audit_hash[:78], fill="#475569", font=f_small)

    y += 96
    draw.text((44, y), "Wellness Notice: Pulvixo v4.0 uses high-accuracy camera-verified metrics (experimental SpO2/BP proxies removed).", fill="#64748b", font=f_small)
    draw.text((44, y + 22), "For personal & family wellness tracking; always confirm abnormal readings with a certified clinical device.", fill="#64748b", font=f_small)

    img.save(out_path, format="PNG")
    return out_path
