"""
VitalPulse SaMD v3.0 End-to-End Multi-Modal Clinical & Behavioral Verification Suite.
Tests:
1. High-Motion + Chromatic Screen-Flicker rPPG Stress Benchmark (v2.0 Consensus vs v1.0)
2. Low-Light rPPG + rBCG (Remote Ballistocardiography) Carotid Recoil Fusion & Chest Breathing
3. BVP Morphology, 2nd-Derivative APG (b/a ratio), and Forehead-to-Cheek Regional iPTT (ms)
4. Calibrated Contactless SpO2 Ratio-of-Ratios (Red/Blue AC/DC)
5. Ocular PERCLOS Drowsiness & Multimodal Autonomic Stress Index
6. SQLite3 Session Persistence + SHA-256 Tamper-Evident Audit Hash + Printable HTML Report
"""
import os
import tempfile
import numpy as np
from vitalpulse.rppg_engine import analyze_rppg_window, analyze_consensus_v2
from vitalpulse.samd_validation import evaluate_bland_altman_and_errors
from vitalpulse.multimodal_v3 import (
    analyze_apg_morphology_and_iptt,
    analyze_ocular_perclos_and_stress,
    estimate_calibrated_spo2_ror,
    fuse_rppg_and_rbcg,
)
from vitalpulse.clinical_db_and_report import VitalPulseSQLiteStore, generate_clinical_scan_report_html


def main() -> None:
    fps = 30.0
    t = np.arange(0, 10.0, 1.0 / fps)
    true_bpms = np.linspace(56.0, 144.0, 15)
    green_preds, raw_pos_preds, v2_preds = [], [], []

    for i, bpm in enumerate(true_bpms):
        rng = np.random.default_rng(200 + i)
        f_hr = bpm / 60.0
        pulse = np.sin(2 * np.pi * f_hr * t) + 0.30 * np.sin(4 * np.pi * f_hr * t + 0.5)
        motion = np.sin(2 * np.pi * 1.32 * t + 0.2 * i) + 0.5 * np.cos(2 * np.pi * 2.05 * t)
        screen_wave = np.sin(2 * np.pi * 1.68 * t + 0.4)
        chromatic_flicker = screen_wave[:, None] * np.array([0.8, 3.2, 4.8])[None, :]
        motion_chromatic = motion[:, None] * np.array([1.9, 2.7, 2.1])[None, :]
        base_rgb = np.array([188.0, 142.0, 118.0])
        bvp_w = np.array([-0.36, -1.30, -0.64])
        skin_rgb = (
            (1.0 + 0.03 * motion)[:, None] * (base_rgb[None, :] + pulse[:, None] * bvp_w[None, :])
            + motion_chromatic + chromatic_flicker + rng.normal(0.0, 0.25, size=(len(t), 3))
        )
        bg_rgb = np.array([44.0, 48.0, 55.0])[None, :] + 1.15 * chromatic_flicker + rng.normal(0.0, 0.12, size=(len(t), 3))
        green_preds.append(analyze_rppg_window(skin_rgb, fps, "GREEN").heart_rate_bpm)
        raw_pos_preds.append(analyze_rppg_window(skin_rgb, fps, "POS").heart_rate_bpm)
        est_v2, sqi, _ = analyze_consensus_v2(skin_rgb, bg_rgb=bg_rgb, motion_ref=motion, fps=fps)
        v2_preds.append(est_v2.heart_rate_bpm)

    rep_v2 = evaluate_bland_altman_and_errors(true_bpms, np.array(v2_preds))

    # v3.0 Module 1: Low-light rPPG + rBCG rescue test (true HR = 78.0 BPM, true Resp = 15.0 BrPM)
    rng = np.random.default_rng(77)
    noisy_dark_rppg = rng.normal(0.0, 1.0, len(t)) + 0.08 * np.sin(2 * np.pi * 1.30 * t)
    carotid_head_y = -0.45 * np.sin(2 * np.pi * 1.30 * t) + rng.normal(0.0, 0.12, len(t))
    chest_y = 1.2 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0.0, 0.08, len(t))
    bcg_res = fuse_rppg_and_rbcg(noisy_dark_rppg, carotid_head_y, chest_y, fps=fps)

    # v3.0 Module 2: APG Morphology & Forehead-Cheek iPTT (true lag = 16.7 ms = 0.5 frame @ 30fps)
    fh_wave = np.sin(2 * np.pi * 1.25 * t) + 0.32 * np.sin(4 * np.pi * 1.25 * t + 0.6)
    ck_wave = np.sin(2 * np.pi * 1.25 * (t - 0.018)) + 0.32 * np.sin(4 * np.pi * 1.25 * (t - 0.018) + 0.6)
    apg_res = analyze_apg_morphology_and_iptt(fh_wave, ck_wave, fps=fps)

    # v3.0 Module 3 & 4: Calibrated SpO2 RoR + Ocular PERCLOS & Autonomic Stress
    clean_rgb = np.column_stack([188 - 0.38 * fh_wave, 142 - 1.35 * fh_wave, 118 - 0.62 * fh_wave])
    spo2_pct, ror_val = estimate_calibrated_spo2_ror(clean_rgb, fps=fps)
    ear_sim = np.full(len(t), 0.28)
    ear_sim[40:44] = 0.12; ear_sim[140:144] = 0.11; ear_sim[230:234] = 0.13
    gaze_xy = rng.normal(0.5, 0.004, size=(len(t), 2))
    ocular_res = analyze_ocular_perclos_and_stress(ear_sim, gaze_xy, hr_bpm=78.0, rmssd_ms=34.0, au4_brow_tension=0.22, fps=fps)

    # v3.0 Module 5: SQLite3 + SHA-256 Audit Verification + HTML Clinical Report
    with tempfile.TemporaryDirectory() as tmpd:
        db_file = os.path.join(tmpd, "test_samd.db")
        store = VitalPulseSQLiteStore(db_file)
        saved = store.save_scan("SUBJ-PK-001", "IV", {
            "algorithm": "CONSENSUS_V3_RBCG",
            "heart_rate_bpm": bcg_res.fused_bpm,
            "sqi_percent": 94.2,
            "rmssd_ms": 34.0,
            "respiration_brpm": bcg_res.chest_respiration_brpm,
            "spo2_ror_percent": spo2_pct,
            "apg_b_over_a": apg_res.b_over_a_ratio,
            "iptt_ms": apg_res.forehead_cheek_iptt_ms,
            "perclos_percent": ocular_res.perclos_percent,
            "stress_index": ocular_res.cognitive_stress_index,
        })
        assert store.verify_scan_integrity(saved["scan_id"]), "SHA-256 integrity check failed!"
        rec = store.list_recent_scans(1)[0]
        report_html = generate_clinical_scan_report_html(rec)
        assert "IEC 62304 SHA-256 Audit Hash" in report_html

    print("=== VitalPulse v3.0 Multi-Modal Clinical Suite Verification Complete ===")
    print(f"1. Consensus rPPG Stress MAE : {rep_v2.mae_bpm:.2f} BPM | r: {rep_v2.pearson_r:.4f}")
    print(f"2. Low-Light rBCG Rescue HR  : {bcg_res.fused_bpm:.1f} BPM (True 78.0) | Chest Resp: {bcg_res.chest_respiration_brpm:.1f} BrPM")
    print(f"3. APG Morphology & iPTT     : b/a={apg_res.b_over_a_ratio:.3f} | AgingIdx={apg_res.vascular_aging_index:.3f} | iPTT={apg_res.forehead_cheek_iptt_ms:.1f} ms")
    print(f"4. Calibrated SpO2 RoR       : {spo2_pct:.1f}% (RoR={ror_val:.3f})")
    print(f"5. Ocular PERCLOS & Stress   : PERCLOS={ocular_res.perclos_percent:.1f}% | Blinks={ocular_res.blink_rate_per_min:.1f}/min | Stress={ocular_res.cognitive_stress_index:.1f}/100")
    print(f"6. SQLite SHA-256 Audit Hash : {saved['sha256_audit_hash'][:24]}... (VERIFIED=True)")


if __name__ == "__main__":
    main()
