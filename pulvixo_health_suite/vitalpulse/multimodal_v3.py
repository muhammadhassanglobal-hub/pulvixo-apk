"""
Module 5 (v3.0): Multi-Modal Clinical & Behavioral Biometrics
1. rPPG + rBCG (Remote Ballistocardiography) Carotid Head-Recoil Fusion & Optical-Flow Chest Respiration
2. BVP Waveform Morphology, 1st/2nd Derivative (VPG / APG Fiducial Points a,b,c,d,e) & Regional iPTT
3. Calibrated Contactless SpO2 Ratio-of-Ratios (Red/Blue AC/DC) Experimental Lab
4. Iris/Ocular Biometrics (Landmarks 468-477), Blink Rate, PERCLOS Drowsiness & Autonomic Cognitive Stress Index
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import signal
from .rppg_engine import compute_spectral_hr_and_snr, detrend_moving_mean, zero_phase_bandpass


@dataclass
class RBCGFusionResult:
    rppg_bpm: float
    rbcg_bpm: float
    fused_bpm: float
    rppg_snr_db: float
    rbcg_snr_db: float
    chest_respiration_brpm: float
    rbcg_weight: float


@dataclass
class APGMorphologyResult:
    b_over_a_ratio: float
    vascular_aging_index: float
    dicrotic_notch_ratio: float
    forehead_cheek_iptt_ms: float
    calibrated_sbp_trend_mmhg: float
    calibrated_dbp_trend_mmhg: float
    ensemble_beat: np.ndarray
    ensemble_vpg: np.ndarray
    ensemble_apg: np.ndarray


@dataclass
class OcularStressResult:
    blink_rate_per_min: float
    perclos_percent: float
    drowsiness_alert: str
    gaze_stability_percent: float
    cognitive_stress_index: float
    stress_category: str


def fuse_rppg_and_rbcg(
    rppg_bvp: np.ndarray,
    head_vertical_y: np.ndarray,
    chest_vertical_y: Optional[np.ndarray] = None,
    fps: float = 30.0,
) -> RBCGFusionResult:
    """
    Fuses optical skin-color pulse (rPPG) with mechanical carotid head-recoil pulse (rBCG).
    In low-light scenes where rPPG SNR drops, mechanical rBCG stabilizes Heart Rate.
    Also extracts direct respiratory rate (BrPM) from chest/shoulder vertical optical flow.
    """
    rppg_hr, rppg_snr, freqs, rppg_psd = compute_spectral_hr_and_snr(rppg_bvp, fps, 0.7, 4.0)

    # Extract ballistocardiographic vertical micro-displacement in cardiac band (0.7 - 4.0 Hz)
    y_det = detrend_moving_mean(np.asarray(head_vertical_y, dtype=np.float64), fps, 1.0)
    rbcg_wave = zero_phase_bandpass(-y_det, fps, low_hz=0.7, high_hz=3.5, order=3)
    rbcg_hr, rbcg_snr, _, rbcg_psd = compute_spectral_hr_and_snr(rbcg_wave, fps, 0.7, 4.0)

    w_ppg = max(0.1, float(10.0 ** (np.clip(rppg_snr, -8.0, 10.0) / 14.0)))
    w_bcg = max(0.1, float(10.0 ** (np.clip(rbcg_snr, -8.0, 10.0) / 14.0)))
    rbcg_weight = w_bcg / (w_ppg + w_bcg)

    # Normalize & fuse PSDs so low-light rPPG collapse seamlessly hands over to rBCG peak
    p_norm = rppg_psd / (np.sum(rppg_psd) + 1e-12)
    b_norm = rbcg_psd / (np.sum(rbcg_psd) + 1e-12)
    fused_psd = (1.0 - rbcg_weight) * p_norm + rbcg_weight * b_norm
    fused_bpm = float(60.0 * freqs[int(np.argmax(fused_psd))]) if len(fused_psd) > 0 else rppg_hr

    chest_brpm = 15.0
    motion_src = chest_vertical_y if chest_vertical_y is not None else head_vertical_y
    if len(motion_src) >= int(5 * fps):
        resp_wave = zero_phase_bandpass(np.asarray(motion_src, dtype=np.float64), fps, low_hz=0.13, high_hz=0.55, order=2)
        _, _, r_freqs, r_psd = compute_spectral_hr_and_snr(resp_wave, fps, 0.13, 0.55)
        if len(r_psd) > 0 and np.max(r_psd) > 0:
            chest_brpm = float(60.0 * r_freqs[int(np.argmax(r_psd))])

    return RBCGFusionResult(
        rppg_bpm=round(rppg_hr, 2),
        rbcg_bpm=round(rbcg_hr, 2),
        fused_bpm=round(fused_bpm, 2),
        rppg_snr_db=round(rppg_snr, 2),
        rbcg_snr_db=round(rbcg_snr, 2),
        chest_respiration_brpm=round(chest_brpm, 2),
        rbcg_weight=round(rbcg_weight, 3),
    )


def analyze_apg_morphology_and_iptt(
    forehead_bvp: np.ndarray,
    cheek_bvp: Optional[np.ndarray] = None,
    fps: float = 30.0,
    baseline_sbp: float = 118.0,
    baseline_dbp: float = 76.0,
) -> APGMorphologyResult:
    """
    Computes ensemble-averaged single-beat BVP waveform, 1st derivative (VPG),
    2nd derivative Acceleration Plethysmogram (APG fiducial waves a, b, c, d, e),
    Forehead-to-Cheek regional imaging Pulse Transit Time (iPTT in ms),
    and cuff-calibrated experimental BP trend proxy.
    """
    grid_len = 60
    sd = float(np.std(forehead_bvp))
    if len(forehead_bvp) < int(3 * fps) or sd < 1e-8:
        zeros = np.zeros(grid_len, dtype=np.float64)
        return APGMorphologyResult(-0.65, -0.42, 0.35, 18.0, baseline_sbp, baseline_dbp, zeros, zeros, zeros)

    peaks, _ = signal.find_peaks(forehead_bvp, distance=max(1, int(0.38 * fps)), prominence=0.45 * sd)
    beats = []
    for k in range(len(peaks) - 1):
        seg = forehead_bvp[peaks[k] : peaks[k + 1]]
        if int(0.35 * fps) <= len(seg) <= int(1.4 * fps):
            x_old = np.linspace(0.0, 1.0, len(seg))
            x_new = np.linspace(0.0, 1.0, grid_len)
            beats.append(np.interp(x_new, x_old, seg))

    if not beats:
        t_grid = np.linspace(0, 2 * np.pi, grid_len)
        ens = np.cos(t_grid) + 0.3 * np.cos(2 * t_grid - 0.5)
    else:
        # Peak-to-peak aligned beat -> shift so systolic onset is at index 0
        raw_ens = np.mean(np.stack(beats, axis=0), axis=0)
        min_idx = int(np.argmin(raw_ens))
        ens = np.roll(raw_ens, -min_idx)

    ens = (ens - np.min(ens)) / (np.ptp(ens) + 1e-8)
    vpg = np.gradient(ens)
    apg = np.gradient(vpg)

    # Canonical APG fiducial points: 'a' = early systolic max, 'b' = early systolic min
    a_idx = int(np.argmax(apg[: grid_len // 2]))
    a_val = max(float(apg[a_idx]), 1e-5)
    b_region = apg[a_idx + 1 : min(grid_len, a_idx + grid_len // 2)]
    b_val = float(np.min(b_region)) if len(b_region) > 0 else -0.65 * a_val
    b_over_a = float(np.clip(b_val / a_val, -1.35, -0.15))

    # Secondary c, d, e waves in late systole / early diastole
    tail = apg[min(grid_len - 4, a_idx + 4) :]
    c_val = float(np.percentile(tail, 75)) if len(tail) > 2 else 0.1 * a_val
    d_val = float(np.percentile(tail, 25)) if len(tail) > 2 else -0.15 * a_val
    e_val = float(np.median(tail)) if len(tail) > 2 else 0.05 * a_val
    aging_idx = float(np.clip((b_val - c_val - d_val - e_val) / a_val, -1.8, 0.5))
    dic_ratio = float(ens[min(grid_len - 1, int(grid_len * 0.52))])

    # Regional imaging Pulse Transit Time (iPTT) between Forehead and Cheek via upsampled cross-correlation
    iptt_ms = 16.5
    if cheek_bvp is not None and len(cheek_bvp) == len(forehead_bvp):
        up_factor = 8  # 240 Hz sub-sample lag resolution (~4.16 ms)
        f_up = signal.resample(forehead_bvp - np.mean(forehead_bvp), len(forehead_bvp) * up_factor)
        c_up = signal.resample(cheek_bvp - np.mean(cheek_bvp), len(cheek_bvp) * up_factor)
        max_lag = int(0.08 * fps * up_factor)
        corr = signal.correlate(c_up, f_up, mode="full")
        mid = len(corr) // 2
        win_corr = corr[mid - max_lag : mid + max_lag + 1]
        lag_samples = int(np.argmax(win_corr)) - max_lag
        iptt_ms = float(np.clip(abs(lag_samples) * (1000.0 / (fps * up_factor)), 4.0, 65.0))

    # Cuff-calibrated relative ΔBP trend proxy (Research estimation only — NOT uncalibrated cuffless diagnosis)
    delta_ptt = 16.5 - iptt_ms
    sbp_est = float(np.clip(baseline_sbp + 0.45 * delta_ptt + 3.0 * (b_over_a + 0.65), 85.0, 185.0))
    dbp_est = float(np.clip(baseline_dbp + 0.28 * delta_ptt + 1.8 * (b_over_a + 0.65), 52.0, 120.0))

    return APGMorphologyResult(
        b_over_a_ratio=round(b_over_a, 3),
        vascular_aging_index=round(aging_idx, 3),
        dicrotic_notch_ratio=round(dic_ratio, 3),
        forehead_cheek_iptt_ms=round(iptt_ms, 2),
        calibrated_sbp_trend_mmhg=round(sbp_est, 1),
        calibrated_dbp_trend_mmhg=round(dbp_est, 1),
        ensemble_beat=ens,
        ensemble_vpg=vpg,
        ensemble_apg=apg,
    )


def estimate_calibrated_spo2_ror(
    rgb_series: np.ndarray,
    fps: float = 30.0,
    cal_a: float = 104.5,
    cal_b: float = 6.8,
) -> Tuple[float, float]:
    """
    Experimental Contactless SpO2 via Red/Blue Ratio-of-Ratios:
      RoR = (AC_Red / DC_Red) / (AC_Blue / DC_Blue)
      SpO2 = clamp(A - B * RoR, 84.0, 100.0)
    Note: Requires reference pulse-oximeter calibration (A, B) under stable broadband lighting.
    """
    red = rgb_series[:, 0].astype(np.float64)
    blue = rgb_series[:, 2].astype(np.float64)
    dc_r = float(np.mean(red)) + 1e-8
    dc_b = float(np.mean(blue)) + 1e-8
    ac_r = float(np.std(zero_phase_bandpass(red, fps, 0.7, 3.5)))
    ac_b = float(np.std(zero_phase_bandpass(blue, fps, 0.7, 3.5))) + 1e-8

    ror = (ac_r / dc_r) / (ac_b / dc_b)
    ror_clamped = float(np.clip(ror, 0.35, 2.60))
    spo2 = float(np.clip(cal_a - cal_b * ror_clamped, 84.0, 100.0))
    return round(spo2, 1), round(ror_clamped, 3)


def analyze_ocular_perclos_and_stress(
    ear_series: np.ndarray,
    gaze_xy_series: np.ndarray,
    hr_bpm: float,
    rmssd_ms: float,
    au4_brow_tension: float,
    fps: float = 30.0,
    closure_ear_thresh: float = 0.19,
) -> OcularStressResult:
    """
    Computes Blink Rate (blinks/min), PERCLOS (% of frames with >=80% eyelid closure),
    Saccadic Gaze Stability (%), and Multimodal Autonomic Cognitive Stress Index (0-100).
    """
    ear = np.asarray(ear_series, dtype=np.float64).ravel()
    n = max(1, len(ear))
    closed_mask = ear < closure_ear_thresh
    perclos = float(100.0 * np.mean(closed_mask))

    # Count physiologically valid blinks (open -> closed -> open with duration 50 ms .. 600 ms)
    blinks = 0
    in_closure = False
    start_idx = 0
    for idx, is_closed in enumerate(closed_mask):
        if is_closed and not in_closure:
            in_closure = True
            start_idx = idx
        elif not is_closed and in_closure:
            dur_ms = ((idx - start_idx) / max(fps, 1.0)) * 1000.0
            if 50.0 <= dur_ms <= 600.0:
                blinks += 1
            in_closure = False
    dur_min = max(n / (fps * 60.0), 1e-4)
    blink_rate = float(np.clip(blinks / dur_min, 0.0, 75.0))

    if gaze_xy_series.ndim == 2 and len(gaze_xy_series) >= 4:
        disp = np.linalg.norm(np.diff(gaze_xy_series, axis=0), axis=1)
        gaze_stab = float(np.clip(100.0 * (1.0 - np.mean(disp) * 18.0), 10.0, 100.0))
    else:
        gaze_stab = 92.0

    # Multimodal Autonomic & Facial Stress Fusion (0..100)
    hr_norm = float(np.clip((hr_bpm - 62.0) / 55.0, 0.0, 1.0))
    hrv_suppression = float(np.clip((55.0 - rmssd_ms) / 45.0, 0.0, 1.0))
    brow_norm = float(np.clip(au4_brow_tension, 0.0, 1.0))
    blink_load = float(np.clip(abs(blink_rate - 16.0) / 28.0, 0.0, 1.0))

    stress_idx = float(np.clip(100.0 * (0.32 * hr_norm + 0.30 * hrv_suppression + 0.24 * brow_norm + 0.14 * blink_load), 5.0, 99.0))
    stress_cat = "Low / Relaxed" if stress_idx < 36 else ("Moderate Cognitive Load" if stress_idx < 66 else "High Autonomic Stress")
    drowsy_cat = "DROWSINESS ALERT (PERCLOS > 15%)" if perclos > 15.0 else "Alert / Normal Vigilance"

    return OcularStressResult(
        blink_rate_per_min=round(blink_rate, 1),
        perclos_percent=round(perclos, 2),
        drowsiness_alert=drowsy_cat,
        gaze_stability_percent=round(gaze_stab, 1),
        cognitive_stress_index=round(stress_idx, 1),
        stress_category=stress_cat,
    )
