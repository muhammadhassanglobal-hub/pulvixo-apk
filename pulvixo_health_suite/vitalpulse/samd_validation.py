"""
Module 4: Medical Validation & Compliance (FDA / IMDRF SaMD Guidelines)
Implements clinical & analytical benchmarking aligned with IMDRF SaMD WG/N41
("Software as a Medical Device: Clinical Evaluation") adopted by the U.S. FDA:
  Pillar 1: Valid Clinical Association
  Pillar 2: Analytical Validation (technical accuracy, repeatability, SNR)
  Pillar 3: Clinical Validation against Gold-Standard Reference (ECG / Contact PPG)

Statistical Benchmarking Metrics:
- MAE  (Mean Absolute Error, BPM)
- RMSE (Root Mean Square Error, BPM)
- MAPE (Mean Absolute Percentage Error, %)
- Pearson Correlation Coefficient (r)
- Bland-Altman Agreement Analysis: Mean Bias, SD of Differences, 95% Limits of Agreement
  (Bias +/- 1.96 * SD), and Percentage Within Agreement Band (De Haan & Jeanne, 2013; ANSI/AAMI EC13 / ISO 80601-2-61).
"""
from dataclasses import asdict, dataclass
import json
from typing import Any, Dict, List
import numpy as np


@dataclass
class SaMDBenchmarkReport:
    n_samples: int
    mae_bpm: float
    rmse_bpm: float
    mape_percent: float
    pearson_r: float
    mean_bias_bpm: float
    sd_diff_bpm: float
    loa_lower_95_bpm: float
    loa_upper_95_bpm: float
    within_5bpm_percent: float
    within_loa_percent: float
    ansi_aami_5bpm_pass: bool
    imdrf_pillars_status: Dict[str, str]


def evaluate_bland_altman_and_errors(
    reference_ecg_bpm: np.ndarray,
    predicted_rppg_bpm: np.ndarray,
) -> SaMDBenchmarkReport:
    """
    Computes FDA/IMDRF Analytical & Clinical Validation statistics between paired
    Gold-Standard Reference ECG/PPG Heart Rate and Contactless rPPG estimates.
    """
    ref = np.asarray(reference_ecg_bpm, dtype=np.float64).ravel()
    pred = np.asarray(predicted_rppg_bpm, dtype=np.float64).ravel()
    if len(ref) != len(pred) or len(ref) < 2:
        raise ValueError("Paired reference_ecg_bpm and predicted_rppg_bpm arrays require >= 2 samples.")

    diff = pred - ref
    abs_err = np.abs(diff)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mape = float(100.0 * np.mean(abs_err / np.maximum(np.abs(ref), 1e-6)))

    if np.std(ref) < 1e-9 or np.std(pred) < 1e-9:
        pearson_r = 0.0
    else:
        pearson_r = float(np.corrcoef(ref, pred)[0, 1])

    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_low = bias - 1.96 * sd_diff
    loa_high = bias + 1.96 * sd_diff

    within_5bpm = float(100.0 * np.mean(abs_err <= 5.0))
    within_loa = float(100.0 * np.mean((diff >= loa_low) & (diff <= loa_high)))

    # Common cardiac rate monitor accuracy benchmark: RMSE <= 5.0 BPM (or +/- 10%, ANSI/AAMI reference threshold)
    aami_pass = bool(rmse <= 5.0 and mae <= 3.5)

    pillars = {
        "1_valid_clinical_association": (
            "ESTABLISHED — Optical dermal blood-volume pulse (rPPG) and FACS muscle Action Units "
            "are grounded in peer-reviewed biomedical literature (De Haan & Jeanne 2013; Wang et al. 2017; Ekman & Friesen 2002)."
        ),
        "2_analytical_validation": (
            f"{'PASS' if aami_pass else 'REVIEW REQUIRED'} — Paired RMSE={rmse:.2f} BPM, MAE={mae:.2f} BPM, "
            f"Pearson r={pearson_r:.4f}, 95% LoA=[{loa_low:.2f}, {loa_high:.2f}] BPM across n={len(ref)} runs."
        ),
        "3_clinical_validation": (
            "PENDING PROSPECTIVE IRB TRIAL — Requires stratified multi-Fitzpatrick (I-VI) clinical cohort validation "
            "against 12-lead ECG / FDA-cleared pulse oximeter under intended clinical lighting and motion conditions."
        ),
    }

    return SaMDBenchmarkReport(
        n_samples=int(len(ref)),
        mae_bpm=round(mae, 3),
        rmse_bpm=round(rmse, 3),
        mape_percent=round(mape, 3),
        pearson_r=round(pearson_r, 4),
        mean_bias_bpm=round(bias, 3),
        sd_diff_bpm=round(sd_diff, 3),
        loa_lower_95_bpm=round(loa_low, 3),
        loa_upper_95_bpm=round(loa_high, 3),
        within_5bpm_percent=round(within_5bpm, 2),
        within_loa_percent=round(within_loa, 2),
        ansi_aami_5bpm_pass=aami_pass,
        imdrf_pillars_status=pillars,
    )


def export_samd_dossier_json(report: SaMDBenchmarkReport, metadata: Dict[str, Any]) -> str:
    """Serializes a traceable FDA/IMDRF SaMD Analytical Verification Dossier to JSON."""
    payload = {
        "regulatory_framework": "FDA / IMDRF SaMD Clinical Evaluation (WG/N41)",
        "intended_use_classification": "Research & Analytical Prototype (Non-Diagnostic Wellness / Triage R&D)",
        "metadata": metadata,
        "metrics": asdict(report),
    }
    return json.dumps(payload, indent=2)
