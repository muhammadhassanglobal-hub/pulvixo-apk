"""
Module 2: rPPG & Signal Processing (Core Architecture)
Implements peer-reviewed contactless Blood Volume Pulse (BVP) algorithms & SciPy DSP:
- GREEN (Verkruysse et al., 2008)
- CHROM (De Haan & Jeanne, IEEE TBME 2013):
  Xs = 3*Rn - 2*Gn, Ys = 1.5*Rn + Gn - 1.5*Bn, zero-phase bandpass -> Xf, Yf,
  alpha = std(Xf)/std(Yf), S = Xf - alpha * Yf
- POS — Plane-Orthogonal-to-Skin (Wang et al., IEEE TBME 2017):
  Sliding 1.6 s overlap-add window, Pp = [[0, 1, -1], [-2, 1, 1]],
  S1 = Gn - Bn, S2 = Gn + Bn - 2*Rn, alpha = std(S1)/std(S2), h = S1 + alpha*S2
- Eulerian Video Magnification (Wu et al., ACM SIGGRAPH 2012):
  YIQ color space transform + multi-level Laplacian/Gaussian pyramid + temporal bandpass amplification
- SciPy zero-phase Butterworth bandpass filtering, Hamming FFT/Welch PSD, SNR-weighted
  Multi-ROI fusion, and Inter-Beat Interval (IBI) Heart Rate Variability (SDNN, RMSSD).
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq
from scipy.interpolate import CubicSpline


# RGB -> YIQ and YIQ -> RGB matrices (Wu et al., SIGGRAPH 2012)
RGB_TO_YIQ = np.array([
    [0.29900000,  0.58700000,  0.11400000],
    [0.59590059, -0.27455667, -0.32134392],
    [0.21153661, -0.52273617,  0.31119955],
], dtype=np.float64)

YIQ_TO_RGB = np.linalg.inv(RGB_TO_YIQ)


@dataclass
class VitalSignsEstimate:
    algorithm: str
    heart_rate_bpm: float
    spectral_snr_db: float
    sdnn_ms: float
    rmssd_ms: float
    respiration_cpm: float
    bvp_signal: np.ndarray
    freqs_hz: np.ndarray
    psd_power: np.ndarray


def detrend_moving_mean(x: np.ndarray, fps: float, window_sec: float = 1.0) -> np.ndarray:
    """Removes slow illumination drift using a centered moving-average baseline."""
    win = max(3, int(round(window_sec * fps)))
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=np.float64) / win
    pad = win // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    trend = np.convolve(padded, kernel, mode="valid")[: len(x)]
    return x - trend


def zero_phase_bandpass(
    x: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (default 0.7-4.0 Hz = 42-240 BPM)."""
    nyq = 0.5 * fps
    low = max(0.01, min(low_hz / nyq, 0.95))
    high = max(low + 0.02, min(high_hz / nyq, 0.98))
    b, a = signal.butter(order, [low, high], btype="bandpass")
    padlen = 3 * max(len(a), len(b))
    if len(x) <= padlen:
        return signal.lfilter(b, a, x - np.mean(x))
    return signal.filtfilt(b, a, x - np.mean(x))


def extract_green(rgb_series: np.ndarray, fps: float, low_hz: float = 0.7, high_hz: float = 4.0) -> np.ndarray:
    """Verkruysse et al. (2008) inverted mean-normalized Green channel BVP."""
    g = rgb_series[:, 1].astype(np.float64)
    mean_g = np.mean(g) + 1e-8
    raw = -(g - mean_g) / mean_g
    raw = detrend_moving_mean(raw, fps)
    return zero_phase_bandpass(raw, fps, low_hz, high_hz)


def extract_chrom(
    rgb_series: np.ndarray,
    fps: float,
    window_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> np.ndarray:
    """
    De Haan & Jeanne (2013) Chrominance-based rPPG (CHROM).
    Sliding overlap-add formulation:
      Cn = C / mean(C) - 1
      Xs = 3*Rn - 2*Gn
      Ys = 1.5*Rn + Gn - 1.5*Bn
      Xf = bandpass(Xs), Yf = bandpass(Ys)
      alpha = std(Xf) / std(Yf)
      S = Xf - alpha * Yf
    """
    n = rgb_series.shape[0]
    win = max(16, int(round(window_sec * fps)))

    # Normalize against local moving mean to remove DC skin-tone baseline
    r_n = (rgb_series[:, 0] / (np.mean(rgb_series[:, 0]) + 1e-8)) - 1.0
    g_n = (rgb_series[:, 1] / (np.mean(rgb_series[:, 1]) + 1e-8)) - 1.0
    b_n = (rgb_series[:, 2] / (np.mean(rgb_series[:, 2]) + 1e-8)) - 1.0

    xs_full = 3.0 * r_n - 2.0 * g_n
    ys_full = 1.5 * r_n + g_n - 1.5 * b_n

    # Zero-phase bandpass over full window avoids short-segment IIR edge transients
    xf_full = zero_phase_bandpass(xs_full, fps, low_hz, high_hz)
    yf_full = zero_phase_bandpass(ys_full, fps, low_hz, high_hz)

    if n <= win:
        alpha = np.std(xf_full) / (np.std(yf_full) + 1e-8)
        return xf_full - alpha * yf_full

    bvp = np.zeros(n, dtype=np.float64)
    hann = np.hanning(win)
    for start in range(0, n - win + 1):
        end = start + win
        xf = xf_full[start:end]
        yf = yf_full[start:end]
        alpha = np.std(xf) / (np.std(yf) + 1e-8)
        h = (xf - alpha * yf) * hann
        bvp[start:end] += h - np.mean(h)

    return zero_phase_bandpass(bvp, fps, low_hz, high_hz)


def extract_pos(
    rgb_series: np.ndarray,
    fps: float,
    window_sec: float = 1.6,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> np.ndarray:
    """
    Wang et al. (2017) Plane-Orthogonal-to-Skin (POS) rPPG.
    Sliding 1.6 s window (48 frames @ 30 fps) overlap-add projection orthogonal to [1, 1, 1]^T:
      Cn = C / mean(C) - 1
      S1 = Gn - Bn
      S2 = Gn + Bn - 2*Rn
      h = S1 + (std(S1) / std(S2)) * S2
      H[m:n] += (h - mean(h))
    """
    n = rgb_series.shape[0]
    win = max(12, int(round(window_sec * fps)))
    h_out = np.zeros(n, dtype=np.float64)

    if n <= win:
        mean_c = np.mean(rgb_series, axis=0, keepdims=True) + 1e-8
        cn = rgb_series / mean_c - 1.0
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = np.std(s1) / (np.std(s2) + 1e-8)
        h = s1 + alpha * s2
        return zero_phase_bandpass(h - np.mean(h), fps, low_hz, high_hz)

    for start in range(0, n - win + 1):
        end = start + win
        seg = rgb_series[start:end].astype(np.float64)
        mean_c = np.mean(seg, axis=0, keepdims=True)
        if np.any(mean_c < 1e-6):
            continue
        cn = seg / mean_c - 1.0
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = np.std(s1) / (np.std(s2) + 1e-8)
        h = s1 + alpha * s2
        h_out[start:end] += h - np.mean(h)

    return zero_phase_bandpass(h_out, fps, low_hz, high_hz)


def compute_spectral_hr_and_snr(
    bvp: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Computes dominant Heart Rate (BPM) via zero-padded Hamming-windowed FFT periodogram
    and de Haan (2013) fundamental + first-harmonic spectral Signal-to-Noise Ratio (dB).
    """
    n = len(bvp)
    win = np.hamming(n)
    sig_win = (bvp - np.mean(bvp)) * win
    n_fft = max(2048, 1 << int(np.ceil(np.log2(n * 4))))

    spectrum = np.abs(rfft(sig_win, n=n_fft)) ** 2
    freqs = rfftfreq(n_fft, d=1.0 / fps)

    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    band_freqs = freqs[band_mask]
    band_psd = spectrum[band_mask]

    if len(band_psd) == 0 or np.max(band_psd) <= 0:
        return 0.0, -20.0, band_freqs, band_psd

    peak_idx = int(np.argmax(band_psd))
    f_hr = float(band_freqs[peak_idx])
    hr_bpm = 60.0 * f_hr

    # De Haan (2013) SNR: energy around fundamental (+/- 0.1 Hz) & 2nd harmonic (+/- 0.15 Hz)
    tol1 = 0.10
    tol2 = 0.15
    sig_mask = (np.abs(band_freqs - f_hr) <= tol1) | (np.abs(band_freqs - 2.0 * f_hr) <= tol2)
    p_signal = float(np.sum(band_psd[sig_mask]))
    p_noise = float(np.sum(band_psd[~sig_mask])) + 1e-12
    snr_db = float(10.0 * np.log10(max(p_signal / p_noise, 1e-6)))

    return hr_bpm, snr_db, band_freqs, band_psd


def compute_hrv_and_respiration(bvp: np.ndarray, fps: float) -> Tuple[float, float, float]:
    """Extracts systolic peak Inter-Beat Intervals (SDNN, RMSSD in ms) and respiratory modulation (CPM)."""
    min_dist = max(1, int(0.33 * fps))  # Max ~180 BPM
    std_bvp = np.std(bvp)
    if std_bvp < 1e-9:
        return 0.0, 0.0, 0.0

    peaks, _ = signal.find_peaks(bvp, distance=min_dist, prominence=0.35 * std_bvp)
    if len(peaks) < 3:
        return 0.0, 0.0, 0.0

    ibi_ms = np.diff(peaks) * (1000.0 / fps)
    # Physiological outlier rejection (300 ms - 1500 ms)
    valid_ibi = ibi_ms[(ibi_ms >= 300.0) & (ibi_ms <= 1500.0)]
    if len(valid_ibi) < 2:
        return 0.0, 0.0, 0.0

    sdnn_ms = float(np.std(valid_ibi, ddof=1))
    diff_ibi = np.diff(valid_ibi)
    rmssd_ms = float(np.sqrt(np.mean(diff_ibi ** 2))) if len(diff_ibi) > 0 else 0.0

    # Respiratory rate from BVP envelope / RSA modulation (0.15 - 0.50 Hz -> 9 - 30 breaths/min)
    resp_cpm = 0.0
    if len(bvp) >= int(6 * fps):
        analytic_env = np.abs(signal.hilbert(bvp))
        resp_wave = zero_phase_bandpass(analytic_env, fps, low_hz=0.15, high_hz=0.50, order=2)
        n_fft = 2048
        rf = rfftfreq(n_fft, d=1.0 / fps)
        rp = np.abs(rfft(resp_wave * np.hamming(len(resp_wave)), n=n_fft)) ** 2
        rm = (rf >= 0.15) & (rf <= 0.50)
        if np.any(rm) and np.max(rp[rm]) > 0:
            resp_cpm = float(60.0 * rf[rm][int(np.argmax(rp[rm]))])

    return sdnn_ms, rmssd_ms, resp_cpm


def fuse_multi_roi_rgb(
    roi_rgb_dict: Dict[str, np.ndarray],
    fps: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    SNR-Weighted Multi-ROI RGB Fusion across Forehead, Left Cheek, and Right Cheek:
      w_k = max(0.2, 10^(clamp(SNR_k, -5, 8) / 20))
    """
    min_len = min(len(s) for s in roi_rgb_dict.values())
    aligned = {k: np.asarray(v, dtype=np.float64)[-min_len:] for k, v in roi_rgb_dict.items()}

    weights: Dict[str, float] = {}
    for name, series in aligned.items():
        bvp_k = extract_pos(series, fps)
        _, snr_k, _, _ = compute_spectral_hr_and_snr(bvp_k, fps)
        clamped = float(np.clip(snr_k, -5.0, 8.0))
        weights[name] = max(0.2, float(10.0 ** (clamped / 20.0)))

    total_w = sum(weights.values()) + 1e-8
    norm_weights = {k: v / total_w for k, v in weights.items()}
    fused = sum(aligned[k] * w for k, w in norm_weights.items())
    return fused, norm_weights


def analyze_rppg_window(
    rgb_series: np.ndarray,
    fps: float = 30.0,
    algorithm: str = "POS",
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> VitalSignsEstimate:
    """Runs end-to-end rPPG BVP extraction, FFT spectral HR, SNR, and HRV estimation."""
    algo = algorithm.upper()
    if algo == "CHROM":
        bvp = extract_chrom(rgb_series, fps, low_hz=low_hz, high_hz=high_hz)
    elif algo == "GREEN":
        bvp = extract_green(rgb_series, fps, low_hz=low_hz, high_hz=high_hz)
    else:
        algo = "POS"
        bvp = extract_pos(rgb_series, fps, low_hz=low_hz, high_hz=high_hz)

    hr_bpm, snr_db, freqs, psd = compute_spectral_hr_and_snr(bvp, fps, low_hz, high_hz)
    sdnn, rmssd, resp = compute_hrv_and_respiration(bvp, fps)

    norm_bvp = bvp / (np.std(bvp) + 1e-8)
    return VitalSignsEstimate(
        algorithm=algo,
        heart_rate_bpm=hr_bpm,
        spectral_snr_db=snr_db,
        sdnn_ms=sdnn,
        rmssd_ms=rmssd,
        respiration_cpm=resp,
        bvp_signal=norm_bvp,
        freqs_hz=freqs,
        psd_power=psd,
    )


def eulerian_color_magnification(
    frames_bgr: List[np.ndarray],
    fps: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
    alpha: float = 25.0,
    pyramid_levels: int = 3,
) -> List[np.ndarray]:
    """
    Wu et al. (SIGGRAPH 2012) Eulerian Video Magnification for blood-flow skin color visualization.
    1. Convert BGR -> RGB -> YIQ.
    2. Build Gaussian spatial pyramid down to `pyramid_levels` to suppress sensor quantization noise.
    3. Apply zero-phase temporal bandpass filter (low_hz..high_hz) across the coarsest YIQ pyramid level.
    4. Multiply chrominance I & Q (and subtle Y) variations by amplification factor `alpha`.
    5. Upsample back to original resolution, add to YIQ sequence, and convert back to BGR.
    """
    if len(frames_bgr) < 12:
        return frames_bgr

    h, w = frames_bgr[0].shape[:2]
    yiq_frames = []
    coarse_stack = []

    for frame in frames_bgr:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        yiq = rgb @ RGB_TO_YIQ.T
        yiq_frames.append(yiq)
        g = yiq
        for _ in range(pyramid_levels):
            g = cv2.pyrDown(g)
        coarse_stack.append(g)

    coarse_arr = np.stack(coarse_stack, axis=0)  # Shape: (T, Hc, Wc, 3)
    nyq = 0.5 * fps
    b, a = signal.butter(2, [max(0.02, low_hz / nyq), min(0.95, high_hz / nyq)], btype="bandpass")
    centered = coarse_arr - np.mean(coarse_arr, axis=0, keepdims=True)
    padlen = 3 * max(len(a), len(b))
    if coarse_arr.shape[0] > padlen:
        filtered = signal.filtfilt(b, a, centered, axis=0)
    else:
        filtered = signal.lfilter(b, a, centered, axis=0)

    # Amplify I & Q chrominance strongly, Y luminance mildly to prevent clipping artifacts
    gain = np.array([0.25 * alpha, alpha, alpha], dtype=np.float64).reshape((1, 1, 1, 3))
    amplified_coarse = filtered * gain

    magnified_bgr = []
    for t in range(len(frames_bgr)):
        up = amplified_coarse[t]
        for level in range(pyramid_levels):
            target_h = yiq_frames[t].shape[0] if level == pyramid_levels - 1 else up.shape[0] * 2
            target_w = yiq_frames[t].shape[1] if level == pyramid_levels - 1 else up.shape[1] * 2
            up = cv2.pyrUp(up, dstsize=(target_w, target_h))
        up = cv2.resize(up, (w, h), interpolation=cv2.INTER_LINEAR)
        yiq_mag = yiq_frames[t] + up
        rgb_mag = np.clip(yiq_mag @ YIQ_TO_RGB.T, 0.0, 1.0)
        bgr_out = cv2.cvtColor((rgb_mag * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        magnified_bgr.append(bgr_out)

    return magnified_bgr


def subtract_background_flicker(skin_rgb: np.ndarray, bg_rgb: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """
    v2.0 Ambient Illumination Cancellation: Regresses out AC background room/screen light flicker
    per RGB channel while preserving mean DC skin-tone reflectance ratios.
    """
    if skin_rgb.shape != bg_rgb.shape or len(skin_rgb) < 12:
        return skin_rgb
    out = skin_rgb.astype(np.float64).copy()
    for c in range(3):
        s_ac = detrend_moving_mean(skin_rgb[:, c], fps, window_sec=1.0)
        b_ac = detrend_moving_mean(bg_rgb[:, c], fps, window_sec=1.0)
        b_energy = float(np.dot(b_ac, b_ac))
        if b_energy < 1e-4:
            continue
        corr = abs(float(np.dot(s_ac, b_ac)) / (np.sqrt(float(np.dot(s_ac, s_ac)) * b_energy) + 1e-8))
        # Only subtract when background AC flicker genuinely correlates with skin channel
        if corr >= 0.25:
            beta = float(np.clip(np.dot(s_ac, b_ac) / (b_energy + 1e-6), 0.0, 2.0))
            out[:, c] = np.maximum(1.0, skin_rgb[:, c] - beta * b_ac)
    return out


def nlms_adaptive_motion_cancel(
    bvp_in: np.ndarray,
    motion_ref: np.ndarray,
    fps: float = 30.0,
    taps: int = 4,
    reg_lambda: float = 1.5,
) -> np.ndarray:
    """
    v2.0 Zero-Transient Block Wiener / Ridge Adaptive Motion Noise Canceller:
    Constructs a quadrature/multi-tap motion basis U from landmark velocity and solves
    w* = (U^T U + lambda*I)^(-1) U^T bvp so motion artifacts are cancelled across the
    entire window with zero cold-start transient.
    """
    n = len(bvp_in)
    if len(motion_ref) != n or n <= taps + 8:
        return bvp_in
    u = zero_phase_bandpass(motion_ref.astype(np.float64), fps, low_hz=0.7, high_hz=4.0)
    if np.std(u) < 1e-6:
        return bvp_in
    u = u / (np.std(u) + 1e-8)
    du = np.gradient(u)
    du = du / (np.std(du) + 1e-8)
    # Quadrature + delayed motion subspace (captures arbitrary phase shift of motion shading)
    cols = [u, du]
    for delay in range(1, taps - 1):
        cols.append(np.roll(u, delay))
    U = np.column_stack(cols)
    # Only cancel when motion correlates noticeably with BVP (protects true HR when motion is uncorrelated)
    bvp_norm = float(np.linalg.norm(bvp_in)) + 1e-8
    max_corr = max(abs(float(np.dot(col, bvp_in))) / ((float(np.linalg.norm(col)) + 1e-8) * bvp_norm) for col in cols)
    if max_corr < 0.20:
        return bvp_in
    UtU = U.T @ U + reg_lambda * np.eye(U.shape[1])
    w_star = np.linalg.solve(UtU, U.T @ bvp_in)
    return bvp_in - (U @ w_star)


class KalmanHeartRateTracker:
    """
    v2.0 1D Random-Walk Kalman Ridge Tracker with 20% Low-Confidence SQI Window Gating.
    """

    def __init__(self, process_var_q: float = 0.85, sqi_gate_threshold: float = 32.0) -> None:
        self.q = process_var_q
        self.gate_thresh = sqi_gate_threshold
        self.x_bpm: float | None = None
        self.p_var: float = 4.0

    def update(self, measured_bpm: float, sqi_pct: float) -> Tuple[float, bool]:
        gate_pass = bool(sqi_pct >= self.gate_thresh and measured_bpm > 30.0)
        if self.x_bpm is None:
            if measured_bpm > 30.0:
                self.x_bpm = measured_bpm
            return (measured_bpm, gate_pass)

        p_pred = self.p_var + self.q
        if gate_pass:
            r_noise = max(0.35, (1.15 - sqi_pct / 100.0) * 9.0)
            k_gain = p_pred / (p_pred + r_noise)
            self.x_bpm = float(self.x_bpm + k_gain * (measured_bpm - self.x_bpm))
            self.p_var = float((1.0 - k_gain) * p_pred)
        else:
            self.p_var = min(16.0, p_pred)
        return (float(self.x_bpm), gate_pass)


def compute_hrv_spline_250hz(bvp: np.ndarray, fps: float, upsample_hz: float = 250.0) -> Tuple[float, float]:
    """
    v2.0 Sub-Sample HRV Refinement: Upsamples 30 FPS BVP onto a 250 Hz (4 ms) CubicSpline
    grid before systolic peak detection to suppress frame-rate beat quantization jitter.
    """
    if len(bvp) < int(3 * fps) or np.std(bvp) < 1e-9:
        return 0.0, 0.0
    t_orig = np.arange(len(bvp), dtype=np.float64) / fps
    t_dense = np.arange(0.0, t_orig[-1], 1.0 / upsample_hz)
    cs = CubicSpline(t_orig, bvp)
    bvp_dense = cs(t_dense)

    min_dist = max(1, int(0.33 * upsample_hz))
    peaks, _ = signal.find_peaks(bvp_dense, distance=min_dist, prominence=0.35 * np.std(bvp_dense))
    if len(peaks) < 3:
        return 0.0, 0.0
    ibi_ms = np.diff(peaks) * (1000.0 / upsample_hz)
    valid = ibi_ms[(ibi_ms >= 300.0) & (ibi_ms <= 1500.0)]
    if len(valid) < 2:
        return 0.0, 0.0
    sdnn = float(np.std(valid, ddof=1))
    rmssd = float(np.sqrt(np.mean(np.diff(valid) ** 2))) if len(valid) >= 2 else 0.0
    return sdnn, rmssd


def analyze_consensus_v2(
    skin_rgb: np.ndarray,
    bg_rgb: np.ndarray | None = None,
    motion_ref: np.ndarray | None = None,
    fps: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
    kalman_tracker: KalmanHeartRateTracker | None = None,
) -> Tuple[VitalSignsEstimate, float, bool]:
    """
    v2.0 Ultra Pipeline:
      1. AC Background illumination flicker cancellation
      2. Simultaneous POS + CHROM extraction with phase-polarity alignment
      3. NLMS adaptive motion artifact cancellation
      4. Quality-weighted POS+CHROM spectral consensus (SAMA protocol)
      5. Optional 1D Kalman HR ridge tracking + 20% low-confidence gate
      6. 250 Hz CubicSpline sub-sample HRV peak refinement
    """
    clean_rgb = subtract_background_flicker(skin_rgb, bg_rgb, fps=fps) if bg_rgb is not None else skin_rgb.copy()
    if motion_ref is not None and len(motion_ref) == len(clean_rgb):
        for c in range(3):
            ac_c = detrend_moving_mean(clean_rgb[:, c], fps, window_sec=1.0)
            clean_ac = nlms_adaptive_motion_cancel(ac_c, motion_ref, fps=fps)
            clean_rgb[:, c] = np.maximum(1.0, (clean_rgb[:, c] - ac_c) + clean_ac)

    pos_bvp = extract_pos(clean_rgb, fps, low_hz=low_hz, high_hz=high_hz)
    chrom_bvp = extract_chrom(clean_rgb, fps, low_hz=low_hz, high_hz=high_hz)

    if motion_ref is not None:
        pos_bvp = nlms_adaptive_motion_cancel(pos_bvp, motion_ref, fps=fps)
        chrom_bvp = nlms_adaptive_motion_cancel(chrom_bvp, motion_ref, fps=fps)

    # Align CHROM polarity with POS (POS S1=Gn-Bn and CHROM Xs=3Rn-2Gn have opposite sign!)
    polarity = 1.0 if float(np.dot(pos_bvp, chrom_bvp)) >= 0.0 else -1.0
    chrom_aligned = polarity * chrom_bvp

    pos_hr, pos_snr, freqs, pos_psd = compute_spectral_hr_and_snr(pos_bvp, fps, low_hz, high_hz)
    chrom_hr, chrom_snr, _, chrom_psd = compute_spectral_hr_and_snr(chrom_aligned, fps, low_hz, high_hz)

    w_pos = max(0.15, float(10.0 ** (np.clip(pos_snr, -6.0, 10.0) / 15.0)))
    w_chrom = max(0.15, float(10.0 ** (np.clip(chrom_snr, -6.0, 10.0) / 15.0)))
    w_tot = w_pos + w_chrom

    fused_bvp = (w_pos / w_tot) * (pos_bvp / (np.std(pos_bvp) + 1e-8)) + (w_chrom / w_tot) * (chrom_aligned / (np.std(chrom_aligned) + 1e-8))
    cons_hr, cons_snr, freqs, psd = compute_spectral_hr_and_snr(fused_bvp, fps, low_hz, high_hz)

    snr_score = float(np.clip((cons_snr + 4.0) / 14.0, 0.0, 1.0))
    agree_score = float(np.clip(1.0 - abs(pos_hr - chrom_hr) / 18.0, 0.0, 1.0))
    sqi_pct = round(100.0 * (0.62 * snr_score + 0.38 * agree_score), 1)
    gate_pass = bool(sqi_pct >= 32.0)

    if kalman_tracker is not None:
        cons_hr, gate_pass = kalman_tracker.update(cons_hr, sqi_pct)

    sdnn, rmssd = compute_hrv_spline_250hz(fused_bvp, fps, upsample_hz=250.0)
    _, _, resp = compute_hrv_and_respiration(fused_bvp, fps)

    est = VitalSignsEstimate(
        algorithm="CONSENSUS_V2",
        heart_rate_bpm=cons_hr,
        spectral_snr_db=cons_snr,
        sdnn_ms=sdnn,
        rmssd_ms=rmssd,
        respiration_cpm=resp,
        bvp_signal=fused_bvp / (np.std(fused_bvp) + 1e-8),
        freqs_hz=freqs,
        psd_power=psd,
    )
    return est, sqi_pct, gate_pass
