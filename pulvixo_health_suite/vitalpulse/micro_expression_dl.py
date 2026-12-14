"""
Module 3: Deep Learning & Micro-Expression Analysis (FACS & Sequence Models)
- Anatomical Action Unit (AU) feature extractor grounded in Paul Ekman & Wallace Friesen's
  Facial Action Coding System (FACS, 1978; rev. 2002 with Hager):
    AU1  : Inner Brow Raiser (Frontalis, pars medialis)
    AU2  : Outer Brow Raiser (Frontalis, pars lateralis)
    AU4  : Brow Lowerer (Corrugator supercilii / Depressor supercilii)
    AU5  : Upper Lid Raiser (Levator palpebrae superioris)
    AU6  : Cheek Raiser (Orbicularis oculi, pars orbitalis)
    AU12 : Lip Corner Puller (Zygomaticus major)
    AU15 : Lip Corner Depressor (Depressor anguli oris)
    AU26 : Jaw Drop (Masseter / Temporal relaxation)
- Temporal Micro-Expression Burst Detector (< 500 ms onset -> apex -> offset)
- PyTorch Bidirectional LSTM / GRU + Temporal Self-Attention Neural Architecture
  (`MicroExpressionSequenceNet`) for training & inference on CASME-II / SAMM / PhysioNet
  multimodal video sequences, with a pure-NumPy GRU cell fallback when PyTorch is absent.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from .cv_tracker import KEY_LANDMARKS

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False


FACS_ACTION_UNITS = {
    "AU1":  ("Inner Brow Raiser", "Frontalis, pars medialis"),
    "AU2":  ("Outer Brow Raiser", "Frontalis, pars lateralis"),
    "AU4":  ("Brow Lowerer", "Corrugator supercilii"),
    "AU5":  ("Upper Lid Raiser", "Levator palpebrae superioris"),
    "AU6":  ("Cheek Raiser", "Orbicularis oculi, pars orbitalis"),
    "AU12": ("Lip Corner Puller", "Zygomaticus major"),
    "AU15": ("Lip Corner Depressor", "Depressor anguli oris"),
    "AU26": ("Jaw Drop", "Mandibular depression"),
}

AU_KEYS = list(FACS_ACTION_UNITS.keys())


def intensity_to_facs_grade(score: float) -> str:
    """Maps normalized [0..1] AU activation to standard FACS 5-level intensity letters (A-E)."""
    if score < 0.12:
        return "Neutral"
    if score < 0.28:
        return "A (Trace)"
    if score < 0.48:
        return "B (Slight)"
    if score < 0.68:
        return "C (Marked)"
    if score < 0.85:
        return "D (Severe)"
    return "E (Maximum)"


@dataclass
class MicroExpressionEvent:
    onset_frame: int
    apex_frame: int
    offset_frame: int
    duration_ms: float
    dominant_aus: List[str]
    emfacs_prototype: str
    peak_intensity: float


class FACSGeometricExtractor:
    """
    Extracts scale-invariant, inter-ocular-normalized Action Unit strain ratios
    relative to a neutral baseline calibration window.
    """

    def __init__(self) -> None:
        self.baseline_ratios: Optional[np.ndarray] = None
        self.calibration_buffer: List[np.ndarray] = []

    def _raw_ratios(self, lm_norm: np.ndarray) -> np.ndarray:
        le = lm_norm[KEY_LANDMARKS["left_eye_outer"], :2]
        re = lm_norm[KEY_LANDMARKS["right_eye_outer"], :2]
        iod = max(float(np.linalg.norm(re - le)), 1e-5)  # Inter-ocular distance anchor

        l_ib = lm_norm[KEY_LANDMARKS["left_inner_brow"], :2]
        r_ib = lm_norm[KEY_LANDMARKS["right_inner_brow"], :2]
        l_ob = lm_norm[KEY_LANDMARKS["left_outer_brow"], :2]
        r_ob = lm_norm[KEY_LANDMARKS["right_outer_brow"], :2]
        l_ul = lm_norm[KEY_LANDMARKS["left_upper_lid"], :2]
        l_ll = lm_norm[KEY_LANDMARKS["left_lower_lid"], :2]
        r_ul = lm_norm[KEY_LANDMARKS["right_upper_lid"], :2]
        r_ll = lm_norm[KEY_LANDMARKS["right_lower_lid"], :2]
        l_mc = lm_norm[KEY_LANDMARKS["left_mouth_corner"], :2]
        r_mc = lm_norm[KEY_LANDMARKS["right_mouth_corner"], :2]
        u_lip = lm_norm[KEY_LANDMARKS["upper_lip_inner"], :2]
        l_lip = lm_norm[KEY_LANDMARKS["lower_lip_inner"], :2]
        l_chk = lm_norm[KEY_LANDMARKS["left_cheek_center"], :2]
        r_chk = lm_norm[KEY_LANDMARKS["right_cheek_center"], :2]

        eye_mid_y = 0.5 * (le[1] + re[1])
        lip_mid_y = 0.5 * (u_lip[1] + l_lip[1])

        r_inner_brow_h = (eye_mid_y - 0.5 * (l_ib[1] + r_ib[1])) / iod
        r_outer_brow_h = (eye_mid_y - 0.5 * (l_ob[1] + r_ob[1])) / iod
        r_inner_brow_gap = float(np.linalg.norm(r_ib - l_ib)) / iod
        r_lid_aperture = 0.5 * (np.linalg.norm(l_ll - l_ul) + np.linalg.norm(r_ll - r_ul)) / iod
        r_cheek_lift = (eye_mid_y - 0.5 * (l_chk[1] + r_chk[1])) / iod
        r_mouth_width = float(np.linalg.norm(r_mc - l_mc)) / iod
        r_corner_vertical = (lip_mid_y - 0.5 * (l_mc[1] + r_mc[1])) / iod
        r_jaw_aperture = float(np.linalg.norm(l_lip - u_lip)) / iod

        return np.array([
            r_inner_brow_h,
            r_outer_brow_h,
            r_inner_brow_gap,
            r_lid_aperture,
            r_cheek_lift,
            r_mouth_width,
            r_corner_vertical,
            r_jaw_aperture,
        ], dtype=np.float64)

    def calibrate_frame(self, lm_norm: np.ndarray, target_frames: int = 15) -> bool:
        self.calibration_buffer.append(self._raw_ratios(lm_norm))
        if len(self.calibration_buffer) >= target_frames:
            self.baseline_ratios = np.median(np.stack(self.calibration_buffer, axis=0), axis=0)
            return True
        return False

    def compute_au_intensities(self, lm_norm: np.ndarray) -> Dict[str, float]:
        """Returns normalized [0.0 .. 1.0] activation scores for AU1, AU2, AU4, AU5, AU6, AU12, AU15, AU26."""
        curr = self._raw_ratios(lm_norm)
        if self.baseline_ratios is None:
            self.baseline_ratios = curr.copy()

        delta = curr - self.baseline_ratios
        au1 = float(np.clip(delta[0] * 6.5, 0.0, 1.0))
        au2 = float(np.clip(delta[1] * 6.5, 0.0, 1.0))
        au4 = float(np.clip((-delta[2] * 5.0) + (-delta[0] * 3.0), 0.0, 1.0))
        au5 = float(np.clip(delta[3] * 9.0, 0.0, 1.0))
        au6 = float(np.clip(delta[4] * 7.0, 0.0, 1.0))
        au12 = float(np.clip((delta[5] * 4.0) + (delta[6] * 5.0), 0.0, 1.0))
        au15 = float(np.clip(-delta[6] * 6.5, 0.0, 1.0))
        au26 = float(np.clip(delta[7] * 4.5, 0.0, 1.0))

        return {
            "AU1": au1,
            "AU2": au2,
            "AU4": au4,
            "AU5": au5,
            "AU6": au6,
            "AU12": au12,
            "AU15": au15,
            "AU26": au26,
        }


def map_emfacs_prototype(au_scores: Dict[str, float], threshold: float = 0.25) -> str:
    """
    Maps active AU combinations to EMFACS movement prototype labels.
    Note (Paul Ekman Group / FACS Manual): FACS codes visible anatomical muscle movement,
    not verified internal psychological state.
    """
    active = {k for k, v in au_scores.items() if v >= threshold}
    if {"AU6", "AU12"}.issubset(active):
        return "Happiness / Duchenne Prototype (AU6 + AU12)"
    if {"AU1", "AU4", "AU15"}.issubset(active) or ({"AU1", "AU15"}.issubset(active)):
        return "Sadness Movement Prototype (AU1 + AU4 + AU15)"
    if {"AU1", "AU2", "AU5", "AU26"}.issubset(active) or ({"AU1", "AU2", "AU26"}.issubset(active)):
        return "Surprise Movement Prototype (AU1 + AU2 + AU5 + AU26)"
    if {"AU1", "AU2", "AU4", "AU5"}.issubset(active):
        return "Fear / Distress Movement Prototype (AU1 + AU2 + AU4 + AU5)"
    if {"AU4", "AU5"}.issubset(active):
        return "Anger / Concentration Prototype (AU4 + AU5)"
    if active:
        top_au = max(au_scores, key=au_scores.get)
        return f"Isolated Muscle Activation ({top_au}: {FACS_ACTION_UNITS[top_au][0]})"
    return "Neutral Baseline (No suprathreshold AU)"


def detect_micro_expression_bursts(
    au_sequence: np.ndarray,
    fps: float = 30.0,
    onset_thresh: float = 0.24,
    max_duration_ms: float = 500.0,
) -> List[MicroExpressionEvent]:
    """
    Scans a (T, 8) Action Unit time-series matrix for rapid micro-expression bursts
    whose full onset -> apex -> offset duration falls below `max_duration_ms` (<= 500 ms).
    """
    events: List[MicroExpressionEvent] = []
    if au_sequence.shape[0] < 3:
        return events

    max_envelope = np.max(au_sequence, axis=1)
    in_burst = False
    onset = 0

    for t in range(len(max_envelope)):
        val = float(max_envelope[t])
        if not in_burst and val >= onset_thresh:
            in_burst = True
            onset = t
        elif in_burst and (val < onset_thresh * 0.75 or t == len(max_envelope) - 1):
            offset = t
            dur_ms = ((offset - onset + 1) / fps) * 1000.0
            if 60.0 <= dur_ms <= max_duration_ms:
                seg = au_sequence[onset : offset + 1]
                apex_rel = int(np.argmax(np.max(seg, axis=1)))
                apex_frame = onset + apex_rel
                apex_scores = {AU_KEYS[i]: float(au_sequence[apex_frame, i]) for i in range(len(AU_KEYS))}
                dom_aus = [k for k, v in apex_scores.items() if v >= onset_thresh]
                events.append(
                    MicroExpressionEvent(
                        onset_frame=onset,
                        apex_frame=apex_frame,
                        offset_frame=offset,
                        duration_ms=round(dur_ms, 1),
                        dominant_aus=dom_aus,
                        emfacs_prototype=map_emfacs_prototype(apex_scores, onset_thresh),
                        peak_intensity=round(float(np.max(seg)), 3),
                    )
                )
            in_burst = False

    return events


if HAS_TORCH:
    class MicroExpressionSequenceNet(nn.Module):
        """
        PyTorch Deep Learning Temporal Sequence Architecture (Bi-GRU / Bi-LSTM + Temporal Self-Attention)
        for multi-label FACS Action Unit intensity regression and micro-expression spotting.
        Input shape : (Batch, Seq_Len, Feature_Dim=16)  [8 AU strain ratios + 8 first-order velocities]
        Output      : Tuple(au_predictions [Batch, 8], micro_burst_prob [Batch, 1], attention_weights [Batch, Seq_Len])
        """

        def __init__(
            self,
            input_dim: int = 16,
            hidden_dim: int = 64,
            num_layers: int = 2,
            num_aus: int = 8,
            rnn_type: str = "GRU",
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            rnn_cls = nn.GRU if rnn_type.upper() == "GRU" else nn.LSTM
            self.encoder = rnn_cls(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.attn_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1, bias=False),
            )
            self.au_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, num_aus),
                nn.Sigmoid(),
            )
            self.micro_burst_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            rnn_out, _ = self.encoder(x)  # (B, T, 2*H)
            attn_logits = self.attn_proj(rnn_out).squeeze(-1)  # (B, T)
            attn_weights = torch.softmax(attn_logits, dim=-1)
            context = torch.sum(rnn_out * attn_weights.unsqueeze(-1), dim=1)  # (B, 2*H)
            au_preds = self.au_head(context)
            burst_prob = self.micro_burst_head(context)
            return au_preds, burst_prob, attn_weights


class LightweightNumpyGRU:
    """
    Deterministic NumPy Gated Recurrent Unit (GRU) temporal sequence filter so sequence
    inference works out-of-the-box in lightweight edge environments without GPU/PyTorch.
    """

    def __init__(self, input_dim: int = 16, hidden_dim: int = 24, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        scale = 0.25
        self.Wz = rng.normal(0, scale, (input_dim + hidden_dim, hidden_dim))
        self.Wr = rng.normal(0, scale, (input_dim + hidden_dim, hidden_dim))
        self.Wh = rng.normal(0, scale, (input_dim + hidden_dim, hidden_dim))
        self.Wo = rng.normal(0, scale, (hidden_dim, 1))
        self.hidden_dim = hidden_dim

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def predict_burst_probability(self, au_seq: np.ndarray) -> float:
        """Runs GRU recurrence over (T, 8) AU sequence + temporal derivatives."""
        vel = np.vstack([np.zeros((1, au_seq.shape[1])), np.diff(au_seq, axis=0)])
        x_seq = np.hstack([au_seq, vel * 3.0])  # (T, 16)
        h = np.zeros(self.hidden_dim, dtype=np.float64)
        for t in range(x_seq.shape[0]):
            xh = np.concatenate([x_seq[t], h])
            z = self._sigmoid(xh @ self.Wz)
            r = self._sigmoid(xh @ self.Wr)
            xrh = np.concatenate([x_seq[t], r * h])
            h_tilde = np.tanh(xrh @ self.Wh)
            h = (1.0 - z) * h + z * h_tilde
        # Blend learned temporal state energy with rapid derivative impulse score
        kinetic_spike = float(np.max(np.abs(vel)))
        raw_logit = float((h @ self.Wo).item()) + 4.5 * kinetic_spike - 1.1
        return float(self._sigmoid(np.array(raw_logit)))


def blendshapes_52_to_facs_aus(blendshapes: Dict[str, float]) -> Dict[str, float]:
    """
    v2.0 MediaPipe Tasks 52 ARKit 3D Blendshapes -> Paul Ekman FACS Action Unit Mapper.
    Directly converts neural 3D surface expression coefficients into AU1..AU26 intensities.
    """
    g = lambda k: float(blendshapes.get(k, 0.0))
    return {
        "AU1": float(np.clip(g("browInnerUp"), 0.0, 1.0)),
        "AU2": float(np.clip(0.5 * (g("browOuterUpLeft") + g("browOuterUpRight")), 0.0, 1.0)),
        "AU4": float(np.clip(0.5 * (g("browDownLeft") + g("browDownRight")), 0.0, 1.0)),
        "AU5": float(np.clip(0.5 * (g("eyeWideLeft") + g("eyeWideRight")), 0.0, 1.0)),
        "AU6": float(np.clip(0.5 * (g("cheekSquintLeft") + g("cheekSquintRight")), 0.0, 1.0)),
        "AU12": float(np.clip(0.5 * (g("mouthSmileLeft") + g("mouthSmileRight")), 0.0, 1.0)),
        "AU15": float(np.clip(0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")), 0.0, 1.0)),
        "AU26": float(np.clip(g("jawOpen"), 0.0, 1.0)),
    }
