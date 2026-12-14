"""
VitalPulse Heavy AI Engine (PyTorch + Hugging Face Vision Transformer + 3D-CNN rPPG)
Automatically uses NVIDIA CUDA GPU if available, otherwise falls back to CPU.
"""
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.signal import butter, filtfilt

try:
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HeavyExpressionAI:
    """
    Pre-trained Vision Transformer (ViT) for high-accuracy facial expression analysis.
    Downloads automatically (~340 MB) on first run from Hugging Face.
    """
    def __init__(self, model_name: str = "trpakov/vit-face-expression") -> None:
        if not HAS_TRANSFORMERS:
            raise ImportError("Please install transformers: pip install transformers")
        self.device = get_device()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_from_bgr(self, face_bgr: np.ndarray) -> Dict:
        """Accepts an OpenCV BGR face crop and returns expression probabilities."""
        rgb = face_bgr[:, :, ::-1]
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

        id2label = self.model.config.id2label
        scores = {id2label[i]: round(float(probs[i]), 4) for i in range(len(probs))}
        top_label = max(scores, key=scores.get)
        return {
            "device": str(self.device),
            "dominant_expression": top_label,
            "confidence": scores[top_label],
            "all_scores": scores,
        }


class PhysNet3DCNN(nn.Module):
    """
    Spatiotemporal 3D-CNN (PhysNet-style) for deep learning contactless rPPG extraction.
    Input shape: (Batch, 3, Frames, 64, 64) -> Output: (Batch, Frames) BVP waveform.
    Note: Requires pre-trained .pth weights for accurate medical-grade HR estimation.
    """
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=(3, 5, 5), stride=1, padding=(1, 2, 2)),
            nn.BatchNorm3d(16),
            nn.ELU(inplace=True),
            nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ELU(inplace=True),
            nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ELU(inplace=True),
            nn.AdaptiveAvgPool3d((None, 1, 1)),
        )
        self.head = nn.Conv1d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)               # (B, 64, T, 1, 1)
        feat = feat.squeeze(-1).squeeze(-1)  # (B, 64, T)
        bvp = self.head(feat).squeeze(1)     # (B, T)
        return bvp


class HeavyRPPGEngine:
    """Wrapper for 3D-CNN rPPG inference + bandpass FFT BPM calculation."""
    def __init__(self, weights_path: Optional[str] = None) -> None:
        self.device = get_device()
        self.model = PhysNet3DCNN().to(self.device)
        self.has_weights = False
        if weights_path:
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
            self.has_weights = True
        self.model.eval()

    @torch.no_grad()
    def estimate_bpm_from_frames(
        self,
        face_frames_rgb: np.ndarray,
        fps: float = 30.0,
        allow_untrained: bool = False,
    ) -> Dict:
        """
        face_frames_rgb: numpy array of shape (T, 64, 64, 3), values [0..255]
        """
        if not self.has_weights and not allow_untrained:
            raise RuntimeError(
                "PhysNet3DCNN has no pre-trained weights loaded. Pass weights_path or set allow_untrained=True for testing."
            )
        if face_frames_rgb.shape[0] < 60:
            raise ValueError("At least 60 frames (2 seconds @ 30fps) required.")

        x = face_frames_rgb.astype(np.float32) / 255.0
        x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
        tensor = torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0).to(self.device)

        bvp = self.model(tensor)[0].cpu().numpy()

        nyq = 0.5 * fps
        b, a = butter(3, [0.7 / nyq, min(4.0 / nyq, 0.99)], btype="band")
        bvp_filt = filtfilt(b, a, bvp)

        freqs = np.fft.rfftfreq(len(bvp_filt), d=1.0 / fps)
        psd = np.abs(np.fft.rfft(bvp_filt * np.hanning(len(bvp_filt)))) ** 2
        valid = (freqs >= 0.7) & (freqs <= 4.0)
        peak_freq = freqs[valid][np.argmax(psd[valid])]
        bpm = float(peak_freq * 60.0)

        return {
            "device": str(self.device),
            "weights_loaded": self.has_weights,
            "heart_rate_bpm": round(bpm, 2),
            "bvp_signal": np.round(bvp_filt, 4).tolist(),
        }
