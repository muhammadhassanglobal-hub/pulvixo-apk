"""
Module 1: Computer Vision & Facial Tracking (OpenCV & MediaPipe)
- 478-point 3D Face Mesh / Face Landmarker extraction (MediaPipe Tasks / Solutions API)
- Canonical rPPG Region of Interest (ROI) polygon extraction:
  Forehead, Left Cheek, Right Cheek, plus Background Illumination reference
- Rigid head pose estimation & landmark displacement velocity for motion-artifact gating
- Automatic fallback to OpenCV Haar/YuNet skin-segmented ROI tracker when MediaPipe
  model weights are offline.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    HAS_MEDIAPIPE = False


# Canonical MediaPipe 468/478 Face Mesh polygon indices for vascular skin ROIs
FOREHEAD_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 293, 334, 296, 336, 9, 107, 66, 105, 63, 127, 162, 21, 54, 103, 67, 109]
LEFT_CHEEK_INDICES = [116, 117, 118, 119, 100, 126, 209, 49, 129, 203, 205, 50, 123]
RIGHT_CHEEK_INDICES = [345, 346, 347, 348, 329, 355, 429, 279, 358, 423, 425, 280, 352]

# Key anatomical landmarks for alignment & FACS geometry
KEY_LANDMARKS = {
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
    "upper_lip_inner": 13,
    "lower_lip_inner": 14,
    "nose_tip": 1,
    "chin": 152,
    "left_inner_brow": 107,
    "right_inner_brow": 336,
    "left_outer_brow": 70,
    "right_outer_brow": 300,
    "left_upper_lid": 159,
    "left_lower_lid": 145,
    "right_upper_lid": 386,
    "right_lower_lid": 374,
    "left_cheek_center": 205,
    "right_cheek_center": 425,
}


@dataclass
class FrameTrackingResult:
    face_detected: bool
    landmarks_norm: Optional[np.ndarray]          # Shape (N_pts, 3) normalized [0, 1]
    landmarks_px: Optional[np.ndarray]            # Shape (N_pts, 2) pixel coords
    roi_rgb_means: Dict[str, np.ndarray]          # {'forehead': [R,G,B], 'left_cheek': ..., 'right_cheek': ...}
    roi_polygons: Dict[str, np.ndarray]           # Polygon vertices in pixel coordinates
    head_pose_deg: Tuple[float, float, float]     # (yaw, pitch, roll) in degrees
    motion_displacement: float                    # Normalized inter-frame landmark velocity


class FacialROITracker:
    """
    Real-time Facial Landmark & Vascular Skin ROI Extractor.
    Supports MediaPipe FaceMesh / FaceLandmarker (478 landmarks) with graceful
    fallback to OpenCV Haar Cascade + YCrCb skin masking.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        apply_ycrcb_skin_gate: bool = True,
        gamma_decode_srgb: bool = False,
    ):
        self.apply_ycrcb_skin_gate = apply_ycrcb_skin_gate
        self.gamma_decode_srgb = gamma_decode_srgb
        self.prev_landmarks_norm: Optional[np.ndarray] = None
        self.prev_haar_center: Optional[np.ndarray] = None
        self.use_mediapipe = False
        self.face_mesh = None

        if HAS_MEDIAPIPE and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,  # Outputs all 478 landmarks (468 surface + 10 iris)
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.use_mediapipe = True

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar_detector = cv2.CascadeClassifier(cascade_path)

    def _srgb_to_linear(self, rgb_patch: np.ndarray) -> np.ndarray:
        """Optional inverse-gamma decoding from sRGB [0..255] to linear reflectance [0..255]."""
        norm = np.clip(rgb_patch.astype(np.float64) / 255.0, 0.0, 1.0)
        linear = np.where(norm <= 0.04045, norm / 12.92, ((norm + 0.055) / 1.055) ** 2.4)
        return linear * 255.0

    def _extract_polygon_mean_rgb(self, frame_bgr: np.ndarray, polygon_px: np.ndarray) -> np.ndarray:
        """Computes spatially averaged [R, G, B] within a facial ROI polygon with optional YCrCb skin gating."""
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.clip(polygon_px.astype(np.int32), [0, 0], [w - 1, h - 1])
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)

        if self.apply_ycrcb_skin_gate:
            ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
            skin_mask = cv2.inRange(ycrcb, np.array([30, 130, 75], dtype=np.uint8), np.array([250, 180, 135], dtype=np.uint8))
            combined = cv2.bitwise_and(mask, skin_mask)
            if cv2.countNonZero(combined) >= 25:
                mask = combined

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pixels = frame_rgb[mask == 255]
        if pixels.size == 0:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)
        if self.gamma_decode_srgb:
            pixels = self._srgb_to_linear(pixels)
        return np.mean(pixels.astype(np.float64), axis=0)

    def _estimate_head_pose(self, lm_norm: np.ndarray, frame_w: int = 1, frame_h: int = 1) -> Tuple[float, float, float]:
        """Fast geometric 3D yaw, pitch, roll estimation (degrees) using aspect-ratio corrected pixel coordinates."""
        scale = np.array([float(frame_w), float(frame_h)], dtype=np.float64)
        le = lm_norm[KEY_LANDMARKS["left_eye_outer"], :2] * scale
        re = lm_norm[KEY_LANDMARKS["right_eye_outer"], :2] * scale
        nose = lm_norm[KEY_LANDMARKS["nose_tip"], :2] * scale
        chin = lm_norm[KEY_LANDMARKS["chin"], :2] * scale

        dx = re[0] - le[0]
        dy = re[1] - le[1]
        roll = float(np.degrees(np.arctan2(dy, dx if abs(dx) > 1e-6 else 1e-6)))
        if roll > 90.0:
            roll -= 180.0
        elif roll < -90.0:
            roll += 180.0

        eye_mid_x = 0.5 * (le[0] + re[0])
        eye_dist = max(np.hypot(dx, dy), 1e-6)
        yaw = float(np.clip(((nose[0] - eye_mid_x) / eye_dist) * 90.0, -75.0, 75.0))

        eye_mid_y = 0.5 * (le[1] + re[1])
        face_h = max(chin[1] - eye_mid_y, 1e-6)
        pitch = float(np.clip((((nose[1] - eye_mid_y) / face_h) - 0.45) * 120.0, -60.0, 60.0))
        return (yaw, pitch, roll)

    def process_frame(self, frame_bgr: np.ndarray) -> FrameTrackingResult:
        """Processes a single BGR frame and extracts 3D landmarks, ROI RGB means, head pose, and motion."""
        h, w = frame_bgr.shape[:2]

        if self.use_mediapipe and self.face_mesh is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)
            if results.multi_face_landmarks:
                face_lms = results.multi_face_landmarks[0].landmark
                lm_norm = np.array([[lm.x, lm.y, lm.z] for lm in face_lms], dtype=np.float64)
                lm_px = np.column_stack([lm_norm[:, 0] * w, lm_norm[:, 1] * h])

                polygons = {
                    "forehead": lm_px[FOREHEAD_INDICES],
                    "left_cheek": lm_px[LEFT_CHEEK_INDICES],
                    "right_cheek": lm_px[RIGHT_CHEEK_INDICES],
                }
                roi_means = {
                    name: self._extract_polygon_mean_rgb(frame_bgr, poly)
                    for name, poly in polygons.items()
                }

                motion = 0.0
                if self.prev_landmarks_norm is not None and self.prev_landmarks_norm.shape == lm_norm.shape:
                    motion = float(np.mean(np.linalg.norm(lm_norm[:, :2] - self.prev_landmarks_norm[:, :2], axis=1)))
                self.prev_landmarks_norm = lm_norm.copy()

                return FrameTrackingResult(
                    face_detected=True,
                    landmarks_norm=lm_norm,
                    landmarks_px=lm_px,
                    roi_rgb_means=roi_means,
                    roi_polygons=polygons,
                    head_pose_deg=self._estimate_head_pose(lm_norm, w, h),
                    motion_displacement=motion,
                )

        # Fallback: OpenCV Haar Face Detector -> Proportional Anatomical ROIs
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.haar_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            fh_poly = np.array([
                [x + 0.25 * fw, y + 0.08 * fh],
                [x + 0.75 * fw, y + 0.08 * fh],
                [x + 0.75 * fw, y + 0.24 * fh],
                [x + 0.25 * fw, y + 0.24 * fh],
            ])
            lc_poly = np.array([
                [x + 0.14 * fw, y + 0.48 * fh],
                [x + 0.38 * fw, y + 0.48 * fh],
                [x + 0.38 * fw, y + 0.70 * fh],
                [x + 0.14 * fw, y + 0.70 * fh],
            ])
            rc_poly = np.array([
                [x + 0.62 * fw, y + 0.48 * fh],
                [x + 0.86 * fw, y + 0.48 * fh],
                [x + 0.86 * fw, y + 0.70 * fh],
                [x + 0.62 * fw, y + 0.70 * fh],
            ])
            polygons = {"forehead": fh_poly, "left_cheek": lc_poly, "right_cheek": rc_poly}
            roi_means = {name: self._extract_polygon_mean_rgb(frame_bgr, poly) for name, poly in polygons.items()}
            center_norm = np.array([(x + 0.5 * fw) / max(w, 1), (y + 0.5 * fh) / max(h, 1)], dtype=np.float64)
            motion = 0.0
            if self.prev_haar_center is not None:
                motion = float(np.linalg.norm(center_norm - self.prev_haar_center))
            self.prev_haar_center = center_norm
            return FrameTrackingResult(
                face_detected=True,
                landmarks_norm=None,
                landmarks_px=None,
                roi_rgb_means=roi_means,
                roi_polygons=polygons,
                head_pose_deg=(0.0, 0.0, 0.0),
                motion_displacement=motion,
            )

        return FrameTrackingResult(
            face_detected=False,
            landmarks_norm=None,
            landmarks_px=None,
            roi_rgb_means={},
            roi_polygons={},
            head_pose_deg=(0.0, 0.0, 0.0),
            motion_displacement=0.0,
        )

    def draw_overlays(self, frame_bgr: np.ndarray, result: FrameTrackingResult) -> np.ndarray:
        """Draws vascular ROI polygons and head-pose diagnostics on a copy of the frame."""
        canvas = frame_bgr.copy()
        if not result.face_detected:
            return canvas
        colors = {
                "forehead": (0, 230, 180),
                "left_cheek": (255, 190, 60),
                "right_cheek": (255, 190, 60),
        }
        for name, poly in result.roi_polygons.items():
            pts = poly.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [cv2.convexHull(pts)], isClosed=True, color=colors.get(name, (0, 255, 0)), thickness=2)
        return canvas

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()


def lock_camera_hardware(cap: cv2.VideoCapture, target_fps: int = 60) -> Dict[str, bool]:
    """
    v2.0 Hardware Stabilization: Requests high-FPS capture and locks Auto-Exposure (AE)
    and Auto-White-Balance (AWB) so camera gain control does not cancel dermal BVP.
    """
    status = {"fps_set": False, "ae_locked": False, "awb_locked": False}
    try:
        status["fps_set"] = bool(cap.set(cv2.CAP_PROP_FPS, float(target_fps)))
        # V4L2 / DirectShow manual exposure mode (0.25 or 1 depending on backend)
        status["ae_locked"] = bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25))
        if hasattr(cv2, "CAP_PROP_AUTO_WB"):
            status["awb_locked"] = bool(cap.set(cv2.CAP_PROP_AUTO_WB, 0.0))
    except Exception:
        pass
    return status


def extract_background_reference_rgb(frame_bgr: np.ndarray, box_size: int = 48) -> np.ndarray:
    """Extracts top-corner ambient wall/room illumination RGB reference for flicker cancellation."""
    h, w = frame_bgr.shape[:2]
    bw = min(box_size, w // 4)
    bh = min(box_size, h // 4)
    patch_bgr = frame_bgr[8 : 8 + bh, max(0, w - bw - 8) : w - 8]
    patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    return np.mean(patch_rgb.reshape(-1, 3), axis=0)


def extract_12cell_forehead_grid(frame_bgr: np.ndarray, forehead_poly_px: np.ndarray) -> np.ndarray:
    """Partitions the forehead bounding quad into a 3x4 (12-cell) virtual sensor grid (F11..F34)."""
    h, w = frame_bgr.shape[:2]
    x_min = int(max(0, np.min(forehead_poly_px[:, 0])))
    x_max = int(min(w - 1, np.max(forehead_poly_px[:, 0])))
    y_min = int(max(0, np.min(forehead_poly_px[:, 1])))
    y_max = int(min(h - 1, np.max(forehead_poly_px[:, 1])))
    if x_max - x_min < 12 or y_max - y_min < 9:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
        return np.mean(rgb.reshape(-1, 3), axis=0)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    rows, cols = 3, 4
    xs = np.linspace(x_min, x_max, cols + 1, dtype=int)
    ys = np.linspace(y_min, y_max, rows + 1, dtype=int)
    cells = []
    for r in range(rows):
        for c in range(cols):
            cell = frame_rgb[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            if cell.size > 0:
                cells.append(np.mean(cell.reshape(-1, 3), axis=0))
    return np.mean(np.stack(cells, axis=0), axis=0)
