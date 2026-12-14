"""
FastAPI Production Backend Server for Pulvixo Health Suite
Exposes REST endpoints for batch RGB time-series rPPG analysis (POS / CHROM / GREEN),
FACS micro-expression burst detection, and FDA/IMDRF SaMD Bland-Altman benchmarking.

Run locally with:
    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
"""
from dataclasses import asdict
import os
import threading
from typing import Dict, List, Optional
import numpy as np

try:
    from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile, File
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

from vitalpulse.rppg_engine import analyze_rppg_window, fuse_multi_roi_rgb
from vitalpulse.micro_expression_dl import LightweightNumpyGRU, detect_micro_expression_bursts
from vitalpulse.samd_validation import evaluate_bland_altman_and_errors
from vitalpulse.clinical_db_and_report import VitalPulseSQLiteStore


MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB upload cap


if HAS_FASTAPI:
    app = FastAPI(
        title="Pulvixo Health & AI Engine API",
        version="4.0.0",
        description="Contactless rPPG (POS/CHROM/GREEN), FACS Micro-Expression Analysis, and FDA SaMD Benchmarking API",
    )

    _cors_env = os.getenv("PULVIXO_CORS_ORIGINS", "http://localhost,http://127.0.0.1,capacitor://localhost,https://localhost")
    _allowed_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    _API_KEY = os.getenv("PULVIXO_API_KEY", "").strip()

    def _verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if _API_KEY and x_api_key != _API_KEY:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    class RPPGRequest(BaseModel):
        fps: float = Field(default=30.0, gt=5.0, le=240.0)
        algorithm: str = Field(default="POS", description="POS, CHROM, or GREEN")
        roi_rgb: Dict[str, List[List[float]]] = Field(
            description="Map of ROI name (forehead, left_cheek, right_cheek) to Nx3 RGB arrays"
        )

    class BenchmarkRequest(BaseModel):
        reference_ecg_bpm: List[float]
        predicted_rppg_bpm: List[float]

    class FACSSequenceRequest(BaseModel):
        fps: float = Field(default=30.0, gt=5.0, le=240.0)
        au_sequence: List[List[float]] = Field(description="Tx8 Action Unit activation matrix [0..1]")

    _gru_instance = LightweightNumpyGRU()

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "engine": "Pulvixo v4.0"}

    @app.post("/api/v1/rppg/analyze")
    def api_analyze_rppg(req: RPPGRequest) -> Dict:
        roi_arrays: Dict[str, np.ndarray] = {}
        for k, v in req.roi_rgb.items():
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 30 and arr.shape[1] == 3:
                roi_arrays[k] = arr
        if not roi_arrays:
            raise HTTPException(
                status_code=400,
                detail="At least one ROI with >= 30 RGB frames of shape (N, 3) is required.",
            )
        fused_rgb, weights = fuse_multi_roi_rgb(roi_arrays, req.fps)
        est = analyze_rppg_window(fused_rgb, fps=req.fps, algorithm=req.algorithm)
        return {
            "algorithm": est.algorithm,
            "heart_rate_bpm": round(est.heart_rate_bpm, 2),
            "spectral_snr_db": round(est.spectral_snr_db, 2),
            "sdnn_ms": round(est.sdnn_ms, 2),
            "rmssd_ms": round(est.rmssd_ms, 2),
            "respiration_cpm": round(est.respiration_cpm, 2),
            "roi_fusion_weights": weights,
            "bvp_signal": est.bvp_signal.round(4).tolist(),
        }

    @app.post("/api/v1/facs/micro-expressions")
    def api_analyze_facs(req: FACSSequenceRequest) -> Dict:
        seq = np.asarray(req.au_sequence, dtype=np.float64)
        if seq.ndim != 2 or seq.shape[1] != 8:
            raise HTTPException(status_code=400, detail="au_sequence must have shape (T, 8).")
        bursts = detect_micro_expression_bursts(seq, fps=req.fps)
        prob = _gru_instance.predict_burst_probability(seq)
        return {
            "gru_micro_burst_probability": round(prob, 4),
            "detected_bursts": [asdict(b) for b in bursts],
        }

    @app.post("/api/v1/samd/benchmark")
    def api_samd_benchmark(req: BenchmarkRequest) -> Dict:
        try:
            rep = evaluate_bland_altman_and_errors(
                np.asarray(req.reference_ecg_bpm),
                np.asarray(req.predicted_rppg_bpm),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return asdict(rep)

    db_store = VitalPulseSQLiteStore()

    class SaveSessionRequest(BaseModel):
        subject_id: str = "SUBJ-001"
        fitzpatrick_type: str = "III"
        metrics: Dict[str, float | str]

    @app.post("/api/v3/sessions", dependencies=[Depends(_verify_api_key)])
    def api_save_session(req: SaveSessionRequest) -> Dict:
        saved = db_store.save_scan(req.subject_id, req.fitzpatrick_type, req.metrics)
        saved["integrity_verified"] = db_store.verify_scan_integrity(saved["scan_id"])
        return saved

    @app.get("/api/v3/sessions", dependencies=[Depends(_verify_api_key)])
    def api_list_sessions() -> Dict:
        return {"sessions": db_store.list_recent_scans(25)}

    # --- Heavy AI GPU Endpoints (v2) ---
    _heavy_expr_model_lock = threading.Lock()
    _heavy_expr_model_instance = None

    def _get_heavy_expr_model():
        global _heavy_expr_model_instance
        if _heavy_expr_model_instance is None:
            with _heavy_expr_model_lock:
                if _heavy_expr_model_instance is None:
                    from vitalpulse.heavy_ai_engine import HeavyExpressionAI
                    _heavy_expr_model_instance = HeavyExpressionAI()
        return _heavy_expr_model_instance

    @app.get("/api/v2/ai/status")
    def ai_hardware_status() -> Dict:
        from vitalpulse.heavy_ai_engine import get_device
        return {"device": str(get_device()), "heavy_ai_ready": True}

    @app.post("/api/v2/ai/expression", dependencies=[Depends(_verify_api_key)])
    def api_heavy_expression(file: UploadFile = File(...)) -> Dict:
        """Upload a face image/frame (JPG/PNG) for ViT Deep Learning analysis (sync route runs in threadpool)."""
        if not HAS_CV2:
            raise HTTPException(status_code=503, detail="OpenCV is not installed on the server.")
        contents = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image exceeds 5 MB limit.")
        arr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")
        model = _get_heavy_expr_model()
        return model.predict_from_bgr(img_bgr)
