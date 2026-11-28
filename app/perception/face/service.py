"""Build the Face AI components from Settings (config.yaml `face:` + .env)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...config import PROJECT_ROOT, Settings
from .engine import FaceEngine
from .gallery import FaceGallery
from .recognizer import TrackerConfig
from .trainer import TrainingConfig


def _num(cfg: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        return default


def face_home_id(settings: Settings) -> str:
    return str(settings.face.get("home_id") or settings.gesture_home_id or "").strip()


def camera_index(settings: Settings) -> int:
    return int(_num(settings.face, "camera_index", settings.camera_index))


def model_paths(settings: Settings) -> tuple[Path, Path]:
    cfg = settings.face
    return (PROJECT_ROOT / cfg.get("detector_model", "models/face_detection_yunet_2023mar.onnx"),
            PROJECT_ROOT / cfg.get("recognizer_model", "models/face_recognition_sface_2021dec.onnx"))


def build_engine(settings: Settings) -> FaceEngine:
    detector, recognizer = model_paths(settings)
    return FaceEngine(detector, recognizer, score_threshold=_num(settings.face, "detect_score", 0.85))


def build_gallery(settings: Settings, home_id: str) -> FaceGallery:
    cfg = settings.face
    directory = PROJECT_ROOT / cfg.get("gallery_dir", "data/faces") / (home_id or "local")
    gallery = FaceGallery(
        directory,
        match_threshold=_num(cfg, "match_threshold", 0.40),
        min_margin=_num(cfg, "min_margin", 0.06),
        learn_threshold_bonus=_num(cfg, "learn_threshold_bonus", 0.12),
        learn_novelty=_num(cfg, "learn_novelty", 0.88),
        max_adaptive_samples=int(_num(cfg, "max_adaptive_samples", 30)),
    )
    gallery.load()
    return gallery


def training_config(settings: Settings) -> TrainingConfig:
    return TrainingConfig.from_dict(settings.face)


def tracker_config(settings: Settings) -> TrackerConfig:
    cfg = settings.face
    return TrackerConfig(
        unlock_threshold=_num(cfg, "unlock_threshold", 0.48),
        stable_frames=int(_num(cfg, "stable_frames", 5)),
        unlock_cooldown_seconds=_num(cfg, "unlock_cooldown_seconds", 15.0),
        unknown_report_frames=int(_num(cfg, "unknown_report_frames", 25)),
    )
