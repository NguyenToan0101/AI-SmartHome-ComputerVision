"""Learn a person's face from the enrollment video recorded in the SYNA app.

Pipeline:
1. Read the video at ``train_fps`` (auto-detect a rotated phone video), downscale big frames.
2. Keep frames with exactly one dominant face that is big and sharp enough; compute its SFace
   embedding and head pose (yaw / pitch).
3. Drop outliers (another person walking by): samples far from the person's centroid.
4. Pick a diverse set: the sharpest samples of every pose bucket (front, left, right, up, down),
   up to ``max_samples``.
5. Check the result: enough samples and the head really turned left and right.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .engine import FaceEngine, FaceObservation, normalize, resize_for_analysis

log = logging.getLogger("perception.face.trainer")

ROTATIONS: list[int | None] = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]


@dataclass(frozen=True)
class TrainingConfig:
    train_fps: float = 8.0
    min_face_size: int = 80
    min_sharpness: float = 35.0
    min_samples: int = 8
    max_samples: int = 48
    min_yaw_range: float = 25.0
    outlier_similarity: float = 0.30
    pose_bucket_degrees: float = 12.0
    per_bucket: int = 3

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "TrainingConfig":
        def num(key: str, default: float) -> float:
            try:
                return float(cfg.get(key, default))
            except (TypeError, ValueError):
                return default

        return cls(
            train_fps=num("train_fps", cls.train_fps),
            min_face_size=int(num("min_face_size", cls.min_face_size)),
            min_sharpness=num("min_sharpness", cls.min_sharpness),
            min_samples=int(num("min_samples", cls.min_samples)),
            max_samples=int(num("max_samples", cls.max_samples)),
            min_yaw_range=num("min_yaw_range", cls.min_yaw_range),
        )


@dataclass
class TrainingOutcome:
    ok: bool
    message: str
    embeddings: np.ndarray | None = None
    samples_used: int = 0
    quality: float = 0.0
    yaw_range: float = 0.0
    pitch_range: float = 0.0
    frames_read: int = 0
    faces_found: int = 0
    rejected: dict[str, int] = field(default_factory=dict)


def _rotate(frame: np.ndarray, rotation: int | None) -> np.ndarray:
    return frame if rotation is None else cv2.rotate(frame, rotation)


def _read_frames(video_path: Path, train_fps: float) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / max(train_fps, 0.5))))
    frames: list[np.ndarray] = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(resize_for_analysis(frame))
            index += 1
    finally:
        cap.release()
    return frames


def _best_rotation(engine: FaceEngine, frames: list[np.ndarray]) -> int | None:
    """Phone videos may be stored sideways: use the rotation that finds the most faces."""
    probe = frames[:: max(1, len(frames) // 8)][:8]
    best, best_hits = None, -1
    for rotation in ROTATIONS:
        hits = sum(1 for f in probe if engine.detect(_rotate(f, rotation)))
        if hits > best_hits:
            best, best_hits = rotation, hits
        if hits == len(probe):
            break
    return best


def extract_observations(engine: FaceEngine, frames: list[np.ndarray], cfg: TrainingConfig,
                         rejected: dict[str, int]) -> list[FaceObservation]:
    rotation = _best_rotation(engine, frames) if frames else None
    observations = []
    for frame in frames:
        frame = _rotate(frame, rotation)
        faces = engine.detect(frame)
        if not faces:
            rejected["no_face"] = rejected.get("no_face", 0) + 1
            continue
        main = faces[0]
        if len(faces) > 1 and faces[1].area > 0.5 * main.area:
            rejected["several_faces"] = rejected.get("several_faces", 0) + 1
            continue
        if main.size < cfg.min_face_size:
            rejected["too_small"] = rejected.get("too_small", 0) + 1
            continue
        obs = engine.observe(frame, main)
        if obs.sharpness < cfg.min_sharpness:
            rejected["blurry"] = rejected.get("blurry", 0) + 1
            continue
        observations.append(obs)
    return observations


def select_samples(observations: list[FaceObservation], cfg: TrainingConfig) -> tuple[list[FaceObservation], float]:
    """Remove outliers then keep the sharpest samples of each pose bucket. Returns (selected, quality)."""
    if not observations:
        return [], 0.0
    embeddings = np.vstack([o.embedding for o in observations])
    keep = np.ones(len(observations), dtype=bool)
    for _ in range(3):  # iterate: the centroid gets cleaner once outliers are gone
        centroid = normalize(embeddings[keep].mean(axis=0))
        keep = (embeddings @ centroid) >= cfg.outlier_similarity
        if not keep.any():
            return [], 0.0
    inliers = [o for o, k in zip(observations, keep) if k]

    buckets: dict[tuple[int, int], list[FaceObservation]] = {}
    for obs in inliers:
        key = (int(round(obs.yaw / cfg.pose_bucket_degrees)), int(round(obs.pitch / cfg.pose_bucket_degrees)))
        buckets.setdefault(key, []).append(obs)
    selected: list[FaceObservation] = []
    leftovers: list[FaceObservation] = []
    for group in buckets.values():
        group.sort(key=lambda o: o.sharpness, reverse=True)
        selected.extend(group[: cfg.per_bucket])
        leftovers.extend(group[cfg.per_bucket:])
    if len(selected) > cfg.max_samples:
        selected.sort(key=lambda o: o.sharpness, reverse=True)
        selected = selected[: cfg.max_samples]
    elif len(selected) < cfg.max_samples:
        leftovers.sort(key=lambda o: o.sharpness, reverse=True)
        selected.extend(leftovers[: cfg.max_samples - len(selected)])

    chosen = np.vstack([o.embedding for o in selected])
    centroid = normalize(chosen.mean(axis=0))
    quality = float(np.clip(np.median(chosen @ centroid), 0.0, 1.0))
    return selected, quality


def evaluate(selected: list[FaceObservation], quality: float, cfg: TrainingConfig,
             frames_read: int, faces_found: int, rejected: dict[str, int]) -> TrainingOutcome:
    base = dict(frames_read=frames_read, faces_found=faces_found, rejected=rejected)
    if frames_read == 0:
        return TrainingOutcome(False, "Không đọc được video. Hãy quay lại.", **base)
    if faces_found == 0:
        reason = "khuôn mặt quá nhỏ" if rejected.get("too_small") else \
            "ảnh bị mờ" if rejected.get("blurry") else \
            "có nhiều người trong khung hình" if rejected.get("several_faces") else "không thấy khuôn mặt"
        return TrainingOutcome(False, f"Không học được khuôn mặt ({reason}). Đưa mặt gần camera, đủ sáng và quay lại.",
                               **base)
    if len(selected) < cfg.min_samples:
        return TrainingOutcome(False, f"Chỉ có {len(selected)} khung hình rõ mặt (cần {cfg.min_samples}). "
                                      "Quay chậm hơn, đủ ánh sáng và giữ mặt trong khung.", **base)
    yaws = [o.yaw for o in selected]
    pitches = [o.pitch for o in selected]
    yaw_range = float(max(yaws) - min(yaws))
    pitch_range = float(max(pitches) - min(pitches))
    if yaw_range < cfg.min_yaw_range / 2:
        return TrainingOutcome(False, "Chưa quay đủ góc: hãy từ từ quay mặt sang trái rồi sang phải.",
                               samples_used=len(selected), quality=quality, yaw_range=yaw_range,
                               pitch_range=pitch_range, **base)
    message = f"Đã học {len(selected)} góc mặt (quay ngang {yaw_range:.0f}°, ngẩng/cúi {pitch_range:.0f}°)."
    if yaw_range < cfg.min_yaw_range:
        message += " Nên quay lại với góc nghiêng rộng hơn để nhận diện tốt hơn."
    return TrainingOutcome(True, message, embeddings=np.vstack([o.embedding for o in selected]),
                           samples_used=len(selected), quality=quality, yaw_range=yaw_range,
                           pitch_range=pitch_range, **base)


def train_from_video(engine: FaceEngine, video_path: Path, cfg: TrainingConfig) -> TrainingOutcome:
    try:
        frames = _read_frames(Path(video_path), cfg.train_fps)
    except ValueError as exc:
        log.warning("%s", exc)
        return TrainingOutcome(False, "Không mở được video khuôn mặt (định dạng không hỗ trợ).")
    rejected: dict[str, int] = {}
    observations = extract_observations(engine, frames, cfg, rejected)
    selected, quality = select_samples(observations, cfg)
    outcome = evaluate(selected, quality, cfg, len(frames), len(observations), rejected)
    log.info("Face training on %s: ok=%s frames=%d faces=%d used=%d quality=%.2f yaw=%.0f rejected=%s",
             Path(video_path).name, outcome.ok, outcome.frames_read, outcome.faces_found,
             outcome.samples_used, outcome.quality, outcome.yaw_range, outcome.rejected)
    return outcome
