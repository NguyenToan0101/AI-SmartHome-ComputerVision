"""Face detection + face embedding with the OpenCV Zoo models (no GPU, no extra dependency).

- Detector: YuNet (``cv2.FaceDetectorYN``) -> box, 5 landmarks (right eye, left eye, nose tip,
  right mouth corner, left mouth corner) and a score.
- Recognizer: SFace (``cv2.FaceRecognizerSF``) -> 128-d feature of the aligned 112x112 face.
  Features are L2-normalized here, so the cosine similarity of two faces is a plain dot product.

An engine instance is NOT thread-safe (OpenCV DNN nets); create one per thread.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectedFace:
    box: tuple[int, int, int, int]  # x, y, w, h (pixels of the analyzed frame)
    landmarks: np.ndarray  # (5, 2): right eye, left eye, nose, right mouth corner, left mouth corner
    score: float
    raw: np.ndarray  # YuNet row (15 values) used by FaceRecognizerSF.alignCrop

    @property
    def size(self) -> int:
        return int(min(self.box[2], self.box[3]))

    @property
    def area(self) -> int:
        return int(self.box[2] * self.box[3])


@dataclass(frozen=True)
class FaceObservation:
    face: DetectedFace
    embedding: np.ndarray  # (128,) float32, L2-normalized
    sharpness: float  # variance of the Laplacian of the aligned face (higher = sharper)
    yaw: float  # approx. degrees, 0 = looking at the camera, sign = left / right
    pitch: float  # approx. degrees, 0 = straight, sign = up / down


def estimate_pose(landmarks: np.ndarray) -> tuple[float, float]:
    """Rough head yaw / pitch (degrees) from the 5 landmarks. Good enough to measure pose diversity."""
    right_eye, left_eye, nose, right_mouth, left_mouth = (np.asarray(p, dtype=np.float64) for p in landmarks)
    eye_mid = (right_eye + left_eye) / 2.0
    mouth_mid = (right_mouth + left_mouth) / 2.0
    inter_eye = float(np.linalg.norm(left_eye - right_eye)) or 1.0
    # Turning the head moves the nose tip sideways relative to the eyes (~0.5 inter-eye distance at 45 deg)
    yaw = float(np.clip((nose[0] - eye_mid[0]) / inter_eye * 90.0, -90.0, 90.0))
    face_height = float(mouth_mid[1] - eye_mid[1]) or 1.0
    # Frontal face: the nose tip sits ~55% of the way from the eyes to the mouth
    ratio = (nose[1] - eye_mid[1]) / face_height
    pitch = float(np.clip((ratio - 0.55) * 120.0, -90.0, 90.0))
    return yaw, pitch


def normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class FaceEngine:
    def __init__(
        self,
        detector_model: Path,
        recognizer_model: Path,
        score_threshold: float = 0.85,
        nms_threshold: float = 0.3,
        top_k: int = 50,
    ):
        for path in (detector_model, recognizer_model):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Face model not found: {path}\nRun: python scripts/download_models.py"
                )
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_model), "", (320, 320), score_threshold, nms_threshold, top_k
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_model), "")
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        """Faces in a BGR frame, largest first."""
        h, w = frame.shape[:2]
        if self._input_size != (w, h):
            self._detector.setInputSize((w, h))
            self._input_size = (w, h)
        _, rows = self._detector.detect(frame)
        if rows is None:
            return []
        faces = []
        for row in rows:
            x, y, bw, bh = (int(round(v)) for v in row[:4])
            landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            faces.append(DetectedFace((x, y, bw, bh), landmarks, float(row[14]), np.asarray(row, dtype=np.float32)))
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    def observe(self, frame: np.ndarray, face: DetectedFace) -> FaceObservation:
        """Embedding + quality measures of one detected face."""
        aligned = self._recognizer.alignCrop(frame, face.raw)
        feature = normalize(self._recognizer.feature(aligned))
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        yaw, pitch = estimate_pose(face.landmarks)
        return FaceObservation(face, feature, sharpness, yaw, pitch)


def resize_for_analysis(frame: np.ndarray, max_side: int = 960) -> np.ndarray:
    """Downscale big frames (phone videos are 1080p+) to keep detection fast."""
    h, w = frame.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
