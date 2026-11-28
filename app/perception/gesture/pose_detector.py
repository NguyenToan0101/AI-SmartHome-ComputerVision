"""Body Pose Gesture Recognition using MediaPipe Pose Landmarker.

NOTE: no body-pose gesture is enabled any more, so the gesture pipeline does not run this detector.
Arm raising gestures (RAISE_BOTH_ARMS, RAISE_LEFT_ARM, RAISE_RIGHT_ARM) are disabled to prevent false
positives during two-hand interactions, and ARMS_CROSSED was removed from the catalog.
Kept as the place to add body poses later; detect() currently only returns the landmarks.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

log = logging.getLogger("perception.pose")


class PoseGestureDetector:
    def __init__(self, model_path: Path, min_confidence: float = 0.55):
        self._min_confidence = min_confidence
        self._landmarker: mp_vision.PoseLandmarker | None = None
        self._available = False

        if not model_path.exists():
            log.warning("Pose model not found at %s. Pose gestures disabled.", model_path)
            return

        try:
            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=min_confidence,
                min_pose_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
            self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
            self._available = True
            log.info("PoseLandmarker initialized successfully from %s", model_path.name)
        except Exception as exc:
            log.warning("Failed to initialize PoseLandmarker: %s. Pose gestures disabled.", exc)
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def detect(self, frame_bgr: Any, timestamp_ms: int) -> tuple[str | None, float, list[Any] | None]:
        """Detect body pose gestures in a BGR video frame.
        
        No pose gesture is detected (arm raises disabled, ARMS_CROSSED removed): returns the landmarks only.
        """
        if not self._available or self._landmarker is None:
            return None, 0.0, None

        try:
            if isinstance(frame_bgr, np.ndarray):
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            elif isinstance(frame_bgr, mp.Image):
                mp_image = frame_bgr
            else:
                dummy = np.zeros((100, 100, 3), dtype=np.uint8)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)

            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            log.debug("Pose detection error: %s", exc)
            return None, 0.0, None

        if not result.pose_landmarks or not result.pose_landmarks[0]:
            return None, 0.0, None

        landmarks = result.pose_landmarks[0]
        if len(landmarks) < 17:
            return None, 0.0, landmarks

        # Note: RAISE_BOTH_ARMS, RAISE_LEFT_ARM, RAISE_RIGHT_ARM are disabled
        return None, 0.0, landmarks

    def close(self) -> None:
        if self._landmarker:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
            self._available = False
