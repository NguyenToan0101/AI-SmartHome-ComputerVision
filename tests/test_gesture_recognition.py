"""Tests for Gesture AI: Static Gestures, Dynamic Motion, Body Pose, Debouncing, and Thresholding."""

from __future__ import annotations

from app.intent.catalog import GESTURE_BY_ID

import time
from unittest.mock import MagicMock

import pytest

from app.config import GestureMapping, Settings, normalize_gesture_name
from app.intent.gesture_intent import gesture_to_intent
from app.intent.models import GestureResult
from app.perception.gesture.debounce import GestureDebouncer
from app.perception.gesture.dynamic_detector import DynamicGestureDetector, PointSample


@pytest.fixture
def test_settings() -> Settings:
    mappings = {
        "OPEN_PALM": GestureMapping(device_id="dev-led-01", action="POWER_ON"),
        "FIST": GestureMapping(device_id="dev-led-01", action="POWER_OFF"),
        "THUMBS_UP": GestureMapping(device_id="dev-led-01", action="POWER_ON"),
        "THUMBS_DOWN": GestureMapping(device_id="dev-led-01", action="POWER_OFF"),
        "POINTING": GestureMapping(device_id="dev-led-01", action="SET_BRIGHTNESS", parameters={"brightness": 80}),
        "SWIPE_LEFT": GestureMapping(device_id="dev-led-01", action="SET_RGB", parameters={"r": 255, "g": 0, "b": 0}),
        "SWIPE_RIGHT": GestureMapping(device_id="dev-led-01", action="SET_RGB", parameters={"r": 0, "g": 255, "b": 0}),
        "WAVE": GestureMapping(device_id="dev-led-01", action="POWER_ON"),
        "RAISE_BOTH_ARMS": GestureMapping(device_id="dev-led-01", action="POWER_ON"),
        "RAISE_LEFT_ARM": GestureMapping(device_id="dev-led-01", action="POWER_OFF"),
        "RAISE_RIGHT_ARM": GestureMapping(device_id="dev-led-01", action="POWER_ON"),
    }
    return Settings(
        backend_base_url="http://localhost:8080",
        backend_token="",
        backend_email="",
        backend_password="",
        default_device_id="dev-led-01",
        camera_index=0,
        api_host="127.0.0.1",
        api_port=8090,
        gesture={"min_confidence": 0.60, "stable_frames": 5, "cooldown_seconds": 2.0},
        gesture_map=mappings,
    )


class TestGestureNormalization:
    def test_canned_names_normalization(self):
        assert normalize_gesture_name("Open_Palm") == "OPEN_PALM"
        assert normalize_gesture_name("Closed_Fist") == "FIST"
        assert normalize_gesture_name("Thumb_Up") == "THUMBS_UP"
        assert normalize_gesture_name("Thumb_Down") == "THUMBS_DOWN"
        assert normalize_gesture_name("Pointing_Up") == "POINTING"
        assert normalize_gesture_name("Victory") == "VICTORY"
        assert normalize_gesture_name("swipe_left") == "SWIPE_LEFT"
        assert normalize_gesture_name("raise_both_arms") == "RAISE_BOTH_ARMS"
        assert normalize_gesture_name("Shaka") == "SHAKA"
        assert normalize_gesture_name("Hang_Loose") == "SHAKA"


class TestStaticGestures:
    def test_open_palm_maps_to_power_on(self, test_settings: Settings):
        res = GestureResult(gesture="OPEN_PALM", confidence=0.88)
        intent = gesture_to_intent(res, test_settings)
        assert intent is not None
        assert intent.action == "POWER_ON"
        assert intent.device_id == "dev-led-01"

    def test_fist_maps_to_power_off(self, test_settings: Settings):
        res = GestureResult(gesture="FIST", confidence=0.92)
        intent = gesture_to_intent(res, test_settings)
        assert intent is not None
        assert intent.action == "POWER_OFF"

    def test_canned_mediapipe_name_compatibility(self, test_settings: Settings):
        res = GestureResult(gesture="Open_Palm", confidence=0.85)
        intent = gesture_to_intent(res, test_settings)
        assert intent is not None
        assert intent.action == "POWER_ON"

    def test_low_confidence_discarded(self, test_settings: Settings):
        res = GestureResult(gesture="OPEN_PALM", confidence=0.45)
        intent = gesture_to_intent(res, test_settings)
        assert intent is None

    def test_unmapped_gesture_discarded(self, test_settings: Settings):
        res = GestureResult(gesture="UNKNOWN_GESTURE", confidence=0.95)
        intent = gesture_to_intent(res, test_settings)
        assert intent is None


class TestDebounceAndCooldown:
    def test_stable_frames_requirement(self):
        debouncer = GestureDebouncer(stable_frames=4, cooldown_seconds=2.0)
        # Frames 1-3: should not fire
        assert debouncer.update("OPEN_PALM") is None
        assert debouncer.update("OPEN_PALM") is None
        assert debouncer.update("OPEN_PALM") is None
        assert debouncer.progress == 0.75

        # Frame 4: fires!
        fired = debouncer.update("OPEN_PALM")
        assert fired == "OPEN_PALM"

    def test_holding_gesture_does_not_refire_during_cooldown(self):
        debouncer = GestureDebouncer(stable_frames=3, cooldown_seconds=2.0)
        debouncer.update("OPEN_PALM")
        debouncer.update("OPEN_PALM")
        fired = debouncer.update("OPEN_PALM")
        assert fired == "OPEN_PALM"
        assert debouncer.cooling_down is True

        # Continue holding for next 10 frames -> must swallow everything
        for _ in range(10):
            assert debouncer.update("OPEN_PALM") is None

    def test_tracking_loss_resets_counter(self):
        debouncer = GestureDebouncer(stable_frames=4, cooldown_seconds=2.0)
        debouncer.update("OPEN_PALM")
        debouncer.update("OPEN_PALM")
        assert debouncer.progress == 0.50

        # Hand lost
        assert debouncer.update(None) is None
        assert debouncer.progress == 0.0

        # Restarting gesture requires full 4 frames again
        assert debouncer.update("OPEN_PALM") is None
        assert debouncer.progress == 0.25


class TestDynamicGestures:
    def test_swipe_left_detection(self):
        detector = DynamicGestureDetector(buffer_size=20, min_swipe_distance=0.15)
        # Simulate hand moving rapidly from x=0.75 down to x=0.40 over 300ms
        now_ms = 1000
        result = None
        conf = 0.0

        for i in range(10):
            x = 0.75 - (i * 0.038)  # moves right to left -> dx < 0
            y = 0.50 + (i * 0.002)
            t = now_ms + (i * 30)
            mock_lm = [MagicMock(x=x, y=y) for _ in range(21)]
            r, c = detector.update(mock_lm, t)
            if r:
                result, conf = r, c

        assert result == "SWIPE_LEFT"
        assert conf >= 0.65

    def test_swipe_right_detection(self):
        detector = DynamicGestureDetector(buffer_size=20, min_swipe_distance=0.15)
        # Simulate hand moving from x=0.20 up to x=0.55 over 300ms
        now_ms = 1000
        result = None
        conf = 0.0

        for i in range(10):
            x = 0.20 + (i * 0.038)  # moves left to right -> dx > 0
            y = 0.50
            t = now_ms + (i * 30)
            mock_lm = [MagicMock(x=x, y=y) for _ in range(21)]
            r, c = detector.update(mock_lm, t)
            if r:
                result, conf = r, c

        assert result == "SWIPE_RIGHT"
        assert conf >= 0.65

    def test_wave_gesture_detection(self):
        detector = DynamicGestureDetector(buffer_size=30, min_wave_cycles=2)
        now_ms = 1000
        # Oscillate hand horizontally: 0.4 -> 0.6 -> 0.4 -> 0.6 -> 0.4
        xs = [0.40, 0.46, 0.53, 0.60, 0.52, 0.45, 0.38, 0.47, 0.55, 0.62, 0.54, 0.46, 0.39, 0.48, 0.58]
        result = None
        conf = 0.0

        for i, x in enumerate(xs):
            mock_lm = [MagicMock(x=x, y=0.5) for _ in range(21)]
            r, c = detector.update(mock_lm, now_ms + (i * 45))
            if r:
                result, conf = r, c

        assert result == "WAVE"
        assert conf >= 0.70


class TestPoseArmRaiseGestures:
    def test_raise_both_arms_logic(self):
        from app.perception.gesture.pose_detector import PoseGestureDetector
        detector = PoseGestureDetector.__new__(PoseGestureDetector)
        detector._available = True
        detector._min_confidence = 0.55

        # Both wrists higher than shoulders — arm raise gestures are intentionally disabled
        mock_lms = [MagicMock(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
        mock_lms[11].y = 0.45  # left shoulder
        mock_lms[12].y = 0.45  # right shoulder
        mock_lms[15].y = 0.20  # left wrist (raised)
        mock_lms[16].y = 0.20  # right wrist (raised)

        mock_result = MagicMock()
        mock_result.pose_landmarks = [mock_lms]
        detector._landmarker = MagicMock()
        detector._landmarker.detect_for_video.return_value = mock_result

        gesture, conf, _ = detector.detect(MagicMock(), 1000)
        assert gesture is None  # Arm raises disabled

    def test_arms_crossed_is_no_longer_a_gesture(self):
        from app.perception.gesture.pose_detector import PoseGestureDetector
        detector = PoseGestureDetector.__new__(PoseGestureDetector)
        detector._available = True
        detector._min_confidence = 0.55

        mock_lms = [MagicMock(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
        mock_lms[11].x, mock_lms[11].y = 0.40, 0.45  # left shoulder
        mock_lms[12].x, mock_lms[12].y = 0.60, 0.45  # right shoulder
        mock_lms[15].x, mock_lms[15].y = 0.58, 0.55  # left wrist crossed over to right side
        mock_lms[16].x, mock_lms[16].y = 0.42, 0.55  # right wrist crossed over to left side

        mock_result = MagicMock()
        mock_result.pose_landmarks = [mock_lms]
        detector._landmarker = MagicMock()
        detector._landmarker.detect_for_video.return_value = mock_result

        gesture, conf, _ = detector.detect(MagicMock(), 1000)
        assert gesture is None
        assert "ARMS_CROSSED" not in GESTURE_BY_ID
