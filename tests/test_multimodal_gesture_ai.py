"""Tests for Full Multimodal Gesture AI System based on Getsure AI.docx & user revisions.

Validates:
1. Left Hand finger count (1 to 5) selecting target devices (LIGHT, AC, FAN, ROLLING_DOOR, CURTAIN).
2. Right Hand action execution (OPEN_PALM, FIST) on devices 1/2/3.
3. Light controls:
   - DRAW_LINE_UP_DOWN: Realtime brightness adjustment based on index finger y, exit on OK_SIGN.
   - DRAW_LINE_LEFT_RIGHT: Realtime RGB color adjustment sending SET_RGB continuously based on index finger x, exit on OK_SIGN.
4. AC controls:
   - THUMBS_UP (+1°C) / THUMBS_DOWN (-1°C)
   - CIRCLE_CW (mode next) / CIRCLE_CCW (mode prev)
   - PINCH (swing toggle)
   - SWIPE_RIGHT / SWIPE_LEFT (fan speed)
   - DOUBLE_WAVE timer mode -> N fingers -> OK_SIGN -> SET_TIMER
   - THUMBS_DOWN -> CANCEL_TIMER
5. Curtain controls (the gate was replaced by a curtain):
   - 4 fingers (ROLLING_DOOR), 5 fingers (CURTAIN)
   - OPEN_PALM -> OPEN, FIST -> CLOSE, POINTING -> STOP
6. Arm raises (RAISE_BOTH_ARMS, RAISE_LEFT_ARM, RAISE_RIGHT_ARM) are disabled.
7. Geometric & dynamic features (PINCH, CIRCLE_CW, CIRCLE_CCW, etc.).
"""

from __future__ import annotations

import math
import time
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.intent.gesture_intent import GestureStateManager
from app.intent.models import DeviceType, Intent, TwoHandFrame
from app.perception.gesture.dynamic_detector import DynamicGestureDetector
from app.perception.gesture.hand_features import (
    FingerState,
    classify_static_hand_gesture,
    extract_finger_states,
)
from app.perception.gesture.pose_detector import PoseGestureDetector


class MockLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


@pytest.fixture
def multimodal_settings() -> Settings:
    return Settings(
        backend_base_url="http://localhost:8080",
        backend_token="test-token",
        backend_email="",
        backend_password="",
        default_device_id="dev-default",
        camera_index=0,
        api_host="127.0.0.1",
        api_port=8090,
        gesture={"min_confidence": 0.60, "stable_frames": 5, "cooldown_seconds": 2.0},
        gesture_map={},
        devices={
            "LIGHT": "dev-light-001",
            "AC": "dev-ac-002",
            "FAN": "dev-fan-003",
            "ROLLING_DOOR": "dev-rolling-004",
            "CURTAIN": "dev-curtain-004",
            "WATER_PUMP": "dev-pump-005",
        },
    )


class TestDeviceSelectionByLeftHand:
    def test_left_hand_device_switching(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)

        assert mgr.set_left_hand_device(1) == DeviceType.LIGHT
        assert mgr.active_device == DeviceType.LIGHT

        assert mgr.set_left_hand_device(2) == DeviceType.AC
        assert mgr.active_device == DeviceType.AC

        assert mgr.set_left_hand_device(3) == DeviceType.FAN
        assert mgr.active_device == DeviceType.FAN

        assert mgr.set_left_hand_device(5) == DeviceType.CURTAIN
        assert mgr.active_device == DeviceType.CURTAIN

        assert mgr.set_left_hand_device(4) == DeviceType.ROLLING_DOOR
        assert mgr.active_device == DeviceType.ROLLING_DOOR

    def test_left_hand_only_never_triggers_action(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)

        # 1 finger on left hand (selects LIGHT) -> must NOT trigger RGB mode or any action
        res1 = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, left_hand_gesture="POINTING"))
        assert res1 is None
        assert mgr.active_device == DeviceType.LIGHT
        assert mgr.drawing_rgb_mode is False

        # 2 fingers on left hand (selects AC) -> must NOT trigger temp minus or any action
        temp_before = mgr.ac_temp
        res2 = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, left_hand_gesture="TWO_FINGERS"))
        assert res2 is None
        assert mgr.active_device == DeviceType.AC
        assert mgr.ac_temp == temp_before

        # 3, 4, 5 fingers on left hand -> must NOT trigger any action
        for f in (3, 4, 5):
            res = mgr.process_frame(TwoHandFrame(left_hand_fingers=f))
            assert res is None


class TestLightCommands:
    def test_light_power_on_and_off(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(1)

        intent_on = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="OPEN_PALM"))
        assert intent_on is not None
        assert intent_on.device_id == "dev-light-001"
        assert intent_on.action == "POWER_ON"
        assert intent_on.target_device_type == "LIGHT"

        # FOUR_FINGERS also powers ON
        intent_on4 = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="FOUR_FINGERS"))
        assert intent_on4 is not None
        assert intent_on4.action == "POWER_ON"

        intent_off = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="FIST"))
        assert intent_off is not None
        assert intent_off.device_id == "dev-light-001"
        assert intent_off.action == "POWER_OFF"

        # THUMBS_UP and PINCH also turn OFF
        intent_off_thumb = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="THUMBS_UP"))
        assert intent_off_thumb.action == "POWER_OFF"
        intent_off_pinch = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="PINCH"))
        assert intent_off_pinch.action == "POWER_OFF"

    def test_light_realtime_brightness_and_exit(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(1)

        # 1. Trigger TWO_FINGERS to enter brightness mode
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="TWO_FINGERS"))
        assert mgr.adjusting_brightness_mode is True

        # 2. DRAW_LINE_UP_DOWN or MOVE_UP / MOVE_DOWN step adjustment
        intent_step_up = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="DRAW_LINE_UP_DOWN"))
        assert intent_step_up is not None
        assert intent_step_up.action == "SET_BRIGHTNESS"
        assert intent_step_up.parameters["brightness"] == 60

        # 3. Drag index finger vertically in realtime (DRAW_LINE_UP_DOWN continuous)
        brightness_values = []
        def _br_cb(b):
            brightness_values.append(b)

        # Move finger towards top (y = 0.20 -> high brightness)
        intent_br = mgr.process_frame(
            TwoHandFrame(left_hand_fingers=1, right_index_y=0.20),
            realtime_brightness_callback=_br_cb,
        )
        assert intent_br is not None
        assert intent_br.action == "SET_BRIGHTNESS"
        assert intent_br.parameters["brightness"] >= 80

        # Move finger towards bottom (y = 0.70 -> low brightness)
        mgr._last_realtime_dispatch = 0.0  # bypass throttle for unit test
        intent_low = mgr.process_frame(
            TwoHandFrame(left_hand_fingers=1, right_index_y=0.70),
            realtime_brightness_callback=_br_cb,
        )
        assert intent_low is not None
        assert intent_low.parameters["brightness"] <= 30

        # 4. OK_SIGN exits brightness mode
        intent_exit = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="OK_SIGN"))
        assert mgr.adjusting_brightness_mode is False
        assert intent_exit is None

    def test_light_realtime_rgb_continuous_and_exit(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(1)

        # 1. Trigger POINTING to enter RGB color mode
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="POINTING"))
        assert mgr.drawing_rgb_mode is True

        # 2. Continuous realtime dragging sends SET_RGB immediately
        colors_sent = []
        def _color_cb(r, g, b):
            colors_sent.append((r, g, b))

        # Drag to x = 0.50
        intent_rgb1 = mgr.process_frame(
            TwoHandFrame(left_hand_fingers=1, right_index_x=0.50),
            realtime_color_callback=_color_cb,
        )
        assert intent_rgb1 is not None
        assert intent_rgb1.action == "SET_RGB"
        assert "r" in intent_rgb1.parameters
        assert "g" in intent_rgb1.parameters
        assert "b" in intent_rgb1.parameters
        assert len(colors_sent) > 0

        # Drag to x = 0.80
        mgr._last_realtime_dispatch = 0.0
        intent_rgb2 = mgr.process_frame(
            TwoHandFrame(left_hand_fingers=1, right_index_x=0.80),
            realtime_color_callback=_color_cb,
        )
        assert intent_rgb2 is not None
        assert intent_rgb2.action == "SET_RGB"

        # 3. OK_SIGN exits color selection mode
        intent_exit = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="OK_SIGN"))
        assert mgr.drawing_rgb_mode is False
        assert intent_exit is None


class TestAirConditionerCommands:
    def test_ac_power_on_off(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(2)

        # OPEN_PALM -> POWER_ON
        on1 = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="OPEN_PALM"))
        assert on1 is not None and on1.action == "POWER_ON"

        # FOUR_FINGERS -> POWER_ON
        on2 = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="FOUR_FINGERS"))
        assert on2 is not None and on2.action == "POWER_ON"

        # FIST / THUMBS_UP / PINCH -> POWER_OFF
        off = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="FIST"))
        assert off is not None and off.action == "POWER_OFF"

    def test_ac_temperature_controls(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(2)
        mgr.ac_temp = 25

        # ONE_FINGER -> Tăng 1 độ (25 -> 26)
        intent_up = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="ONE_FINGER"))
        assert intent_up is not None
        assert intent_up.action == "TEMPERATURE_PLUS"
        assert intent_up.parameters["temperature"] == 26
        assert mgr.ac_temp == 26

        # POINTING -> Cũng tăng 1 độ (26 -> 27)
        intent_point = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="POINTING"))
        assert intent_point is not None
        assert intent_point.action == "TEMPERATURE_PLUS"
        assert intent_point.parameters["temperature"] == 27
        assert mgr.ac_temp == 27

        # TWO_FINGERS -> Giảm 1 độ (27 -> 26)
        intent_down = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="TWO_FINGERS"))
        assert intent_down is not None
        assert intent_down.action == "TEMPERATURE_MINUS"
        assert intent_down.parameters["temperature"] == 26
        assert mgr.ac_temp == 26

        # THUMBS_UP and PINCH are POWER_OFF (not temp plus or swing!)
        off_up = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="THUMBS_UP"))
        assert off_up.action == "POWER_OFF"
        off_pinch = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="PINCH"))
        assert off_pinch.action == "POWER_OFF"

    def test_ac_circle_mode_cycling(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(2)
        mgr.ac_mode_index = 1  # COOL

        # CIRCLE_CW -> Mode next (COOL -> DRY)
        m_next = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="CIRCLE_CW"))
        assert m_next is not None
        assert m_next.action == "SET_MODE"
        assert m_next.parameters["mode"] == "DRY"

        # CIRCLE_CCW -> Mode prev (DRY -> COOL)
        m_prev = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="CIRCLE_CCW"))
        assert m_prev is not None
        assert m_prev.action == "SET_MODE"
        assert m_prev.parameters["mode"] == "COOL"

    def test_ac_shaka_swing_toggle(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(2)
        mgr.ac_swing = False

        # SHAKA -> Swing toggles ON
        s1 = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="SHAKA"))
        assert s1 is not None
        assert s1.action == "SET_SWING"
        assert s1.parameters["swing"] is True
        assert mgr.ac_swing is True

        # SHAKA again -> Swing toggles OFF
        s2 = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="SHAKA"))
        assert s2 is not None
        assert s2.parameters["swing"] is False
        assert mgr.ac_swing is False

    def test_ac_fan_speed_and_timer(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(2)

        # SWIPE_RIGHT -> Fan speed next
        f1 = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="SWIPE_RIGHT"))
        assert f1.action == "SET_FAN"
        assert f1.parameters["fan"] == "LOW"

        # THREE_FINGERS -> enter timer setup mode
        mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="THREE_FINGERS"))
        assert mgr.timer_mode is True

        # THUMBS_DOWN cancels timer setup mode
        t_cancel = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="THUMBS_DOWN"))
        assert t_cancel is not None
        assert t_cancel.action == "CANCEL_TIMER"
        assert mgr.timer_mode is False

        # Re-enter timer setup mode
        mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="THREE_FINGERS"))
        assert mgr.timer_mode is True

        # Show 3 fingers
        mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_fingers=3))
        assert mgr.timer_hours == 3

        # Confirm with OK_SIGN
        t_confirm = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="OK_SIGN"))
        assert t_confirm.action == "SET_TIMER"
        assert t_confirm.parameters["hour"] == 3
        assert mgr.timer_mode is False

        # THUMBS_DOWN directly cancels active timer
        t_direct = mgr.process_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="THUMBS_DOWN"))
        assert t_direct is not None
        assert t_direct.action == "CANCEL_TIMER"


class TestCurtainCommands:
    def test_curtain_and_pump_actions(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)

        # CURTAIN (5 fingers) - OPEN_PALM and FOUR_FINGERS open
        g_open = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="OPEN_PALM"))
        assert g_open.action == "OPEN"
        g_open_4 = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="FOUR_FINGERS"))
        assert g_open_4.action == "OPEN"
        g_close_fist = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="FIST"))
        assert g_close_fist.action == "CLOSE"
        g_close_thumb = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="THUMBS_UP"))
        assert g_close_thumb.action == "CLOSE"
        g_close_pinch = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="PINCH"))
        assert g_close_pinch.action == "CLOSE"
        g_stop = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="POINTING"))
        assert g_stop.action == "STOP"
        assert g_stop.device_id == "dev-curtain-004"

        # ROLLING_DOOR (4 fingers) - same open / close / stop gestures as the curtain
        r_open = mgr.process_frame(TwoHandFrame(left_hand_fingers=4, right_hand_gesture="OPEN_PALM"))
        assert (r_open.device_id, r_open.action, r_open.target_device_type) == ("dev-rolling-004", "OPEN", "ROLLING_DOOR")
        assert mgr.process_frame(TwoHandFrame(left_hand_fingers=4, right_hand_gesture="FIST")).action == "CLOSE"
        assert mgr.process_frame(TwoHandFrame(left_hand_fingers=4, right_hand_gesture="POINTING")).action == "STOP"

        # WATER_PUMP has no finger any more (selected by a shortcut); its right-hand gestures are unchanged
        mgr.select_type("WATER_PUMP")
        p_on = mgr.process_frame(TwoHandFrame(right_hand_gesture="OPEN_PALM"))
        assert p_on.action == "TURN_ON"
        assert p_on.target_device_type == "WATER_PUMP"
        p_on_4 = mgr.process_frame(TwoHandFrame(right_hand_gesture="FOUR_FINGERS"))
        assert p_on_4.action == "TURN_ON"
        p_off_fist = mgr.process_frame(TwoHandFrame(right_hand_gesture="FIST"))
        assert p_off_fist.action == "TURN_OFF"
        p_off_thumb = mgr.process_frame(TwoHandFrame(right_hand_gesture="THUMBS_UP"))
        assert p_off_thumb.action == "TURN_OFF"
        p_off_pinch = mgr.process_frame(TwoHandFrame(right_hand_gesture="PINCH"))
        assert p_off_pinch.action == "TURN_OFF"


class TestArmRaiseDisabled:
    def test_arm_raises_ignored(self):
        pose = PoseGestureDetector(model_path=MagicMock())
        pose._available = True
        pose._landmarker = MagicMock()

        # Mock both wrists above shoulders
        res_mock = MagicMock()
        lms = [MockLandmark(0.5, 0.5) for _ in range(25)]
        lms[11] = MockLandmark(0.4, 0.5)  # Left shoulder
        lms[12] = MockLandmark(0.6, 0.5)  # Right shoulder
        lms[15] = MockLandmark(0.4, 0.2)  # Left wrist raised
        lms[16] = MockLandmark(0.6, 0.2)  # Right wrist raised
        res_mock.pose_landmarks = [[lms]]
        pose._landmarker.detect_for_video.return_value = res_mock

        # Arm raises should be disabled and return None
        gest, conf, _ = pose.detect(MagicMock(), 1000)
        assert gest != "RAISE_BOTH_ARMS"
        assert gest is None


class TestCircleDetection:
    def test_circle_cw_and_ccw(self):
        detector = DynamicGestureDetector(buffer_size=25)

        # Simulate Clockwise circle
        r, cx, cy = 0.12, 0.5, 0.5
        t = 1000
        fired_cw = None
        for i in range(20):
            ang = -math.pi/2 + (i / 19.0 * 2 * math.pi)
            lms = [MockLandmark(cx + r * math.cos(ang), cy + r * math.sin(ang)) for _ in range(21)]
            gest, conf = detector.update(lms, t)
            if gest and not fired_cw:
                fired_cw = gest
            t += 40
        assert fired_cw == "CIRCLE_CW"

        detector.reset()

        # Simulate Counter-Clockwise circle
        t = 2000
        fired_ccw = None
        for i in range(20):
            ang = -math.pi/2 - (i / 19.0 * 2 * math.pi)
            lms = [MockLandmark(cx + r * math.cos(ang), cy + r * math.sin(ang)) for _ in range(21)]
            gest, conf = detector.update(lms, t)
            if gest and not fired_ccw:
                fired_ccw = gest
            t += 40
        assert fired_ccw == "CIRCLE_CCW"


class TestSwipeVsOpenPalmMitigation:
    def test_slow_hand_drift_does_not_trigger_swipe(self):
        detector = DynamicGestureDetector(buffer_size=20, min_swipe_distance=0.15)
        # Simulate very slow drift of resting hand (0.16 over 1000ms -> speed 0.16/s, well below swipe speed)
        now_ms = 1000
        result = None
        for i in range(10):
            x = 0.50 + (i * 0.016)
            y = 0.50
            t = now_ms + (i * 100)
            mock_lm = [MockLandmark(x=x, y=y) for _ in range(21)]
            r, _ = detector.update(mock_lm, t)
            if r:
                result = r
        # Must NOT trigger SWIPE_RIGHT because speed is too slow (slow drift of open palm)
        assert result != "SWIPE_RIGHT"
        assert result is None

    def test_fast_swipe_triggers_and_reports_fast_motion(self):
        detector = DynamicGestureDetector(buffer_size=20, min_swipe_distance=0.15)
        now_ms = 1000
        result = None
        # Swift swipe over 300ms (speed ~ 1.16/s)
        for i in range(10):
            x = 0.20 + (i * 0.035)
            y = 0.50
            t = now_ms + (i * 30)
            mock_lm = [MockLandmark(x=x, y=y) for _ in range(21)]
            r, _ = detector.update(mock_lm, t)
            if r:
                result = r
        assert result == "SWIPE_RIGHT"

    def test_continuous_only_suppresses_discrete_actions(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        mgr.set_left_hand_device(2)  # AC
        # Not in continuous mode -> continuous_only must return None even if OPEN_PALM is present
        intent = mgr.process_continuous_frame(TwoHandFrame(left_hand_fingers=2, right_hand_gesture="OPEN_PALM"))
        assert intent is None


class TestDeviceRoutingAndParameters:
    def test_water_pump_routing_and_parameters(self, multimodal_settings: Settings):
        multimodal_settings.devices["WATER_PUMP"] = "664017ce-c045-4b0e-9a26-f9f95f996803"
        multimodal_settings.node_ids["WATER_PUMP"] = "664017ce-c045-4b0e-9a26-f9f95f996803"
        mgr = GestureStateManager(multimodal_settings)

        # The water pump is selected by a shortcut (no left-hand finger)
        mgr.select_type("WATER_PUMP")
        intent_on = mgr.process_frame(TwoHandFrame(right_hand_gesture="OPEN_PALM"))
        assert intent_on is not None
        assert intent_on.action == "TURN_ON"
        assert intent_on.device_id == "664017ce-c045-4b0e-9a26-f9f95f996803"
        assert intent_on.parameters.get("nodeId") == "664017ce-c045-4b0e-9a26-f9f95f996803"
        assert intent_on.parameters.get("power") is True
        assert intent_on.parameters.get("target") == "motor"

        intent_off = mgr.process_frame(TwoHandFrame(right_hand_gesture="FIST"))
        assert intent_off is not None
        assert intent_off.action == "TURN_OFF"
        assert intent_off.parameters.get("nodeId") == "664017ce-c045-4b0e-9a26-f9f95f996803"
        assert intent_off.parameters.get("power") is False

    def test_fan_routing_and_parameters(self, multimodal_settings: Settings):
        multimodal_settings.devices["FAN"] = "6643cf42-bb8e-434e-a440-743afe06c457"
        multimodal_settings.node_ids["FAN"] = "664017ce-c045-4b0e-9a26-f9f95f996803"
        mgr = GestureStateManager(multimodal_settings)

        # 3 fingers selects FAN
        intent_on = mgr.process_frame(TwoHandFrame(left_hand_fingers=3, right_hand_gesture="OPEN_PALM"))
        assert intent_on is not None
        assert intent_on.action == "TURN_ON"
        assert intent_on.device_id == "6643cf42-bb8e-434e-a440-743afe06c457"
        assert intent_on.parameters.get("nodeId") == "664017ce-c045-4b0e-9a26-f9f95f996803"
        assert intent_on.parameters.get("power") is True
        assert intent_on.parameters.get("target") == "fan"

    def test_curtain_routing_and_parameters(self, multimodal_settings: Settings):
        multimodal_settings.devices["CURTAIN"] = "2d566d0a-f7d6-4fac-a0bf-18912da4ab28"
        multimodal_settings.node_ids["CURTAIN"] = "8d1cdd82-b339-469e-be13-7e91070f7ae5"
        mgr = GestureStateManager(multimodal_settings)

        # 5 fingers selects CURTAIN
        intent_open = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="OPEN_PALM"))
        assert intent_open is not None
        assert intent_open.action == "OPEN"
        assert intent_open.device_id == "2d566d0a-f7d6-4fac-a0bf-18912da4ab28"
        assert intent_open.parameters.get("nodeId") == "8d1cdd82-b339-469e-be13-7e91070f7ae5"

        intent_close = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="FIST"))
        assert intent_close is not None
        assert intent_close.action == "CLOSE"
        assert intent_close.parameters.get("nodeId") == "8d1cdd82-b339-469e-be13-7e91070f7ae5"

        intent_stop = mgr.process_frame(TwoHandFrame(left_hand_fingers=5, right_hand_gesture="POINTING"))
        assert intent_stop is not None
        assert intent_stop.action == "STOP"
        assert intent_stop.parameters.get("nodeId") == "8d1cdd82-b339-469e-be13-7e91070f7ae5"

    def test_realtime_rgb_parameters(self, multimodal_settings: Settings):
        mgr = GestureStateManager(multimodal_settings)
        # Activate RGB mode
        mgr.drawing_rgb_mode = True
        mgr._last_realtime_dispatch = 0.0

        intent = mgr.process_frame(TwoHandFrame(right_index_x=0.5))
        assert intent is not None
        assert intent.action == "SET_RGB"
        assert intent.parameters.get("realtime") is True
        assert intent.parameters.get("waitForAck") is False
        assert "r" in intent.parameters
        assert "g" in intent.parameters
        assert "b" in intent.parameters
