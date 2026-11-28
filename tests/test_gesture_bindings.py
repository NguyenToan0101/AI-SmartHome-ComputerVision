"""Tests for the gesture catalog, default gestures (left hand selects, right hand controls) and user shortcuts."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.intent.bindings import BindingStore, BindingValidationError, validate_shortcuts
from app.intent.catalog import (
    ACTION_BY_ID,
    DEFAULT_BINDINGS,
    DEFAULT_GESTURE_KEYS,
    GESTURE_BY_ID,
    Binding,
    split_binding_key,
)
from app.intent.devices import DeviceRegistry
from app.intent.gesture_intent import GestureStateManager
from app.intent.models import GestureResult, TwoHandFrame
from app.perception.gesture.hand_features import classify_static_hand_gesture
from app.perception.gesture.two_hand_detector import TwoHandGestureDetector


class P:
    def __init__(self, x: float, y: float):
        self.x, self.y, self.z = x, y, 0.0


def make_hand(thumb: str = "fold", index=False, middle=False, ring=False, pinky=False, ox=0.5, oy=0.7):
    """Synthetic right hand, palm facing camera. thumb in {fold, up, down, left, right, side}."""
    pts = [P(ox, oy)] * 21
    pts = list(pts)
    pts[0] = P(ox, oy)  # wrist
    # Finger MCP x offsets (index..pinky) and tip directions (up = -y)
    for (mcp, pip, dip, tip), dx, ext in (
        ((5, 6, 7, 8), -0.06, index),
        ((9, 10, 11, 12), -0.02, middle),
        ((13, 14, 15, 16), 0.02, ring),
        ((17, 18, 19, 20), 0.06, pinky),
    ):
        pts[mcp] = P(ox + dx, oy - 0.20)
        if ext:
            pts[pip] = P(ox + dx, oy - 0.27)
            pts[dip] = P(ox + dx, oy - 0.32)
            pts[tip] = P(ox + dx, oy - 0.37)
        else:
            pts[pip] = P(ox + dx, oy - 0.25)
            pts[dip] = P(ox + dx, oy - 0.20)
            pts[tip] = P(ox + dx, oy - 0.16)
    pts[1] = P(ox - 0.05, oy - 0.04)
    pts[2] = P(ox - 0.09, oy - 0.08)  # thumb MCP
    pts[3] = P(ox - 0.11, oy - 0.10)
    tips = {
        "fold": P(ox + 0.00, oy - 0.10),
        "up": P(ox - 0.10, oy - 0.26),
        "down": P(ox - 0.10, oy + 0.06),
        "left": P(ox - 0.27, oy - 0.09),
        "side": P(ox - 0.26, oy - 0.10),  # out to the side: L-shape with an upward index
    }
    pts[4] = tips[thumb]
    return pts


class TestNewStaticGestures:
    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            (dict(thumb="left"), "THUMB_LEFT"),
            (dict(thumb="up"), "THUMBS_UP"),
            (dict(thumb="down"), "THUMBS_DOWN"),
            (dict(thumb="fold"), "FIST"),
            (dict(pinky=True), "PINKY_UP"),
            (dict(index=True, pinky=True), "ROCK"),
            (dict(thumb="side", index=True, pinky=True), "ILOVEYOU"),
            (dict(thumb="side", pinky=True), "SHAKA"),
            (dict(thumb="side", index=True), "FINGER_GUN"),
            (dict(index=True), "POINTING"),
            (dict(index=True, middle=True), "TWO_FINGERS"),
        ],
    )
    def test_classification(self, kwargs, expected):
        name, conf = classify_static_hand_gesture(make_hand(**kwargs))
        assert name == expected
        assert conf >= 0.85

    def test_canned_pointing_wins_over_finger_gun(self):
        name, _ = classify_static_hand_gesture(
            make_hand(thumb="side", index=True), canned_name="Pointing_Up", canned_score=0.8
        )
        assert name == "POINTING"


class TestTwoHandDetector:
    def test_hand_heart(self):
        det = TwoHandGestureDetector()
        left = make_hand(ox=0.40)
        right = make_hand(ox=0.60)
        # Touch thumb tips (bottom) and index tips (top) in the middle
        left[4], right[4] = P(0.50, 0.62), P(0.51, 0.62)
        left[8], right[8] = P(0.50, 0.42), P(0.51, 0.42)
        assert det.update(left, right, 0)[0] == "HAND_HEART"

    def _run(self, det, l_from, l_to, r_from, r_to):
        result = None
        for i in range(8):
            t = i / 7
            lx = l_from + (l_to - l_from) * t
            rx = r_from + (r_to - r_from) * t
            name, _ = det.update(make_hand(ox=lx), make_hand(ox=rx), i * 60)
            result = result or name
        return result

    def test_hands_apart_and_together(self):
        assert self._run(TwoHandGestureDetector(), 0.40, 0.25, 0.60, 0.75) == "HANDS_APART"
        assert self._run(TwoHandGestureDetector(), 0.25, 0.40, 0.75, 0.60) == "HANDS_TOGETHER"

    def test_one_hand_swipe_is_not_two_hand_gesture(self):
        assert self._run(TwoHandGestureDetector(), 0.30, 0.30, 0.55, 0.85) is None


class TestCatalog:
    def test_default_bindings_reference_catalog(self):
        for ctx, table in DEFAULT_BINDINGS.items():
            for key, binding in table.items():
                hand, gesture = split_binding_key(key)
                assert gesture in GESTURE_BY_ID, gesture
                assert not GESTURE_BY_ID[gesture].reserved
                assert hand in GESTURE_BY_ID[gesture].hands
                assert ctx in ACTION_BY_ID[binding.action].contexts, (ctx, binding.action)
                assert key in DEFAULT_GESTURE_KEYS

    def test_default_left_hand_selects_device_by_finger_count(self):
        left = {split_binding_key(k)[1]: b.target for k, b in DEFAULT_BINDINGS["GLOBAL"].items() if k.startswith("LEFT:")}
        assert left == {
            "POINTING": "LIGHT", "TWO_FINGERS": "AC", "THREE_FINGERS": "FAN",
            "FOUR_FINGERS": "ROLLING_DOOR", "OPEN_PALM": "CURTAIN",
        }

    def test_finger_gun_switches_lights(self):
        assert DEFAULT_BINDINGS["LIGHT"]["RIGHT:FINGER_GUN"] == Binding("DEVICE_NEXT")
        assert "RIGHT:SWIPE_RIGHT" not in DEFAULT_BINDINGS["LIGHT"]
        assert "RIGHT:SWIPE_LEFT" not in DEFAULT_BINDINGS["LIGHT"]

    def test_hands_per_category(self):
        assert GESTURE_BY_ID["ROCK"].hands == ("RIGHT", "LEFT")
        assert GESTURE_BY_ID["WAVE"].hands == ("RIGHT",)
        assert GESTURE_BY_ID["HAND_HEART"].hands == ("BOTH",)
        assert GESTURE_BY_ID["HANDS_APART"].hands == ("BOTH",)


class TestShortcutValidation:
    def test_valid_kinds_are_normalized(self):
        result = validate_shortcuts({
            "rock": {"action": "SELECT_DEVICE", "target": "fan-2"},  # bare gesture = right hand
            "LEFT:FIST": {"action": "RUN_SCENE", "target": "scene-1"},
            "RIGHT:WAVE": {"action": "GROUP_ON", "target": "group-1"},
            "BOTH:HAND_HEART": {"action": "RUN_SCENE", "target": "scene-2"},
            "COMBO:THUMBS_UP+PINKY_UP": {"action": "GROUP_OFF", "target": "group-1"},
            "LEFT:SHAKA": None,  # removed
        })
        assert result == {
            "RIGHT:ROCK": Binding("SELECT_DEVICE", "fan-2"),
            "LEFT:FIST": Binding("RUN_SCENE", "scene-1"),
            "RIGHT:WAVE": Binding("GROUP_ON", "group-1"),
            "BOTH:HAND_HEART": Binding("RUN_SCENE", "scene-2"),
            "COMBO:THUMBS_UP+PINKY_UP": Binding("GROUP_OFF", "group-1"),
        }

    @pytest.mark.parametrize("key", [
        "LEFT:POINTING",  # 1 ngón tay trái = Đèn
        "LEFT:OPEN_PALM",  # 5 ngón tay trái = Rèm
        "RIGHT:FIST",  # tắt thiết bị
        "RIGHT:FINGER_GUN",  # đổi đèn
        "RIGHT:MOVE_UP",  # chế độ độ sáng
        "RIGHT:VICTORY",  # alias of TWO_FINGERS
        "COMBO:POINTING+ROCK",  # left part is a default gesture
        "COMBO:ROCK+FIST",  # right part is a default gesture
    ])
    def test_default_gestures_cannot_be_used(self, key):
        with pytest.raises(BindingValidationError, match="mặc định"):
            validate_shortcuts({key: {"action": "RUN_SCENE", "target": "s"}})

    @pytest.mark.parametrize("key,message", [
        ("RIGHT:OK_SIGN", "hệ thống"),
        ("LEFT:WAVE", "không thực hiện được"),  # left hand has no dynamic gestures
        ("RIGHT:HAND_HEART", "không thực hiện được"),  # two-hand gesture must use BOTH
        ("BOTH:ROCK", "không thực hiện được"),
        ("COMBO:ROCK", "dạng TRÁI"),
        ("COMBO:ROCK+WAVE", "tĩnh một tay"),
        ("FOOT:ROCK", "Tay không hợp lệ"),
        ("RIGHT:NOPE", "không tồn tại"),
    ])
    def test_invalid_gestures(self, key, message):
        with pytest.raises(BindingValidationError, match=message):
            validate_shortcuts({key: {"action": "RUN_SCENE", "target": "s"}})

    def test_only_shortcut_actions_with_target(self):
        with pytest.raises(BindingValidationError, match="không dùng được cho phím tắt"):
            validate_shortcuts({"RIGHT:ROCK": "POWER_ON"})
        with pytest.raises(BindingValidationError, match="cần chọn đối tượng"):
            validate_shortcuts({"RIGHT:ROCK": "RUN_SCENE"})

    def test_combo_part_cannot_also_be_a_single_shortcut(self):
        with pytest.raises(BindingValidationError, match="kết hợp"):
            validate_shortcuts({
                "COMBO:FIST+ROCK": {"action": "RUN_SCENE", "target": "s1"},
                "LEFT:FIST": {"action": "RUN_SCENE", "target": "s2"},
            })
        # The same gesture on the OTHER hand is fine
        validate_shortcuts({
            "COMBO:FIST+ROCK": {"action": "RUN_SCENE", "target": "s1"},
            "LEFT:ROCK": {"action": "RUN_SCENE", "target": "s2"},
        })


@pytest.fixture
def settings_with_store(tmp_path) -> Settings:
    return Settings(
        backend_base_url="http://localhost:8080",
        backend_token="",
        backend_email="",
        backend_password="",
        default_device_id="dev-default",
        camera_index=0,
        api_host="127.0.0.1",
        api_port=8090,
        gesture={},
        gesture_map={},
        devices={"LIGHT": "dev-light", "AC": "dev-ac", "FAN": "dev-fan", "CURTAIN": "dev-curtain", "WATER_PUMP": "dev-pump"},
        bindings_path=tmp_path / "bindings.yaml",
    )


TARGETS = {
    "devices": [
        {"id": "l-ceiling", "name": "Đèn trần phòng khách", "deviceType": "LED", "roomName": "Phòng khách",
         "nodeId": "n1", "defaultDevice": True},
        {"id": "l-desk", "name": "Đèn bàn", "deviceType": "LIGHT", "defaultDevice": True},
        {"id": "l-bed", "name": "Đèn ngủ", "deviceType": "LIGHT", "defaultDevice": True},
        {"id": "fan-1", "name": "Quạt phòng khách", "deviceType": "FAN", "nodeId": "n3", "defaultDevice": True},
        {"id": "fan-2", "name": "Quạt phòng ngủ", "deviceType": "FAN", "nodeId": "n4"},
        {"id": "c-living", "name": "Rèm phòng khách", "gestureType": "CURTAIN", "deviceType": "ROLLING_DOOR",
         "nodeId": "n2", "defaultDevice": True},
        {"id": "ac-bed", "name": "Điều hòa phòng ngủ", "deviceType": "AIR_CONDITIONER", "defaultDevice": True},
        {"id": "door", "name": "Cửa cuốn gara", "deviceType": "ROLLING_DOOR", "nodeId": "n5", "defaultDevice": True},
        {"id": "pump", "name": "Máy bơm", "deviceType": "WATER_PUMP", "nodeId": "n6"},
        {"id": "sensor", "name": "Cảm biến", "deviceType": "TEMPERATURE_SENSOR"},
    ],
    "scenes": [{"id": "scene-1", "name": "Xem phim"}],
    "groups": [{"id": "group-1", "name": "Đèn tầng 1"}],
}


def manager(settings: Settings, shortcuts: dict | None = None) -> GestureStateManager:
    registry = DeviceRegistry()
    registry.update_from_backend(TARGETS)
    mgr = GestureStateManager(settings, devices=registry)
    if shortcuts:
        mgr.bindings.set_shortcuts(shortcuts)
    return mgr


class TestDeviceRegistry:
    def test_backend_order_types_and_defaults(self):
        reg = DeviceRegistry()
        reg.update_from_backend(TARGETS)
        assert [d.id for d in reg.candidates("LIGHT")] == ["l-ceiling", "l-desk", "l-bed"]  # backend order kept
        assert reg.get("ac-bed").type == "AC"
        assert reg.get("c-living").type == "CURTAIN"
        assert reg.get("sensor") is None
        assert reg.default_device("FAN").id == "fan-1"
        assert reg.scene_name("scene-1") == "Xem phim"

    def test_default_falls_back_to_first_device(self):
        reg = DeviceRegistry()
        reg.update_from_backend({"devices": [{"id": "f9", "name": "Quạt", "deviceType": "FAN"}]})
        assert reg.default_device("FAN").id == "f9"
        assert reg.default_device("AC") is None

    def test_static_fallback_from_settings(self, settings_with_store: Settings):
        reg = DeviceRegistry.from_settings(settings_with_store)
        assert reg.default_device("CURTAIN").id == "dev-curtain"

    def test_cache_survives_restart(self, tmp_path):
        DeviceRegistry(cache_path=tmp_path / "d.json").update_from_backend(TARGETS)
        again = DeviceRegistry(cache_path=tmp_path / "d.json")
        assert [d.id for d in again.candidates("LIGHT")] == ["l-ceiling", "l-desk", "l-bed"]
        assert again.default_device("FAN").id == "fan-1"


class TestDefaultControl:
    def test_finger_count_selects_default_device(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        expected = {1: "l-ceiling", 2: "ac-bed", 3: "fan-1", 4: "door", 5: "c-living"}
        for fingers, device_id in expected.items():
            mgr.process_frame(TwoHandFrame(left_hand_fingers=fingers))
            target = mgr.active_target()
            assert (target.id if target else None) == device_id, fingers

    def test_five_fingers_open_close_curtain(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        intent = mgr.process_frame(TwoHandFrame(left_hand_gesture="OPEN_PALM", right_hand_gesture="OPEN_PALM"))
        assert (intent.device_id, intent.action, intent.parameters) == ("c-living", "OPEN", {"nodeId": "n2"})
        intent = mgr.process_frame(TwoHandFrame(left_hand_gesture="OPEN_PALM", right_hand_gesture="FIST"))
        assert intent.action == "CLOSE"

    def test_finger_gun_switches_between_lights_and_is_remembered(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1))
        assert mgr.active_position() == (1, 3)
        mgr.handle_gesture("FINGER_GUN")
        mgr.handle_gesture("FINGER_GUN")
        assert mgr.active_target().id == "l-bed"
        assert mgr.active_position() == (3, 3)
        mgr.handle_gesture("FINGER_GUN")  # wraps around
        assert mgr.active_target().id == "l-ceiling"
        mgr.handle_gesture("FINGER_GUN")
        mgr.handle_gesture("FINGER_GUN")
        assert mgr.active_target().id == "l-bed"

        # Raising 1 finger again (every frame) keeps the chosen light
        mgr.process_frame(TwoHandFrame(left_hand_fingers=2))
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1))
        intent = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="FIST"))
        assert (intent.device_id, intent.action, intent.target_name) == ("l-bed", "POWER_OFF", "Đèn ngủ")

    def test_swipe_with_ac_still_changes_fan_speed(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        mgr.process_frame(TwoHandFrame(left_hand_fingers=2))
        intent = mgr.handle_gesture("SWIPE_RIGHT")
        assert (intent.device_id, intent.action) == ("ac-bed", "SET_FAN")

    def test_finger_gun_through_gesture_to_intent_moves_one_light(self, settings_with_store: Settings, monkeypatch):
        # The live loop goes through gesture_to_intent: DEVICE_NEXT sends no command, and the old code then
        # ran the gesture a second time (1/3 -> 3/3 instead of 2/3).
        import app.intent.gesture_intent as gi

        mgr = manager(settings_with_store)
        monkeypatch.setattr(gi, "_default_manager", mgr)
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1))
        assert mgr.active_position() == (1, 3)
        for expected in (2, 3, 1):
            res = GestureResult("FINGER_GUN", 0.9, hand="RIGHT", target_device_type="LIGHT")
            assert gi.gesture_to_intent(res, settings_with_store) is None
            assert mgr.active_position() == (expected, 3)

    def test_four_fingers_rolling_door(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        intent = mgr.process_frame(TwoHandFrame(left_hand_fingers=4, right_hand_gesture="OPEN_PALM"))
        assert (intent.device_id, intent.action, intent.parameters) == ("door", "OPEN", {"nodeId": "n5"})
        assert mgr.process_frame(TwoHandFrame(left_hand_fingers=4, right_hand_gesture="POINTING")).action == "STOP"

    def test_pump_only_through_a_shortcut(self, settings_with_store: Settings):
        mgr = manager(settings_with_store, {"LEFT:SHAKA": {"action": "SELECT_DEVICE", "target": "pump"}})
        assert all(b.target != "WATER_PUMP" for b in DEFAULT_BINDINGS["GLOBAL"].values())
        mgr.process_frame(TwoHandFrame(left_hand_gesture="SHAKA"))
        intent = mgr.process_frame(TwoHandFrame(right_hand_gesture="OPEN_PALM"))
        assert (intent.device_id, intent.action) == ("pump", "TURN_ON")
        assert intent.parameters == {"power": True, "target": "motor", "nodeId": "n6"}

    def test_no_device_of_type_returns_none(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        mgr.select_type("WATER_PUMP")
        mgr.devices.update_from_backend({"devices": []})
        assert mgr.process_frame(TwoHandFrame(right_hand_gesture="OPEN_PALM")) is None

    def test_brightness_mode_keeps_its_light(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1))
        mgr.handle_gesture("FINGER_GUN")  # l-desk
        mgr.handle_gesture("TWO_FINGERS")  # brightness mode
        mgr.handle_gesture("FINGER_GUN")  # l-bed selected, the mode keeps l-desk
        intent = mgr.process_frame(TwoHandFrame(left_hand_fingers=1, right_hand_gesture="MOVE_UP"))
        assert (intent.device_id, intent.action) == ("l-desk", "SET_BRIGHTNESS")


class TestShortcuts:
    def test_left_hand_shortcut_selects_non_default_device(self, settings_with_store: Settings):
        mgr = manager(settings_with_store, {"LEFT:ROCK": {"action": "SELECT_DEVICE", "target": "fan-2"}})
        mgr.process_frame(TwoHandFrame(left_hand_gesture="ROCK"))
        assert mgr.active_target().id == "fan-2"
        intent = mgr.process_frame(TwoHandFrame(right_hand_gesture="OPEN_PALM"))
        assert (intent.device_id, intent.action) == ("fan-2", "TURN_ON")
        assert intent.parameters == {"power": True, "target": "fan", "nodeId": "n4"}
        # 3 ngón goes back to the default fan
        mgr.process_frame(TwoHandFrame(left_hand_fingers=3))
        assert mgr.active_target().id == "fan-1"

    def test_right_hand_and_two_hand_shortcuts(self, settings_with_store: Settings):
        mgr = manager(settings_with_store, {
            "RIGHT:ROCK": {"action": "SELECT_DEVICE", "target": "fan-2"},
            "RIGHT:WAVE": {"action": "RUN_SCENE", "target": "scene-1"},
            "BOTH:HAND_HEART": {"action": "GROUP_ON", "target": "group-1"},
            "BOTH:HANDS_TOGETHER": {"action": "GROUP_OFF", "target": "group-1"},
        })
        assert mgr.handle_gesture("ROCK") is None
        assert mgr.active_target().id == "fan-2"
        scene = mgr.handle_gesture("WAVE")
        assert (scene.kind, scene.device_id, scene.target_name) == ("SCENE", "scene-1", "Xem phim")
        on = mgr.handle_gesture("HAND_HEART", "BOTH")
        assert (on.kind, on.device_id, on.action, on.target_name) == ("GROUP", "group-1", "TURN_ON", "Đèn tầng 1")
        assert mgr.handle_gesture("HANDS_TOGETHER", "BOTH").action == "TURN_OFF"
        # A two-hand gesture is not read as a right-hand gesture
        assert mgr.handle_gesture("HAND_HEART", "RIGHT") is None

    def test_combo_shortcut(self, settings_with_store: Settings):
        mgr = manager(settings_with_store, {"COMBO:FIST+ROCK": {"action": "RUN_SCENE", "target": "scene-1"}})
        assert mgr.bindings.combo_for("FIST", "ROCK") == "FIST+ROCK"
        assert mgr.bindings.combo_for("ROCK", "FIST") is None
        assert mgr.handle_gesture("FIST+ROCK", "COMBO").device_id == "scene-1"
        # The parts alone do nothing
        assert mgr.handle_gesture("ROCK") is None
        assert mgr.handle_gesture("FIST", "LEFT") is None

    def test_defaults_win_and_cannot_be_shadowed(self, settings_with_store: Settings):
        mgr = manager(settings_with_store)
        assert mgr.bindings.resolve("LIGHT", "FINGER_GUN") == Binding("DEVICE_NEXT")
        assert mgr.bindings.resolve("AC", "SWIPE_RIGHT") == Binding("FAN_SPEED_NEXT")
        assert mgr.bindings.resolve("FAN", "POINTING", "LEFT") == Binding("SELECT_TYPE", "LIGHT")

    def test_gesture_to_intent_routes_hands(self, settings_with_store: Settings, monkeypatch):
        import app.intent.gesture_intent as gi

        mgr = manager(settings_with_store, {
            "LEFT:FIST": {"action": "RUN_SCENE", "target": "scene-1"},
            "COMBO:THUMB_LEFT+ROCK": {"action": "GROUP_OFF", "target": "group-1"},
            "BOTH:HAND_HEART": {"action": "GROUP_ON", "target": "group-1"},
        })
        monkeypatch.setattr(gi, "_default_manager", mgr)
        left = gi.gesture_to_intent(GestureResult("FIST", 0.9, hand="LEFT", target_device_type="LIGHT"), settings_with_store)
        assert left.kind == "SCENE"
        combo = gi.gesture_to_intent(GestureResult("THUMB_LEFT+ROCK", 1.0, hand="COMBO"), settings_with_store)
        assert (combo.kind, combo.action) == ("GROUP", "TURN_OFF")
        both = gi.gesture_to_intent(GestureResult("HAND_HEART", 0.9, hand="BOTH"), settings_with_store)
        assert both.action == "TURN_ON"


class TestShortcutPersistence:
    def test_shortcuts_persist_and_hot_reload(self, settings_with_store: Settings):
        mgr = manager(settings_with_store, {"RIGHT:ROCK": {"action": "RUN_SCENE", "target": "scene-1"}})
        other = BindingStore(settings_with_store.bindings_path, reload_interval=0)
        assert other.shortcuts() == {"RIGHT:ROCK": Binding("RUN_SCENE", "scene-1")}

        mgr.bindings.set_shortcuts({"LEFT:FIST": {"action": "SELECT_DEVICE", "target": "fan-2"}})
        assert other.shortcuts() == {"LEFT:FIST": Binding("SELECT_DEVICE", "fan-2")}
        mgr.bindings.reset()
        assert other.shortcuts() == {}

    def test_invalid_file_keeps_previous(self, settings_with_store: Settings):
        store = BindingStore(settings_with_store.bindings_path, reload_interval=0)
        store.set_shortcuts({"RIGHT:ROCK": {"action": "RUN_SCENE", "target": "s"}})
        settings_with_store.bindings_path.write_text("shortcuts:\n  RIGHT:FIST: {action: RUN_SCENE, target: s}\n",
                                                     encoding="utf-8")
        import os
        os.utime(settings_with_store.bindings_path, (1, 1))
        assert store.shortcuts() == {"RIGHT:ROCK": Binding("RUN_SCENE", "s")}

    def test_replace_skips_invalid_entries(self, tmp_path):
        store = BindingStore(tmp_path / "b.yaml")
        changed = store.replace_shortcuts({
            "RIGHT:ROCK": {"action": "RUN_SCENE", "target": "s"},
            "RIGHT:FIST": {"action": "RUN_SCENE", "target": "s"},  # default gesture
        })
        assert changed is True
        assert store.shortcuts() == {"RIGHT:ROCK": Binding("RUN_SCENE", "s")}
        assert store.replace_shortcuts({"RIGHT:ROCK": {"action": "RUN_SCENE", "target": "s"}}) is False


class TestHud:
    def test_left_rows_and_light_line(self, settings_with_store: Settings):
        from app.perception.gesture.recognizer import _device_line, _left_hand_shortcuts

        mgr = manager(settings_with_store, {"LEFT:ROCK": {"action": "SELECT_DEVICE", "target": "fan-2"}})
        mgr.process_frame(TwoHandFrame(left_hand_fingers=1))
        mgr.handle_gesture("FINGER_GUN")
        rows = _left_hand_shortcuts(mgr)
        assert rows[0] == ("1 ngon: Đèn (3)", True)
        assert ("4 ngon: Cửa cuốn", False) in rows
        assert ("5 ngon: Rèm", False) in rows
        assert ("ROCK: Quạt phòng ngủ", False) in rows
        line = _device_line(mgr)
        assert line.startswith("Den 2/3: Đèn trần phòng khách | [Đèn bàn] | Đèn ngủ")

        mgr.process_frame(TwoHandFrame(left_hand_gesture="ROCK"))
        assert _device_line(mgr) == "Dang dieu khien: Quạt phòng ngủ (2/2)"


class TestShortcutApi:
    def test_catalog_and_shortcut_roundtrip(self, settings_with_store: Settings, monkeypatch):
        import app.api as api

        api._store.cache_clear()
        monkeypatch.setattr(api, "load_settings", lambda: settings_with_store)
        client = TestClient(api.app)

        cat = client.get("/gestures/catalog").json()
        assert {"ROCK", "HAND_HEART", "HANDS_APART"} <= {g["id"] for g in cat["gestures"]}
        assert "LEFT:OPEN_PALM" in cat["defaultGestureKeys"]
        assert cat["defaults"]["GLOBAL"]["LEFT:OPEN_PALM"] == {"action": "SELECT_TYPE", "target": "CURTAIN"}
        assert [a["id"] for a in cat["shortcutActions"]] == ["SELECT_DEVICE", "RUN_SCENE", "GROUP_ON", "GROUP_OFF"]

        assert client.get("/gestures/shortcuts").json() == {"shortcuts": {}}
        r = client.put("/gestures/shortcuts", json={
            "ROCK": {"action": "SELECT_DEVICE", "target": "dev-x"},
            "COMBO:FIST+PINKY_UP": {"action": "RUN_SCENE", "target": "scene-1"},
        })
        assert r.status_code == 200
        assert r.json()["shortcuts"] == {
            "RIGHT:ROCK": {"action": "SELECT_DEVICE", "target": "dev-x"},
            "COMBO:FIST+PINKY_UP": {"action": "RUN_SCENE", "target": "scene-1"},
        }

        bad = client.put("/gestures/shortcuts", json={"LEFT:POINTING": {"action": "RUN_SCENE", "target": "s"}})
        assert bad.status_code == 422

        assert client.delete("/gestures/shortcuts").json() == {"shortcuts": {}}
        api._store.cache_clear()


def test_hud_light_line_shows_neighbours_when_too_long(settings_with_store: Settings):
    from app.perception.gesture.recognizer import _device_line

    registry = DeviceRegistry()
    registry.update_from_backend({"devices": [
        {"id": f"l{i}", "name": f"Đèn phòng số {i} rất dài", "deviceType": "LIGHT", "defaultDevice": True}
        for i in range(1, 7)
    ]})
    mgr = GestureStateManager(settings_with_store, devices=registry)
    mgr.process_frame(TwoHandFrame(left_hand_fingers=1))
    for _ in range(5):
        mgr.handle_gesture("FINGER_GUN")  # 1 -> 6: the last light
    assert _device_line(mgr) == "Den 6/6: Đèn phòng số 5 rất dài < [Đèn phòng số 6 rất dài] > Đèn phòng số 1 rất dài"
