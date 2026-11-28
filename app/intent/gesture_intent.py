"""Gesture AI Intent Resolution & Two-Hand Multimodal State Manager.

Default gestures (fixed, catalog.DEFAULT_BINDINGS):
- Left hand selects the device: POINTING (1 ngón) Đèn, TWO_FINGERS Điều hòa, THREE_FINGERS Quạt,
  FOUR_FINGERS Cửa cuốn, OPEN_PALM (5 ngón) Rèm. For every type except lights this is the
  type's default device; for lights it is the last light chosen. The water pump has no finger
  (user shortcut only).
- Right hand controls the selected device (OPEN_PALM bật, FIST tắt, ...). With the lights selected,
  FINGER_GUN switches to the next light (wraps around).

User shortcuts (BindingStore, edited in the SYNA app) add gestures - one hand, two hands or a
left+right combo - that select a specific device, run a scene or switch a device group on/off.

Continuous modes (brightness, RGB, timer) and the reserved gesture OK_SIGN (confirm / exit a mode) keep
their fixed meaning; a mode keeps controlling the device it was entered on.
"""

from __future__ import annotations

import colorsys
import logging
import time
from typing import Any

from ..config import Settings, normalize_gesture_name
from .bindings import BindingStore
from .catalog import DEVICE_TYPES, HAND_COMBO, HAND_LEFT, HAND_RIGHT, Binding
from .devices import DeviceRegistry, GestureDevice
from .models import DeviceType, GestureResult, Intent, TwoHandFrame

log = logging.getLogger("perception.intent")

AC_FAN_MODES = ["AUTO", "LOW", "MID", "HIGH"]
AC_MODES = ["AUTO", "COOL", "DRY", "HEAT"]

# Left-hand actions applied immediately every frame (idempotent), without debounce/cooldown.
IMMEDIATE_LEFT_ACTIONS = {"SELECT_TYPE", "SELECT_DEVICE"}

# Finger count -> gesture, used when only the finger count of the left hand is known.
FINGER_COUNT_GESTURES = {1: "POINTING", 2: "TWO_FINGERS", 3: "THREE_FINGERS", 4: "FOUR_FINGERS", 5: "OPEN_PALM"}


class GestureStateManager:
    """Stateful multimodal manager coordinating two hands, sequences, and device actions."""

    def __init__(
        self,
        settings: Settings,
        devices: DeviceRegistry | None = None,
        bindings: BindingStore | None = None,
    ):
        self.settings = settings
        self.devices = devices or DeviceRegistry.from_settings(settings)
        # User-customizable gesture -> action bindings (hot-reloaded from disk)
        self.bindings = bindings or BindingStore(getattr(settings, "bindings_path", None))

        self._active_type: DeviceType = DeviceType.LIGHT
        self._selected: dict[str, str] = {}  # device type -> selected device id
        self._mode_device: GestureDevice | None = None  # device controlled by the current continuous mode

        # Light states
        self.light_brightness: int = 50
        self.last_drawn_rgb: tuple[int, int, int] = (255, 255, 255)
        self.drawing_rgb_mode: bool = False
        self.adjusting_brightness_mode: bool = False
        self._last_realtime_dispatch: float = 0.0

        # AC states
        self.ac_temp: int = 26
        self.ac_fan_index: int = 0
        self.ac_mode_index: int = 1  # COOL
        self.ac_swing: bool = False

        # Timer setup mode
        self.timer_mode: bool = False
        self.timer_hours: int = 1

    # ------------------------------------------------------------------ selection
    @property
    def active_device(self) -> DeviceType:
        """Selected device TYPE (kept for compatibility); see active_target() for the device."""
        return self._active_type

    @active_device.setter
    def active_device(self, value: DeviceType | str) -> None:
        self._active_type = DeviceType(value)

    def active_target(self) -> GestureDevice | None:
        """The concrete device currently controlled by the right hand.

        A device chosen by a shortcut (or by swiping between lights) wins; otherwise the type's
        default device.
        """
        selected = self.devices.get(self._selected.get(self._active_type.value))
        if selected and selected.type == self._active_type.value:
            return selected
        return self.devices.default_device(self._active_type.value)

    def active_position(self) -> tuple[int, int]:
        """(1-based index, total) of the active device among the devices of its type."""
        candidates = self.devices.candidates(self._active_type.value)
        target = self.active_target()
        if not target or target not in candidates:
            return 0, len(candidates)
        return candidates.index(target) + 1, len(candidates)

    def select_type(self, dtype: str) -> None:
        """Default left-hand selection: lights keep the last light chosen, other types their default device."""
        if dtype not in DEVICE_TYPES:
            return
        if dtype != self._active_type.value:
            log.info("Selected device type %s", dtype)
        self._active_type = DeviceType(dtype)
        if dtype != DeviceType.LIGHT.value:
            self._selected.pop(dtype, None)

    def select_device(self, device_id: str) -> bool:
        device = self.devices.get(device_id)
        if device is None:
            log.warning("SELECT_DEVICE: unknown device %s (not synced from backend yet?)", device_id)
            return False
        if self._selected.get(device.type) != device.id or self._active_type.value != device.type:
            log.info("Selected device %s (%s)", device.name, device.type)
        self._active_type = DeviceType(device.type)
        self._selected[device.type] = device.id
        return True

    def cycle_device(self, step: int) -> None:
        candidates = self.devices.candidates(self._active_type.value)
        if not candidates:
            return
        current = self.active_target()
        idx = candidates.index(current) if current in candidates else 0
        nxt = candidates[(idx + step) % len(candidates)]
        self._selected[nxt.type] = nxt.id
        log.info("Device %s -> %s (%d/%d)", "NEXT" if step > 0 else "PREV", nxt.name,
                 candidates.index(nxt) + 1, len(candidates))

    def handle_left_hand(self, gesture: str | None) -> None:
        """Apply the left hand's SELECTION gestures immediately (called every frame).

        Other left-hand shortcuts (scenes, groups) are not idempotent, so the gesture loop sends them
        through a debouncer and then to handle_gesture(..., hand=LEFT).
        """
        if not gesture:
            return
        binding = self.bindings.resolve(self._active_type.value, normalize_gesture_name(gesture), HAND_LEFT)
        if binding and binding.action in IMMEDIATE_LEFT_ACTIONS:
            self._execute(binding, gesture)

    def set_left_hand_device(self, finger_count: int) -> DeviceType:
        """Compatibility helper: treat a left-hand finger count as the matching gesture."""
        self.handle_left_hand(FINGER_COUNT_GESTURES.get(finger_count))
        return self._active_type

    # ------------------------------------------------------------------ modes
    def is_in_continuous_mode(self) -> bool:
        """Check if currently in a continuous or stateful modal interaction."""
        return self.adjusting_brightness_mode or self.drawing_rgb_mode or self.timer_mode

    def process_continuous_frame(
        self,
        frame: TwoHandFrame,
        realtime_color_callback: Any | None = None,
        realtime_brightness_callback: Any | None = None,
    ) -> Intent | None:
        """Process realtime/continuous adjustments (RGB drawing, Brightness adjustment, Timer fingers)."""
        if not self.is_in_continuous_mode():
            return None
        return self.process_frame(
            frame,
            realtime_color_callback=realtime_color_callback,
            realtime_brightness_callback=realtime_brightness_callback,
            continuous_only=True,
        )

    def _mode_target(self, dtype: str) -> GestureDevice | None:
        if self._mode_device and self._mode_device.type == dtype:
            return self._mode_device
        target = self.active_target()
        return target if target and target.type == dtype else None

    # ------------------------------------------------------------------ frame processing
    def process_frame(
        self,
        frame: TwoHandFrame,
        realtime_color_callback: Any | None = None,
        realtime_brightness_callback: Any | None = None,
        continuous_only: bool = False,
    ) -> Intent | None:
        """Process one time-step of two-hand perception data and emit actionable Intent."""
        now = time.monotonic()

        # 1. Left hand selection (skipped while both hands perform a two-hand gesture)
        if not frame.two_hand_gesture:
            self.handle_left_hand(frame.left_hand_gesture or FINGER_COUNT_GESTURES.get(frame.left_hand_fingers))

        # 2. Handle Timer Setup Mode (AC)
        if self.timer_mode:
            ac = self._mode_target(DeviceType.AC.value)
            if frame.right_hand_gesture:
                norm_r = normalize_gesture_name(frame.right_hand_gesture)
                if norm_r == "THUMBS_DOWN":
                    self.timer_mode = False
                    log.info("THUMBS_DOWN: Cancelled timer setup mode")
                    return self._device_intent(ac, "CANCEL_TIMER", {}, frame.right_hand_gesture) if ac else None

            if frame.right_hand_fingers > 0:
                total_fingers = frame.right_hand_fingers
                if frame.right_hand_fingers == 5 and frame.left_hand_fingers > 0:
                    total_fingers = 5 + frame.left_hand_fingers
                self.timer_hours = max(1, min(10, total_fingers))

            # OK_SIGN confirms timer
            if frame.right_hand_gesture == "OK_SIGN":
                hours = self.timer_hours
                self.timer_mode = False
                log.info("OK_SIGN: Set AC timer to %d hour(s)", hours)
                if ac:
                    return self._device_intent(ac, "SET_TIMER", {"hour": hours, "halfHour": False}, "OK_SIGN")
            return None

        # 4. Handle Realtime Brightness Adjustment (LIGHT)
        if self.adjusting_brightness_mode:
            light = self._mode_target(DeviceType.LIGHT.value)
            if frame.right_hand_gesture == "OK_SIGN":
                self.adjusting_brightness_mode = False
                log.info("OK_SIGN: Exited brightness adjustment mode at %d%%", self.light_brightness)
                return None

            # Discrete step adjustment: MOVE_UP / DRAW_LINE_UP_DOWN increases, MOVE_DOWN decreases
            if frame.right_hand_gesture and light:
                norm_r = normalize_gesture_name(frame.right_hand_gesture)
                if norm_r in ("MOVE_UP", "DRAW_LINE_UP_DOWN", "MOVE_DOWN"):
                    step = -10 if norm_r == "MOVE_DOWN" else 10
                    self.light_brightness = max(0, min(100, self.light_brightness + step))
                    if realtime_brightness_callback:
                        realtime_brightness_callback(self.light_brightness)
                    return self._device_intent(
                        light, "SET_BRIGHTNESS", {"brightness": self.light_brightness}, "DRAW_LINE_UP_DOWN"
                    )

            # Track index finger y coordinate in realtime
            if frame.right_index_y is not None:
                # y in [0.15 (top / 100%) .. 0.85 (bottom / 0%)]
                y_clamped = max(0.15, min(0.85, frame.right_index_y))
                brightness = int(round((0.85 - y_clamped) / 0.70 * 100))
                brightness = max(0, min(100, brightness))
                self.light_brightness = brightness
                if realtime_brightness_callback:
                    realtime_brightness_callback(brightness)

                # Send realtime SET_BRIGHTNESS (throttled every 80ms)
                if light and now - self._last_realtime_dispatch >= 0.08:
                    self._last_realtime_dispatch = now
                    params = {"brightness": brightness, "realtime": True, "waitForAck": False}
                    if light.node_id:
                        params["nodeId"] = light.node_id
                    return self._device_intent(light, "SET_BRIGHTNESS", params, "DRAW_LINE_UP_DOWN")

        # 5. Handle Realtime RGB Color Drawing (LIGHT)
        if self.drawing_rgb_mode:
            light = self._mode_target(DeviceType.LIGHT.value)
            if frame.right_hand_gesture == "OK_SIGN":
                self.drawing_rgb_mode = False
                log.info("OK_SIGN: Exited RGB color selection mode with color %s", self.last_drawn_rgb)
                return None

            # Track index finger x coordinate in realtime
            if frame.right_index_x is not None:
                x_clamped = max(0.15, min(0.85, frame.right_index_x))
                hue = (x_clamped - 0.15) / 0.70
                r, g, b = [int(c * 255) for c in colorsys.hsv_to_rgb(hue, 1.0, 1.0)]
                self.last_drawn_rgb = (r, g, b)
                if realtime_color_callback:
                    realtime_color_callback(r, g, b)

                # Send realtime SET_RGB (throttled every 80ms so physical light reflects color immediately!)
                if light and now - self._last_realtime_dispatch >= 0.08:
                    self._last_realtime_dispatch = now
                    params = {"r": r, "g": g, "b": b, "realtime": True, "waitForAck": False}
                    if light.node_id:
                        params["nodeId"] = light.node_id
                    return self._device_intent(light, "SET_RGB", params, "DRAW_LINE_LEFT_RIGHT")

        # If continuous_only is requested, skip discrete gesture dispatch (Section 6)
        if continuous_only:
            return None

        # 6. Dispatch right hand gesture via user-customizable bindings
        if not frame.right_hand_gesture:
            return None
        return self.handle_gesture(frame.right_hand_gesture, HAND_RIGHT)

    def handle_gesture(self, gesture: str, hand: str = HAND_RIGHT) -> Intent | None:
        """Resolve a (debounced) gesture of one hand and execute its bound action."""
        name = gesture if hand == HAND_COMBO else normalize_gesture_name(gesture)
        binding = self.bindings.resolve(self._active_type.value, name, hand)
        if binding is None:
            return None
        return self._execute(binding, gesture)

    # ------------------------------------------------------------------ actions
    def _execute(self, binding: Binding, raw: str) -> Intent | None:
        """Translate a binding into a backend Intent (or a local state change)."""
        action, target_ref = binding.action, binding.target

        # --- Selection / navigation (no backend command) ---
        if action == "SELECT_TYPE":
            self.select_type(target_ref or "")
            return None
        if action == "SELECT_DEVICE":
            self.select_device(target_ref or "")
            return None
        if action in ("DEVICE_NEXT", "DEVICE_PREV"):
            self.cycle_device(1 if action == "DEVICE_NEXT" else -1)
            return None

        # --- Scenes / groups ---
        if action == "RUN_SCENE":
            return Intent(device_id=target_ref or "", action="RUN_SCENE", raw=raw, kind="SCENE",
                          target_name=self.devices.scene_name(target_ref or ""))
        if action in ("GROUP_ON", "GROUP_OFF"):
            return Intent(device_id=target_ref or "", action="TURN_ON" if action == "GROUP_ON" else "TURN_OFF",
                          raw=raw, kind="GROUP", target_name=self.devices.group_name(target_ref or ""))

        # --- The selected device ---
        device = self.active_target()
        if device is None:
            log.warning("%s: no %s device available", action, self._active_type.value)
            return None

        if action in ("POWER_ON", "POWER_OFF"):
            return self._power_intent(device, action == "POWER_ON", raw)

        # LIGHT modes
        if action == "BRIGHTNESS_MODE":
            self.adjusting_brightness_mode, self.drawing_rgb_mode = True, False
            self._mode_device = device
            log.info("%s: Entered realtime BRIGHTNESS adjustment mode on %s", raw, device.name)
            return None
        if action == "COLOR_MODE":
            self.drawing_rgb_mode, self.adjusting_brightness_mode = True, False
            self._mode_device = device
            log.info("%s: Entered realtime RGB color selection mode on %s", raw, device.name)
            return None

        # AC
        if action == "TEMP_UP":
            self.ac_temp = min(30, self.ac_temp + 1)
            return self._device_intent(device, "TEMPERATURE_PLUS", {"temperature": self.ac_temp, "step": 1}, raw)
        if action == "TEMP_DOWN":
            self.ac_temp = max(16, self.ac_temp - 1)
            return self._device_intent(device, "TEMPERATURE_MINUS", {"temperature": self.ac_temp, "step": 1}, raw)
        if action in ("MODE_NEXT", "MODE_PREV"):
            self.ac_mode_index = (self.ac_mode_index + (1 if action == "MODE_NEXT" else -1)) % len(AC_MODES)
            return self._device_intent(device, "SET_MODE", {"mode": AC_MODES[self.ac_mode_index]}, raw)
        if action == "SWING_TOGGLE":
            self.ac_swing = not self.ac_swing
            return self._device_intent(device, "SET_SWING", {"swing": self.ac_swing}, raw)
        if action in ("FAN_SPEED_NEXT", "FAN_SPEED_PREV"):
            step = 1 if action == "FAN_SPEED_NEXT" else -1
            self.ac_fan_index = (self.ac_fan_index + step) % len(AC_FAN_MODES)
            return self._device_intent(device, "SET_FAN", {"fan": AC_FAN_MODES[self.ac_fan_index]}, raw)
        if action == "TIMER_SETUP":
            self.timer_mode, self.timer_hours = True, 1
            self._mode_device = device
            log.info("%s: AC entered TIMER_SETUP mode on %s", raw, device.name)
            return None
        if action == "CANCEL_TIMER":
            self.timer_mode = False
            return self._device_intent(device, "CANCEL_TIMER", {}, raw)

        # CURTAIN / ROLLING_DOOR
        if action in ("OPEN", "CLOSE", "STOP"):
            return self._device_intent(device, action, {"nodeId": device.node_id} if device.node_id else {}, raw)

        log.warning("Action %s has no handler for device %s", action, device.type)
        return None

    def _power_intent(self, device: GestureDevice, on: bool, raw: str) -> Intent:
        """On/off command in the format each device type expects."""
        if device.type == DeviceType.LIGHT.value:
            return self._device_intent(device, "POWER_ON" if on else "POWER_OFF", {}, raw)
        if device.type == DeviceType.AC.value:
            return self._device_intent(device, "POWER_ON" if on else "POWER_OFF", {"power": on}, raw)
        if device.type in (DeviceType.CURTAIN.value, DeviceType.ROLLING_DOOR.value):
            params = {"nodeId": device.node_id} if device.node_id else {}
            return self._device_intent(device, "OPEN" if on else "CLOSE", params, raw)
        # FAN / WATER_PUMP share a node; "target" tells the firmware which output to switch
        params: dict[str, Any] = {"power": on, "target": "fan" if device.type == DeviceType.FAN.value else "motor"}
        if device.node_id:
            params["nodeId"] = device.node_id
        return self._device_intent(device, "TURN_ON" if on else "TURN_OFF", params, raw)

    @staticmethod
    def _device_intent(device: GestureDevice, action: str, params: dict[str, Any], raw: str) -> Intent:
        log.info("%s -> %s (%s)", device.name, action, device.type)
        return Intent(
            device_id=device.id,
            action=action,
            parameters=params,
            raw=raw,
            target_device_type=device.type,
            target_name=device.name,
        )


# Module-level default state manager instance
_default_manager: GestureStateManager | None = None


def get_default_state_manager(settings: Settings) -> GestureStateManager:
    global _default_manager
    if _default_manager is None or _default_manager.settings != settings:
        _default_manager = GestureStateManager(settings)
    return _default_manager


def gesture_to_intent(gesture_input: str | GestureResult, settings: Settings) -> Intent | None:
    """Convert a recognized gesture into an actionable Intent."""
    hand = HAND_RIGHT
    if isinstance(gesture_input, GestureResult):
        gesture_name = gesture_input.gesture
        confidence = gesture_input.confidence
        target_device_type = gesture_input.target_device_type
        hand = gesture_input.hand or HAND_RIGHT
    else:
        gesture_name = gesture_input
        confidence = 1.0
        target_device_type = None

    if confidence < settings.min_confidence:
        return None

    normalized_name = normalize_gesture_name(gesture_name)
    mgr = get_default_state_manager(settings)

    # 1. Live loop: the gesture belongs to the currently selected device type.
    #    Left-hand, two-hand and combo gestures only go through the default gestures / shortcuts.
    if target_device_type or hand != HAND_RIGHT:
        if target_device_type in DeviceType._value2member_map_:
            mgr.active_device = DeviceType(target_device_type)
        name = gesture_name if hand == HAND_COMBO else normalized_name
        # A bound gesture is handled here and only here, even when it sends no command (DEVICE_NEXT,
        # entering a mode): falling through ran it a second time below, so FINGER_GUN skipped a light.
        if hand != HAND_RIGHT or mgr.bindings.resolve(mgr.active_device.value, name, hand) is not None:
            return mgr.handle_gesture(name, hand)

    # 2. Check settings.gesture_map (legacy static config)
    mapping = settings.gesture_map.get(normalized_name) or settings.gesture_map.get(gesture_name)
    if mapping:
        device_id = mapping.device_id or settings.default_device_id
        if not device_id or not device_id.strip():
            return None
        return Intent(
            device_id=device_id.strip(),
            action=mapping.action,
            parameters=dict(mapping.parameters),
            source="GESTURE_AI",
            raw=gesture_name,
            confidence=confidence,
            target_device_type=target_device_type,
        )

    # 3. Fallback to state manager with active device
    return mgr.handle_gesture(normalized_name, HAND_RIGHT)
