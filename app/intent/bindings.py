"""Gesture resolution: fixed default gestures + user shortcuts.

Default gestures (catalog.DEFAULT_BINDINGS) are fixed: left hand 1-5 fingers selects the device,
the right hand controls it. Users can add *shortcuts* in the SYNA app: their own gestures that
select a specific device, run a scene or switch a device group on/off.

A shortcut is keyed "<HAND>:<GESTURE>":
  RIGHT:ROCK              one hand, static or dynamic (dynamic = right hand only)
  LEFT:FIST               left hand, static
  BOTH:HAND_HEART         two-hand gesture (static or dynamic)
  COMBO:FIST+PINKY_UP     left-hand gesture + right-hand gesture held together

Rules (mirrored by backend_hesta GestureShortcutServiceImpl):
- gestures used by the defaults (DEFAULT_GESTURE_KEYS) and reserved gestures cannot be used,
  neither alone nor as part of a combo;
- one gesture -> one shortcut; a hand gesture used in a combo cannot also be a shortcut on its own.

Shortcuts are stored in a YAML file (shared by the API process, the backend sync and the gesture loop)
and hot-reloaded when the file changes.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from .catalog import (
    ACTION_BY_ID,
    DEFAULT_BINDINGS,
    DEFAULT_GESTURE_KEYS,
    GESTURE_BY_ID,
    GLOBAL_CONTEXT,
    HAND_COMBO,
    HAND_LEFT,
    HAND_RIGHT,
    HANDS,
    SHORTCUT_ACTIONS,
    Binding,
    binding_key,
    canonical_gesture,
    combo_gesture,
    split_binding_key,
    split_combo,
)

log = logging.getLogger("perception.bindings")

Table = dict[str, Binding]


class BindingValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _parse_value(value: Any) -> Binding | None:
    if value is None:
        return None
    if isinstance(value, Binding):
        return value
    if isinstance(value, str):
        action, target = value, None
    elif isinstance(value, dict):
        action, target = value.get("action"), value.get("target")
    else:
        raise BindingValidationError([f"Giá trị phím tắt không hợp lệ: {value!r}"])
    action = str(action or "").upper().strip()
    if action in ("", "NONE"):
        return None
    target = str(target).strip() if target not in (None, "") else None
    return Binding(action, target)


def _check_gesture(gesture: str, hand: str, errors: list[str]) -> bool:
    spec = GESTURE_BY_ID.get(gesture)
    if spec is None:
        errors.append(f"Cử chỉ không tồn tại trong danh mục: {gesture}")
        return False
    if spec.reserved:
        errors.append(f"Cử chỉ {gesture} là cử chỉ hệ thống, không thể gán ({spec.reserved_reason})")
        return False
    if hand not in spec.hands:
        errors.append(f"Cử chỉ {gesture} không thực hiện được bằng {hand}")
        return False
    key = binding_key(hand, gesture)
    if key in DEFAULT_GESTURE_KEYS:
        errors.append(f"Cử chỉ {key} đang dùng cho điều khiển mặc định, không thể gán")
        return False
    return True


def normalize_key(raw_key: str, errors: list[str]) -> str | None:
    """Canonical shortcut key, or None (with an error) if the gesture cannot be used."""
    hand, raw_gesture = split_binding_key(str(raw_key).upper().strip())
    if hand not in HANDS:
        errors.append(f"Tay không hợp lệ: {hand}")
        return None
    if hand == HAND_COMBO:
        parts = split_combo(raw_gesture)
        if parts is None:
            errors.append(f"Cử chỉ kết hợp phải có dạng TRÁI+PHẢI: {raw_gesture}")
            return None
        left, right = canonical_gesture(parts[0]), canonical_gesture(parts[1])
        ok_left = _check_gesture(left, HAND_LEFT, errors)
        ok_right = _check_gesture(right, HAND_RIGHT, errors)
        if not (ok_left and ok_right):
            return None
        if GESTURE_BY_ID[left].category != "STATIC_ONE_HAND" or GESTURE_BY_ID[right].category != "STATIC_ONE_HAND":
            errors.append("Cử chỉ kết hợp chỉ dùng cử chỉ tĩnh một tay")
            return None
        return binding_key(HAND_COMBO, combo_gesture(left, right))
    gesture = canonical_gesture(raw_gesture)
    return binding_key(hand, gesture) if _check_gesture(gesture, hand, errors) else None


def validate_shortcuts(shortcuts: dict[str, Any]) -> Table:
    """Validate a full shortcut table and return it normalized. Raises on any error."""
    errors: list[str] = []
    result: Table = {}
    for raw_key, raw_value in shortcuts.items():
        try:
            binding = _parse_value(raw_value)
        except BindingValidationError as exc:
            errors.extend(exc.errors)
            continue
        if binding is None:
            continue
        key = normalize_key(raw_key, errors)
        if key is None:
            continue
        spec = ACTION_BY_ID.get(binding.action)
        if spec is None or binding.action not in SHORTCUT_ACTIONS:
            errors.append(f"Hành động không dùng được cho phím tắt: {binding.action}")
            continue
        if not binding.target:
            errors.append(f"Hành động {binding.action} cần chọn đối tượng ({spec.target_kind})")
            continue
        if key in result and result[key] != binding:
            errors.append(f"Xung đột: {key} được gán cho nhiều phím tắt")
            continue
        result[key] = binding

    # A hand gesture that is part of a combo cannot also be a shortcut on its own.
    for key in result:
        hand, gesture = split_binding_key(key)
        if hand != HAND_COMBO:
            continue
        left, right = split_combo(gesture)  # type: ignore[misc]
        for single in (binding_key(HAND_LEFT, left), binding_key(HAND_RIGHT, right)):
            if single in result:
                errors.append(f"{single} đã là một phím tắt riêng, không dùng trong cử chỉ kết hợp {gesture}")

    if errors:
        raise BindingValidationError(errors)
    return result


def table_to_plain(table: Table) -> dict[str, dict]:
    return {k: v.to_dict() for k, v in table.items()}


class BindingStore:
    """Default gestures + the home's shortcuts (hot-reloaded from the YAML file)."""

    def __init__(self, override_path: Path | None = None, reload_interval: float = 1.0):
        self._path = override_path
        self._reload_interval = reload_interval
        self._lock = threading.RLock()
        self._shortcuts: Table = {}
        self._mtime: float | None = None
        self._last_check = 0.0
        self._load(force=True)

    # ---------- persistence ----------
    def _load(self, force: bool = False) -> None:
        if self._path is None:
            return
        now = time.monotonic()
        if not force and now - self._last_check < self._reload_interval:
            return
        self._last_check = now
        try:
            mtime = self._path.stat().st_mtime
        except FileNotFoundError:
            self._shortcuts, self._mtime = {}, None
            return
        if not force and mtime == self._mtime:
            return

        try:
            with open(self._path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            self._shortcuts = validate_shortcuts(data.get("shortcuts") or {})
            self._mtime = mtime
            log.info("Loaded %d gesture shortcut(s) from %s", len(self._shortcuts), self._path)
        except (OSError, yaml.YAMLError, BindingValidationError, AttributeError) as exc:
            # Keep the last good shortcuts; a broken file must never break the gesture loop.
            self._mtime = mtime
            log.error("Invalid gesture shortcut file %s, keeping previous shortcuts: %s", self._path, exc)

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.safe_dump({"shortcuts": table_to_plain(self._shortcuts)}, f, allow_unicode=True, sort_keys=True)
        tmp.replace(self._path)
        self._mtime = self._path.stat().st_mtime

    # ---------- queries ----------
    @staticmethod
    def default_table(context: str) -> Table:
        return dict(DEFAULT_BINDINGS.get(context, {}))

    def shortcuts(self) -> Table:
        with self._lock:
            self._load()
            return dict(self._shortcuts)

    def resolve(self, device_context: str | None, gesture: str, hand: str = HAND_RIGHT) -> Binding | None:
        """Default gesture of the selected device type, then default GLOBAL, then a shortcut."""
        if hand == HAND_COMBO:
            parts = split_combo(gesture)
            if parts is None:
                return None
            key = binding_key(hand, combo_gesture(canonical_gesture(parts[0]), canonical_gesture(parts[1])))
        else:
            key = binding_key(hand, canonical_gesture(gesture))
        if device_context and key in DEFAULT_BINDINGS.get(device_context, {}):
            return DEFAULT_BINDINGS[device_context][key]
        if key in DEFAULT_BINDINGS[GLOBAL_CONTEXT]:
            return DEFAULT_BINDINGS[GLOBAL_CONTEXT][key]
        return self.shortcuts().get(key)

    def combo_for(self, left: str | None, right: str | None) -> str | None:
        """Combo gesture name ("LEFT+RIGHT") if the two hand gestures form a bound combo."""
        if not left or not right:
            return None
        gesture = combo_gesture(canonical_gesture(left), canonical_gesture(right))
        return gesture if binding_key(HAND_COMBO, gesture) in self.shortcuts() else None

    # ---------- mutations ----------
    def set_shortcuts(self, shortcuts: dict[str, Any]) -> Table:
        validated = validate_shortcuts(shortcuts)
        with self._lock:
            self._shortcuts = validated
            self._save()
        return validated

    def replace_shortcuts(self, shortcuts: dict[str, Any]) -> bool:
        """Replace all shortcuts (backend sync). Invalid entries are skipped. Returns True if changed."""
        valid: dict[str, Any] = {}
        for key, value in shortcuts.items():
            try:
                valid.update(validate_shortcuts({**valid, key: value}))
            except BindingValidationError as exc:
                log.error("Backend shortcut %s rejected locally: %s", key, exc)
        with self._lock:
            new = validate_shortcuts(valid)
            if new == self._shortcuts:
                return False
            self._shortcuts = new
            self._save()
            return True

    def reset(self) -> None:
        with self._lock:
            self._shortcuts = {}
            self._save()
