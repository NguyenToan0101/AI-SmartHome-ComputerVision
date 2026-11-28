"""Gesture & Action Catalog — single source of truth for what can be recognized and what can be bound.

Gesture vocabulary is drawn from:
- MEDIAPIPE: MediaPipe Gesture Recognizer canned classes
  (Closed_Fist, Open_Palm, Pointing_Up, Thumb_Up, Thumb_Down, Victory, ILoveYou).
- HAGRID: HaGRID v2 static hand-gesture classes that can be derived reliably from the
  21 MediaPipe hand landmarks (one, two, three, four, palm, fist, like, dislike, ok, call,
  rock, thumb_index, little_finger, hand_heart, ...).
- JESTER: 20BN-Jester dynamic gesture classes approximated by trajectory rules
  (swiping left/right/up/down, pushing/pulling hand, zooming with full hands, ...).
- SYNA: Project-specific gestures from SYNA_Gesture_AI_Catalog.docx.

Gestures intentionally NOT included (unreliable from a laptop webcam or inappropriate):
middle_finger, mute (needs face landmarks), crossed fingers, finger snap pose, two_up vs peace
distinction, full-body poses that need the lower body (steps, bow, lean) and arm raises
(disabled because they collide with two-hand interaction).
"""

from __future__ import annotations

from dataclasses import dataclass

GLOBAL_CONTEXT = "GLOBAL"


@dataclass(frozen=True)
class GestureSpec:
    id: str
    name_vi: str
    description_vi: str
    category: str  # STATIC_ONE_HAND | STATIC_TWO_HAND | DYNAMIC_ONE_HAND | DYNAMIC_TWO_HAND | BODY_POSE
    sources: tuple[str, ...]
    reserved: bool = False  # System gesture: cannot be bound by users
    reserved_reason: str = ""

    @property
    def hands(self) -> tuple[str, ...]:
        return gesture_hands(self.category)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "nameVi": self.name_vi,
            "descriptionVi": self.description_vi,
            "category": self.category,
            "sources": list(self.sources),
            "reserved": self.reserved,
            "reservedReason": self.reserved_reason,
            "hands": list(self.hands),
        }


# What an action's "target" refers to
TARGET_NONE = "NONE"
TARGET_DEVICE_TYPE = "DEVICE_TYPE"  # e.g. LIGHT
TARGET_DEVICE = "DEVICE"  # device UUID
TARGET_SCENE = "SCENE"  # scene UUID
TARGET_GROUP = "GROUP"  # device group UUID

# Who performs a gesture. BOTH = a two-hand gesture (or body pose);
# COMBO = left-hand static gesture + right-hand static gesture held together ("LEFT+RIGHT").
HAND_RIGHT = "RIGHT"
HAND_LEFT = "LEFT"
HAND_BOTH = "BOTH"
HAND_COMBO = "COMBO"
HANDS: tuple[str, ...] = (HAND_RIGHT, HAND_LEFT, HAND_BOTH, HAND_COMBO)


def gesture_hands(category: str) -> tuple[str, ...]:
    """Hands that can perform a gesture of this category (combos are built from STATIC_ONE_HAND)."""
    if category == "STATIC_ONE_HAND":
        return (HAND_RIGHT, HAND_LEFT)
    if category == "DYNAMIC_ONE_HAND":
        return (HAND_RIGHT,)  # trajectories are only tracked for the right hand
    return (HAND_BOTH,)


@dataclass(frozen=True)
class ActionSpec:
    id: str
    name_vi: str
    contexts: tuple[str, ...]  # Device types (or GLOBAL) where the action is valid
    target_kind: str = TARGET_NONE

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "nameVi": self.name_vi,
            "contexts": list(self.contexts),
            "targetKind": self.target_kind,
        }


@dataclass(frozen=True)
class Binding:
    action: str
    target: str | None = None

    def to_dict(self) -> dict:
        return {"action": self.action, "target": self.target} if self.target else {"action": self.action}


def binding_key(hand: str, gesture: str) -> str:
    return f"{hand}:{gesture}"


def split_binding_key(key: str) -> tuple[str, str]:
    """'LEFT:FIST' -> ('LEFT', 'FIST'); a bare gesture means the right hand (legacy format)."""
    if ":" in key:
        hand, gesture = key.split(":", 1)
        return hand, gesture
    return HAND_RIGHT, key


def combo_gesture(left: str, right: str) -> str:
    return f"{left}+{right}"


def split_combo(gesture: str) -> tuple[str, str] | None:
    """'ROCK+PINKY_UP' -> ('ROCK', 'PINKY_UP')."""
    parts = gesture.split("+")
    return (parts[0], parts[1]) if len(parts) == 2 and all(parts) else None


_S1 = "STATIC_ONE_HAND"
_S2 = "STATIC_TWO_HAND"
_D1 = "DYNAMIC_ONE_HAND"
_D2 = "DYNAMIC_TWO_HAND"

GESTURES: tuple[GestureSpec, ...] = (
    # --- Static, one hand ---
    GestureSpec("OPEN_PALM", "Xòe bàn tay", "Năm ngón duỗi, lòng bàn tay hướng camera.", _S1, ("MEDIAPIPE", "HAGRID")),
    GestureSpec("FIST", "Nắm tay", "Các ngón khép thành nắm đấm.", _S1, ("MEDIAPIPE", "HAGRID")),
    GestureSpec("THUMBS_UP", "Ngón cái hướng lên", "Ngón cái chỉ lên, các ngón khác khép.", _S1, ("MEDIAPIPE", "HAGRID")),
    GestureSpec("THUMBS_DOWN", "Ngón cái hướng xuống", "Ngón cái chỉ xuống, các ngón khác khép.", _S1, ("MEDIAPIPE", "HAGRID")),
    GestureSpec("THUMB_LEFT", "Ngón cái chỉ trái", "Ngón cái chỉ ngang sang trái màn hình, các ngón khác khép.", _S1, ("SYNA",)),
    GestureSpec("THUMB_RIGHT", "Ngón cái chỉ phải", "Ngón cái chỉ ngang sang phải màn hình, các ngón khác khép.", _S1, ("SYNA",)),
    GestureSpec("POINTING", "Chỉ ngón trỏ", "Chỉ ngón trỏ duỗi (1 ngón).", _S1, ("MEDIAPIPE", "HAGRID")),
    GestureSpec("TWO_FINGERS", "Hai ngón / chữ V", "Ngón trỏ và ngón giữa duỗi.", _S1, ("MEDIAPIPE", "HAGRID")),
    GestureSpec("THREE_FINGERS", "Ba ngón", "Ngón trỏ, giữa, áp út duỗi.", _S1, ("HAGRID",)),
    GestureSpec("FOUR_FINGERS", "Bốn ngón", "Bốn ngón duỗi, ngón cái khép.", _S1, ("HAGRID",)),
    GestureSpec("PINKY_UP", "Giơ ngón út", "Chỉ ngón út duỗi.", _S1, ("HAGRID",)),
    GestureSpec("SHAKA", "Dấu Shaka / gọi điện", "Ngón cái và ngón út duỗi.", _S1, ("HAGRID",)),
    GestureSpec("ROCK", "Dấu Rock", "Ngón trỏ và ngón út duỗi, ngón cái khép.", _S1, ("HAGRID",)),
    GestureSpec("ILOVEYOU", "Dấu I Love You", "Ngón cái, ngón trỏ và ngón út duỗi.", _S1, ("MEDIAPIPE",)),
    GestureSpec("FINGER_GUN", "Hình chữ L / súng", "Ngón cái và ngón trỏ duỗi tạo góc vuông.", _S1, ("HAGRID",)),
    GestureSpec("PINCH", "Chụm ngón", "Đầu ngón cái và ngón trỏ chạm nhau, các ngón khác khép.", _S1, ("SYNA",)),
    GestureSpec(
        "OK_SIGN", "Dấu OK", "Ngón cái và ngón trỏ tạo vòng tròn.", _S1, ("HAGRID",),
        reserved=True, reserved_reason="Dùng để xác nhận / thoát chế độ chỉnh độ sáng, màu, hẹn giờ.",
    ),
    # --- Static, two hands ---
    GestureSpec("HAND_HEART", "Tạo hình trái tim", "Hai tay chạm đầu ngón cái và ngón trỏ tạo hình trái tim.", _S2, ("HAGRID",)),
    # --- Dynamic, one hand ---
    GestureSpec("SWIPE_LEFT", "Vuốt sang trái", "Vuốt nhanh tay phải từ phải sang trái.", _D1, ("JESTER",)),
    GestureSpec("SWIPE_RIGHT", "Vuốt sang phải", "Vuốt nhanh tay phải từ trái sang phải.", _D1, ("JESTER",)),
    GestureSpec("MOVE_UP", "Vuốt lên", "Di chuyển tay nhanh lên trên.", _D1, ("JESTER",)),
    GestureSpec("MOVE_DOWN", "Vuốt xuống", "Di chuyển tay nhanh xuống dưới.", _D1, ("JESTER",)),
    GestureSpec("PUSH_FORWARD", "Đẩy tay tới", "Đẩy bàn tay về phía camera.", _D1, ("JESTER",)),
    GestureSpec("PULL_BACK", "Kéo tay lui", "Kéo bàn tay ra xa camera.", _D1, ("JESTER",)),
    GestureSpec("WAVE", "Vẫy tay", "Vẫy tay qua lại 1-2 lần.", _D1, ("SYNA",)),
    GestureSpec("DOUBLE_WAVE", "Vẫy tay nhiều lần", "Vẫy tay qua lại từ 2 lượt trở lên.", _D1, ("SYNA",)),
    GestureSpec("CIRCLE_CW", "Vẽ vòng tròn thuận chiều", "Đầu ngón trỏ vẽ vòng tròn theo chiều kim đồng hồ.", _D1, ("JESTER", "SYNA")),
    GestureSpec("CIRCLE_CCW", "Vẽ vòng tròn ngược chiều", "Đầu ngón trỏ vẽ vòng tròn ngược chiều kim đồng hồ.", _D1, ("JESTER", "SYNA")),
    # --- Dynamic, two hands ---
    GestureSpec("HANDS_APART", "Kéo hai tay ra xa", "Hai tay cùng lúc di chuyển ra xa nhau (zoom in).", _D2, ("JESTER", "SYNA")),
    GestureSpec("HANDS_TOGETHER", "Kéo hai tay lại gần", "Hai tay cùng lúc di chuyển lại gần nhau (zoom out).", _D2, ("JESTER", "SYNA")),
)

GESTURE_BY_ID: dict[str, GestureSpec] = {g.id: g for g in GESTURES}

# Names produced by recognizers that are physically the same gesture as a catalog entry.
GESTURE_ALIASES: dict[str, str] = {
    "VICTORY": "TWO_FINGERS",
    "ONE_FINGER": "POINTING",
    "FIVE_FINGERS": "OPEN_PALM",
    "SWIPE_UP": "MOVE_UP",
    "SWIPE_DOWN": "MOVE_DOWN",
    # Finger-count fallbacks from the static classifier
    "FINGERS_2": "TWO_FINGERS",
    "FINGERS_3": "THREE_FINGERS",
    "FINGERS_4": "FOUR_FINGERS",
}


def canonical_gesture(name: str) -> str:
    return GESTURE_ALIASES.get(name, name)



# Device types the gesture system can control (backend device types are normalized to these),
# in left-hand finger order. The water pump has no finger: it is reached through shortcuts.
DEVICE_TYPES: tuple[str, ...] = ("LIGHT", "AC", "FAN", "ROLLING_DOOR", "CURTAIN", "WATER_PUMP")
DEVICE_TYPE_NAMES_VI: dict[str, str] = {
    "LIGHT": "Đèn",
    "AC": "Điều hòa",
    "FAN": "Quạt",
    "ROLLING_DOOR": "Cửa cuốn",
    "CURTAIN": "Rèm",
    "WATER_PUMP": "Máy bơm nước",
}
CONTEXTS: tuple[str, ...] = (GLOBAL_CONTEXT, *DEVICE_TYPES)

_ALL = CONTEXTS
_DEVICES_POWER = ("LIGHT", "AC", "FAN", "WATER_PUMP")
_DEVICES_OPENABLE = ("ROLLING_DOOR", "CURTAIN")

ACTIONS: tuple[ActionSpec, ...] = (
    # --- Selection / navigation ---
    ActionSpec("SELECT_TYPE", "Chọn loại thiết bị", _ALL, TARGET_DEVICE_TYPE),
    ActionSpec("SELECT_DEVICE", "Chọn thiết bị cụ thể", _ALL, TARGET_DEVICE),
    ActionSpec("DEVICE_NEXT", "Thiết bị cùng loại tiếp theo", _ALL),
    ActionSpec("DEVICE_PREV", "Thiết bị cùng loại trước đó", _ALL),
    # --- Scenes / groups ---
    ActionSpec("RUN_SCENE", "Chạy kịch bản", _ALL, TARGET_SCENE),
    ActionSpec("GROUP_ON", "Bật nhóm thiết bị", _ALL, TARGET_GROUP),
    ActionSpec("GROUP_OFF", "Tắt nhóm thiết bị", _ALL, TARGET_GROUP),
    # --- Selected device ---
    ActionSpec("POWER_ON", "Bật", _DEVICES_POWER),
    ActionSpec("POWER_OFF", "Tắt", _DEVICES_POWER),
    ActionSpec("BRIGHTNESS_MODE", "Vào chế độ chỉnh độ sáng", ("LIGHT",)),
    ActionSpec("COLOR_MODE", "Vào chế độ chỉnh màu RGB", ("LIGHT",)),
    ActionSpec("TEMP_UP", "Tăng nhiệt độ 1°C", ("AC",)),
    ActionSpec("TEMP_DOWN", "Giảm nhiệt độ 1°C", ("AC",)),
    ActionSpec("MODE_NEXT", "Chế độ tiếp theo (AUTO→COOL→DRY→HEAT)", ("AC",)),
    ActionSpec("MODE_PREV", "Chế độ trước đó", ("AC",)),
    ActionSpec("SWING_TOGGLE", "Bật/tắt swing", ("AC",)),
    ActionSpec("FAN_SPEED_NEXT", "Tốc độ quạt AC tiếp theo", ("AC",)),
    ActionSpec("FAN_SPEED_PREV", "Tốc độ quạt AC trước đó", ("AC",)),
    ActionSpec("TIMER_SETUP", "Vào chế độ hẹn giờ tắt", ("AC",)),
    ActionSpec("CANCEL_TIMER", "Hủy hẹn giờ", ("AC",)),
    ActionSpec("OPEN", "Mở", _DEVICES_OPENABLE),
    ActionSpec("CLOSE", "Đóng", _DEVICES_OPENABLE),
    ActionSpec("STOP", "Dừng", _DEVICES_OPENABLE),
)

ACTION_BY_ID: dict[str, ActionSpec] = {a.id: a for a in ACTIONS}

# Actions users can bind to their own gestures (shortcuts) in the SYNA app.
SHORTCUT_ACTIONS: tuple[str, ...] = ("SELECT_DEVICE", "RUN_SCENE", "GROUP_ON", "GROUP_OFF")


def _right(table: dict[str, str]) -> dict[str, Binding]:
    return {binding_key(HAND_RIGHT, g): Binding(a) for g, a in table.items()}


_POWER_DEFAULTS = {
    "OPEN_PALM": "POWER_ON",
    "FOUR_FINGERS": "POWER_ON",
    "FIST": "POWER_OFF",
    "THUMBS_UP": "POWER_OFF",
    "PINCH": "POWER_OFF",
}
_CURTAIN_DEFAULTS = {
    "OPEN_PALM": "OPEN",
    "FOUR_FINGERS": "OPEN",
    "FIST": "CLOSE",
    "THUMBS_UP": "CLOSE",
    "PINCH": "CLOSE",
    "POINTING": "STOP",
}

# Fixed default gestures (README section 1): the left hand's finger count selects the device
# (1 Đèn, 2 Điều hòa, 3 Quạt, 4 Cửa cuốn, 5 Rèm), the right hand controls the selected device.
# The water pump keeps its right-hand gestures but is selected with a user shortcut.
# With several lights, right-hand FINGER_GUN switches to the next light (wraps around).
DEFAULT_BINDINGS: dict[str, dict[str, Binding]] = {
    GLOBAL_CONTEXT: {
        binding_key(HAND_LEFT, "POINTING"): Binding("SELECT_TYPE", "LIGHT"),
        binding_key(HAND_LEFT, "TWO_FINGERS"): Binding("SELECT_TYPE", "AC"),
        binding_key(HAND_LEFT, "THREE_FINGERS"): Binding("SELECT_TYPE", "FAN"),
        binding_key(HAND_LEFT, "FOUR_FINGERS"): Binding("SELECT_TYPE", "ROLLING_DOOR"),
        binding_key(HAND_LEFT, "OPEN_PALM"): Binding("SELECT_TYPE", "CURTAIN"),
    },
    "LIGHT": _right({
        **_POWER_DEFAULTS,
        "TWO_FINGERS": "BRIGHTNESS_MODE",
        "POINTING": "COLOR_MODE",
        "FINGER_GUN": "DEVICE_NEXT",
    }),
    "AC": _right({
        **_POWER_DEFAULTS,
        "POINTING": "TEMP_UP",
        "TWO_FINGERS": "TEMP_DOWN",
        "CIRCLE_CW": "MODE_NEXT",
        "CIRCLE_CCW": "MODE_PREV",
        "SHAKA": "SWING_TOGGLE",
        "SWIPE_RIGHT": "FAN_SPEED_NEXT",
        "SWIPE_LEFT": "FAN_SPEED_PREV",
        "THREE_FINGERS": "TIMER_SETUP",
        "THUMBS_DOWN": "CANCEL_TIMER",
    }),
    "FAN": _right(_POWER_DEFAULTS),
    "ROLLING_DOOR": _right(_CURTAIN_DEFAULTS),
    "CURTAIN": _right(_CURTAIN_DEFAULTS),
    "WATER_PUMP": _right(_POWER_DEFAULTS),
}

# Gestures used inside the continuous modes (brightness up/down) besides the tables above.
MODE_GESTURE_KEYS: tuple[str, ...] = (binding_key(HAND_RIGHT, "MOVE_UP"), binding_key(HAND_RIGHT, "MOVE_DOWN"))

# "HAND:GESTURE" keys taken by the default gestures: users cannot bind them to shortcuts.
DEFAULT_GESTURE_KEYS: frozenset[str] = frozenset(
    {k for table in DEFAULT_BINDINGS.values() for k in table} | set(MODE_GESTURE_KEYS)
)

# Backend device types (devices.device_type) -> gesture device type.
# The GATE motor was repurposed as the curtain.
BACKEND_TYPE_MAP: dict[str, str] = {
    "LIGHT": "LIGHT", "LED": "LIGHT", "LED_RGB": "LIGHT", "RGB": "LIGHT", "LED_STRIP": "LIGHT", "BULB": "LIGHT",
    "AC": "AC", "AIR_CONDITIONER": "AC",
    "FAN": "FAN",
    "ROLLING_DOOR": "ROLLING_DOOR",
    "CURTAIN": "CURTAIN", "BLIND": "CURTAIN", "GATE": "CURTAIN",
    "WATER_PUMP": "WATER_PUMP", "PUMP": "WATER_PUMP",
}
