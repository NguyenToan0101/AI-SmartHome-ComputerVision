"""Unified Gesture AI Pipeline: Static Hand, Dynamic Motion, and Body Pose.

Supports:
- Multi-hand recognition (Left Hand device selection, Right Hand action commands).
- Static Hand Gestures: OPEN_PALM, FIST, THUMBS_UP, THUMBS_DOWN, THUMB_LEFT, THUMB_RIGHT, POINTING, ONE_FINGER,
  TWO_FINGERS, THREE_FINGERS, FOUR_FINGERS, OK_SIGN, PINCH, SHAKA, ROCK, ILOVEYOU, FINGER_GUN, PINKY_UP.
- Dynamic Hand Gestures: SWIPE_LEFT, SWIPE_RIGHT, MOVE_UP, MOVE_DOWN, WAVE, DOUBLE_WAVE, PUSH_FORWARD, PULL_BACK, CIRCLE_CW, CIRCLE_CCW.
- Two-Hand Gestures: HAND_HEART (static), HANDS_APART / HANDS_TOGETHER (dynamic).
- Full catalog with metadata: app/intent/catalog.py
- No body-pose gesture: ARMS_CROSSED was removed and arm raises are disabled, so the pose model is not run.
"""

from __future__ import annotations

import dataclasses
import logging
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from ...config import normalize_gesture_name
from ...intent.catalog import (
    DEVICE_TYPE_NAMES_VI,
    GLOBAL_CONTEXT,
    HAND_BOTH,
    HAND_COMBO,
    HAND_LEFT,
    HAND_RIGHT,
    split_binding_key,
)
from ...intent.gesture_intent import IMMEDIATE_LEFT_ACTIONS
from ...intent.models import GestureResult, Intent, TwoHandFrame
from .debounce import DYNAMIC_GESTURES, GestureDebouncer, MajorityFilter
from .dynamic_detector import DynamicGestureDetector
from .hand_features import classify_static_hand_gesture, extract_finger_states
from .two_hand_detector import TwoHandGestureDetector

log = logging.getLogger("perception.gesture")

GestureCallback = Callable[[GestureResult], None]
IntentCallback = Callable[[Intent], None]


@dataclass
class HandObservation:
    landmarks: Any
    canned: str | None = None
    canned_score: float = 0.0
    label: str | None = None  # MediaPipe handedness: "Left" / "Right"
    label_score: float = 0.0


def _position_is_left(lms: Any) -> bool:
    """Fallback when handedness is unknown: screen position + anatomy (mirrored frame, palm to camera)."""
    wrist_x = lms[0].x
    is_anatomical_left = len(lms) >= 18 and lms[2].x > lms[17].x
    return wrist_x < 0.48 or (wrist_x <= 0.55 and is_anatomical_left)


def assign_hands(hands: list[HandObservation]) -> tuple[HandObservation | None, HandObservation | None]:
    """(left, right) hand of the user.

    `label` is the user's real hand ("Left" / "Right"), already corrected by the pipeline for the
    MediaPipe Tasks convention (see UnifiedGesturePipeline._user_hand_label). It is used first because
    it does not depend on where the hand is, so a right
    hand swiping left across the middle of the image stays the right hand (the old position rule turned
    it into the left hand mid-swipe, which wiped the swipe and changed the selected device).
    """
    labelled = [h for h in hands if h.label in ("Left", "Right") and h.label_score >= 0.6]
    if len(hands) == 1:
        h = hands[0]
        if labelled:
            return (h, None) if h.label == "Left" else (None, h)
        return (h, None) if _position_is_left(h.landmarks) else (None, h)
    if len(hands) >= 2:
        a, b = hands[0], hands[1]
        if len(labelled) == 2 and a.label != b.label:
            return (a, b) if a.label == "Left" else (b, a)
        a, b = sorted((a, b), key=lambda h: h.landmarks[0].x)
        return a, b
    return None, None


class UnifiedGesturePipeline:
    def __init__(
        self,
        hand_model_path: Path,
        min_confidence: float = 0.60,
        handedness: str = "mediapipe",  # "mediapipe" (labels) or "position" (screen side)
        swap_handedness: bool = True,
    ):
        self._min_confidence = min_confidence
        self._handedness = handedness
        # MediaPipe Tasks labels the hands of the mirrored (selfie) frame the other way round from the
        # user's real hands: its "Left" was the user's right hand. Swap them so LEFT/RIGHT are the user's.
        self._swap_handedness = swap_handedness

        if not hand_model_path.exists():
            raise FileNotFoundError(f"Hand gesture model missing: {hand_model_path}")

        # MediaPipe Gesture Recognizer with num_hands=2 for two-hand interaction
        hand_options = mp_vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            # Fast swipes blur the hand: a lower tracking threshold keeps it tracked during the motion
            min_tracking_confidence=min(min_confidence, 0.5),
        )
        self._hand_recognizer = mp_vision.GestureRecognizer.create_from_options(hand_options)

        # Dynamic Gesture Detector (Temporal buffer for swipe, wave, push/pull, circle, move)
        self._dynamic_detector = DynamicGestureDetector()

        # Two-hand detector (HAND_HEART, HANDS_APART, HANDS_TOGETHER)
        self._two_hand_detector = TwoHandGestureDetector()

    def _user_hand_label(self, mp_label: str | None) -> str | None:
        """MediaPipe handedness label -> the user's real hand."""
        if getattr(self, "_swap_handedness", False) and mp_label in ("Left", "Right"):
            return "Right" if mp_label == "Left" else "Left"
        return mp_label

    def process_frame(
        self, frame_bgr: Any, timestamp_ms: int
    ) -> tuple[GestureResult | None, dict[str, Any]]:
        """Run perception across hand, dynamic, and pose pipelines for a single frame."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        debug_meta: dict[str, Any] = {
            "hand_landmarks": None,
            "left_hand_landmarks": None,
            "right_hand_landmarks": None,
            "left_hand_fingers": 0,
            "right_hand_fingers": 0,
            "left_hand_gesture": None,
            "right_hand_gesture": None,
            "pose_landmarks": None,
            "pose_gesture": None,
            "right_index_x": None,
            "right_index_y": None,
            "two_hand_frame": None,
            "two_hand_gesture": None,
        }

        # 1. MediaPipe Hand Tracking (up to 2 hands)
        hand_result = self._hand_recognizer.recognize_for_video(mp_image, timestamp_ms)

        left_lms = None
        right_lms = None
        left_canned_name, left_canned_score = None, 0.0
        right_canned_name, right_canned_score = None, 0.0

        if hand_result.hand_landmarks:
            hands = []
            for i, lms in enumerate(hand_result.hand_landmarks[:2]):
                c_name, c_score = None, 0.0
                if len(hand_result.gestures) > i and hand_result.gestures[i]:
                    c_name = hand_result.gestures[i][0].category_name
                    c_score = hand_result.gestures[i][0].score
                label, label_score = None, 0.0
                handedness = getattr(hand_result, "handedness", None) or []
                if self._handedness == "mediapipe" and len(handedness) > i and handedness[i]:
                    label = self._user_hand_label(handedness[i][0].category_name)
                    label_score = handedness[i][0].score
                hands.append(HandObservation(lms, c_name, c_score, label, label_score))
            left_obs, right_obs = assign_hands(hands)
            if left_obs:
                left_lms, left_canned_name, left_canned_score = left_obs.landmarks, left_obs.canned, left_obs.canned_score
            if right_obs:
                right_lms, right_canned_name, right_canned_score = right_obs.landmarks, right_obs.canned, right_obs.canned_score

        debug_meta["left_hand_landmarks"] = left_lms
        debug_meta["right_hand_landmarks"] = right_lms
        debug_meta["hand_landmarks"] = right_lms or left_lms

        # 2. Extract Left Hand Features (Device Selection ONLY)
        left_fingers_count = 0
        left_gesture_name = None
        if left_lms:
            l_state = extract_finger_states(left_lms, is_right_hand=False)
            left_fingers_count = l_state.count
            l_gest, _ = classify_static_hand_gesture(
                left_lms,
                canned_name=left_canned_name,
                canned_score=left_canned_score,
                is_right_hand=False,
            )
            left_gesture_name = l_gest
            debug_meta["left_hand_fingers"] = left_fingers_count
            debug_meta["left_hand_gesture"] = left_gesture_name

        # 3. Extract Right Hand Features (Action Dispatch ONLY)
        right_fingers_count = 0
        right_static_name = None
        right_static_conf = 0.0
        right_index_x = None
        right_index_y = None

        if right_lms:
            r_state = extract_finger_states(right_lms, is_right_hand=True)
            right_fingers_count = r_state.count
            right_static_name, right_static_conf = classify_static_hand_gesture(
                right_lms,
                canned_name=right_canned_name,
                canned_score=right_canned_score,
                is_right_hand=True,
            )
            right_index_x = right_lms[8].x  # Index finger tip x
            right_index_y = right_lms[8].y  # Index finger tip y
            debug_meta["right_hand_fingers"] = right_fingers_count
            debug_meta["right_hand_gesture"] = right_static_name
            debug_meta["right_index_x"] = right_index_x
            debug_meta["right_index_y"] = right_index_y

        # 4. Dynamic Gesture Recognition (Circle, Swipe, Wave, Move, Push/Pull) - strictly on RIGHT hand
        dynamic_name, dynamic_conf = None, 0.0
        if right_lms:
            dynamic_name, dynamic_conf = self._dynamic_detector.update(right_lms, timestamp_ms)
            if dynamic_name:
                debug_meta["dynamic_gesture"] = (dynamic_name, dynamic_conf)
        else:
            # A hand missed for a frame or two (motion blur) must not wipe the trajectory;
            # update(None) clears it only after a real gap.
            self._dynamic_detector.update(None, timestamp_ms)

        # If hand is moving fast across frames, suppress static OPEN_PALM / FOUR_FINGERS to prevent SWIPE from being confused
        if self._dynamic_detector.is_hand_moving_fast():
            if right_static_name in ("OPEN_PALM", "FOUR_FINGERS"):
                right_static_name = None

        # 4b. Two-hand gestures (both hands must be visible)
        two_hand_name, two_hand_conf = self._two_hand_detector.update(left_lms, right_lms, timestamp_ms)
        if two_hand_name:
            debug_meta["two_hand_gesture"] = (two_hand_name, two_hand_conf)
            # The right hand's own trajectory was part of the two-hand motion; do not also read it as a swipe.
            self._dynamic_detector.reset()
            dynamic_name, dynamic_conf = None, 0.0

        # Construct TwoHandFrame
        two_hand_frame = TwoHandFrame(
            left_hand_gesture=left_gesture_name,
            left_hand_fingers=left_fingers_count,
            right_hand_gesture=dynamic_name or right_static_name,
            right_hand_fingers=right_fingers_count,
            right_index_x=right_index_x,
            right_index_y=right_index_y,
            two_hand_gesture=two_hand_name,
            timestamp=time.time(),
        )
        debug_meta["two_hand_frame"] = two_hand_frame

        # Top candidate: two-hand gesture, then the right hand.
        # The left hand is handled by the gesture loop (selection + left-hand shortcuts + combos).
        if two_hand_name:
            return GestureResult(
                gesture=two_hand_name, confidence=two_hand_conf, source="GESTURE_AI", hand=HAND_BOTH
            ), debug_meta
        if dynamic_name:
            return GestureResult(gesture=dynamic_name, confidence=dynamic_conf, source="GESTURE_AI"), debug_meta
        if right_static_name and right_static_conf >= self._min_confidence:
            return GestureResult(gesture=right_static_name, confidence=right_static_conf, source="GESTURE_AI"), debug_meta

        return None, debug_meta

    def close(self) -> None:
        try:
            self._hand_recognizer.close()
        except Exception:
            pass


def _ascii(text: str) -> str:
    """OpenCV Hershey fonts are ASCII only: strip Vietnamese diacritics for the HUD."""
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


_FINGER_LABELS = {
    "POINTING": "1 ngon",
    "TWO_FINGERS": "2 ngon",
    "THREE_FINGERS": "3 ngon",
    "FOUR_FINGERS": "4 ngon",
    "OPEN_PALM": "5 ngon",
}


def _left_hand_shortcuts(state_mgr: Any) -> list[tuple[str, bool]]:
    """HUD rows: default left-hand device selection + left-hand device shortcuts (label, is_active)."""
    active_type = state_mgr.active_device.value
    target = state_mgr.active_target()
    rows: list[tuple[str, bool]] = []
    for key, binding in state_mgr.bindings.default_table(GLOBAL_CONTEXT).items():
        hand, gesture = split_binding_key(key)
        if hand != HAND_LEFT or binding.action != "SELECT_TYPE":
            continue
        count = len(state_mgr.devices.candidates(binding.target))
        name = DEVICE_TYPE_NAMES_VI.get(binding.target, binding.target)
        label = f"{_FINGER_LABELS.get(gesture, gesture)}: {name}" + (f" ({count})" if count > 1 else "")
        rows.append((label, binding.target == active_type))
    for key, binding in state_mgr.bindings.shortcuts().items():
        hand, gesture = split_binding_key(key)
        if hand != HAND_LEFT or binding.action != "SELECT_DEVICE":
            continue
        device = state_mgr.devices.get(binding.target)
        rows.append((f"{gesture}: {device.name if device else '?'}", bool(device and target and device.id == target.id)))
    return rows


def _device_line(state_mgr: Any) -> str:
    """'Dang dieu khien: <name> (i/n)'; with lights, every light with the selected one in [brackets]."""
    dtype = state_mgr.active_device.value
    target = state_mgr.active_target()
    if target is None:
        return f"Chua co {DEVICE_TYPE_NAMES_VI.get(dtype, dtype)}"
    pos, total = state_mgr.active_position()
    if dtype == "LIGHT" and total > 1:
        lights = state_mgr.devices.candidates(dtype)
        names = [f"[{d.name}]" if d.id == target.id else d.name for d in lights]
        line = f"Den {pos}/{total}: " + " | ".join(names) + "  (vuot trai/phai: doi den)"
        if len(line) <= 95 or not pos:
            return line
        # Too long for the camera window: previous < [selected] > next
        prev, nxt = lights[(pos - 2) % total], lights[pos % total]
        return f"Den {pos}/{total}: {prev.name} < [{target.name}] > {nxt.name}"
    return f"Dang dieu khien: {target.name}" + (f" ({pos}/{total})" if total > 1 and pos else "")


class _CaptureAdapter:
    """Cho RealSense D455 (pyrealsense2) dùng như cv2.VideoCapture: read() -> (ok, frame BGR)."""

    def __init__(self, source: Any):
        self._source = source

    def isOpened(self) -> bool:  # noqa: N802 - giống API của OpenCV
        return True

    def read(self) -> tuple[bool, Any]:
        frame = self._source.read()
        return (frame is not None), (None if frame is None else frame.color)

    def release(self) -> None:
        self._source.close()

    @property
    def name(self) -> str:
        return str(getattr(self._source, "name", "RealSense D455"))


def open_gesture_camera(camera: str, camera_index: int, realsense: dict[str, Any] | None = None) -> Any:
    """camera: webcam | realsense | auto. Cử chỉ chỉ cần ảnh màu: D455 mở không độ sâu / hồng ngoại cho nhẹ."""
    kind = (camera or "webcam").lower()
    if kind in ("realsense", "auto"):
        from ..face.camera_source import RealSenseSource

        rs_cfg = realsense or {}
        try:
            return _CaptureAdapter(RealSenseSource(
                width=int(rs_cfg.get("width", 848)), height=int(rs_cfg.get("height", 480)),
                fps=int(rs_cfg.get("fps", 30)), enable_ir=False, emitter=False, temporal_filter=False))
        except RuntimeError as exc:
            if kind == "realsense":
                raise
            log.info("Không dùng được RealSense cho cử chỉ (%s) -> dùng webcam", exc)
    return cv2.VideoCapture(camera_index)


def run_gesture_loop(
    camera_index: int,
    model_path: Path,
    min_confidence: float = 0.60,
    stable_frames: int = 8,
    cooldown_seconds: float = 2.0,
    on_gesture: GestureCallback | None = None,
    on_intent: IntentCallback | None = None,
    settings: Any | None = None,
    feedback_provider: Callable[[], tuple[str, tuple[int, int, int]] | None] | None = None,
    window_title: str = "Hesta SmartHome OS - Gesture AI (q to quit)",
    camera: str = "webcam",
) -> None:
    """Capture webcam stream, run real-time perception, display rich HUD overlay, and dispatch intents."""
    from ...config import load_settings
    from ...intent.gesture_intent import GestureStateManager, get_default_state_manager

    settings = settings or load_settings()
    state_mgr = get_default_state_manager(settings)

    realsense_cfg = ((getattr(settings, "face", {}) or {}).get("local") or {}).get("realsense") or {}
    cap = open_gesture_camera(camera, camera_index, realsense_cfg)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {camera_index}. "
            "Please verify webcam permissions or change CAMERA_INDEX in .env."
        )

    gesture_cfg = getattr(settings, "gesture", {}) or {}
    pipeline = UnifiedGesturePipeline(
        hand_model_path=model_path,
        min_confidence=min_confidence,
        handedness=str(gesture_cfg.get("handedness", "mediapipe")),
        swap_handedness=bool(gesture_cfg.get("swap_handedness", True)),
    )
    debouncer = GestureDebouncer(
        stable_frames=stable_frames,
        cooldown_seconds=cooldown_seconds,
        dynamic_cooldown_seconds=float(gesture_cfg.get("dynamic_cooldown_seconds", 0.8)),
    )
    left_debouncer = GestureDebouncer(stable_frames=stable_frames, cooldown_seconds=cooldown_seconds)
    # The left hand selects the device every frame: a one-frame misread (5 fingers read as 4) must not
    # switch the device just as the right hand fires a command, so it is smoothed by a majority vote.
    left_filter = MajorityFilter(
        window=int(gesture_cfg.get("left_hand_window", 7)),
        min_votes=int(gesture_cfg.get("left_hand_votes", 5)),
    )

    start_mono = time.monotonic()
    last_fired_gesture: str | None = None
    last_fired_time: float = 0.0

    current_preview_rgb: tuple[int, int, int] = (255, 255, 255)
    current_preview_brightness: int = 50

    def _color_cb(r: int, g: int, b: int) -> None:
        nonlocal current_preview_rgb
        current_preview_rgb = (r, g, b)

    def _brightness_cb(br: int) -> None:
        nonlocal current_preview_brightness
        current_preview_brightness = br

    fps, fps_t0, fps_n = 0.0, time.monotonic(), 0
    log.info("Gesture perception loop started (camera=%s, min_conf=%.2f)",
             "RealSense D455" if isinstance(cap, _CaptureAdapter) else f"webcam #{camera_index}", min_confidence)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.warning("Webcam frame read failed; exiting loop")
                break

            # Mirror frame horizontally for intuitive interaction
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            fps_n += 1
            now_fps = time.monotonic()
            if now_fps - fps_t0 >= 1.0:
                fps, fps_t0, fps_n = fps_n / (now_fps - fps_t0), now_fps, 0
            timestamp_ms = int((time.monotonic() - start_mono) * 1000)

            candidate, debug_meta = pipeline.process_frame(frame, timestamp_ms)
            two_hand: TwoHandFrame = debug_meta.get("two_hand_frame")

            # 1. Left hand (smoothed): selection gestures apply at once; other left-hand shortcuts are debounced
            raw_left = None
            if two_hand and two_hand.left_hand_gesture and not two_hand.two_hand_gesture:
                raw_left = normalize_gesture_name(two_hand.left_hand_gesture)
            left_gesture = left_filter.update(raw_left)
            if left_gesture:
                state_mgr.handle_left_hand(left_gesture)
            if two_hand:
                two_hand = dataclasses.replace(
                    two_hand,
                    left_hand_gesture=left_gesture,
                    left_hand_fingers=two_hand.left_hand_fingers if left_gesture else 0,
                )

            # 1b. Left + right static gestures held together may form a user combo shortcut
            if left_gesture and two_hand.right_hand_gesture and two_hand.right_hand_gesture not in DYNAMIC_GESTURES:
                combo = state_mgr.bindings.combo_for(left_gesture, normalize_gesture_name(two_hand.right_hand_gesture))
                if combo:
                    candidate = GestureResult(gesture=combo, confidence=1.0, source="GESTURE_AI", hand=HAND_COMBO)
            left_binding = (
                state_mgr.bindings.resolve(state_mgr.active_device.value, left_gesture, HAND_LEFT)
                if left_gesture else None
            )
            left_fired = left_debouncer.update(
                left_gesture if left_binding and left_binding.action not in IMMEDIATE_LEFT_ACTIONS else None
            )
            if left_fired and on_gesture:
                last_fired_gesture, last_fired_time = f"LEFT {left_fired}", time.monotonic()
                log.info("LEFT-HAND GESTURE EVENT TRIGGERED: %s", left_fired)
                on_gesture(GestureResult(
                    gesture=left_fired,
                    confidence=1.0,
                    source="GESTURE_AI",
                    target_device_type=state_mgr.active_device.value,
                    hand=HAND_LEFT,
                ))

            # 2. Check for continuous / stateful events in state_mgr (realtime RGB, Brightness, Timer)
            # Discrete commands (OPEN_PALM, FIST, etc.) are strictly handled via debouncer below.
            if two_hand and state_mgr.is_in_continuous_mode():
                frame_intent = state_mgr.process_continuous_frame(
                    two_hand,
                    realtime_color_callback=_color_cb,
                    realtime_brightness_callback=_brightness_cb,
                )
                if frame_intent and on_intent:
                    on_intent(frame_intent)

            # 3. Debounce and fire discrete gestures
            fired_gesture_name: str | None = None
            if candidate:
                fired_gesture_name = debouncer.update(candidate.gesture)
            else:
                debouncer.update(None)

            if fired_gesture_name:
                last_fired_gesture = fired_gesture_name
                last_fired_time = time.monotonic()
                log.info("GESTURE EVENT TRIGGERED: %s", fired_gesture_name)

                res = GestureResult(
                    gesture=fired_gesture_name,
                    confidence=candidate.confidence if candidate else 1.0,
                    source="GESTURE_AI",
                    target_device_type=state_mgr.active_device.value,
                    hand=candidate.hand if candidate and candidate.gesture == fired_gesture_name else HAND_RIGHT,
                )

                if on_gesture:
                    on_gesture(res)

            # ================= RICH HUD OVERLAY =================
            # FPS + camera / độ phân giải (góc phải trên, như các camera AI khác)
            cam_name = (cap.name.split(",")[0] if isinstance(cap, _CaptureAdapter)
                        else f"Webcam #{camera_index} {w}x{h}")  # tên RealSense đã có độ phân giải
            info = _ascii(f"{fps:.0f} FPS | {cam_name}")
            (tw, th), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (w - tw - 22, 10), (w - 8, 20 + th + 8), (30, 30, 30), -1)
            cv2.putText(frame, info, (w - tw - 15, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)

            # A. Left-hand selection (defaults + shortcuts) + the device being controlled
            y_offset = 35
            for label, is_selected in _left_hand_shortcuts(state_mgr):
                bg_color = (0, 180, 0) if is_selected else (45, 45, 45)
                txt_color = (255, 255, 255) if is_selected else (170, 170, 170)
                cv2.rectangle(frame, (15, y_offset - 20), (205, y_offset + 8), bg_color, -1)
                cv2.putText(
                    frame,
                    _ascii(("> " if is_selected else "  ") + label)[:26],
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    txt_color,
                    2 if is_selected else 1,
                )
                y_offset += 30

            # Diagnostics: what each hand is read as (left: raw -> after smoothing)
            right_raw = two_hand.right_hand_gesture if two_hand else None
            cv2.putText(
                frame,
                f"Tay trai: {raw_left or '-'} -> {left_gesture or '-'} | Tay phai: {right_raw or '-'}",
                (15, h - 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )

            device_line = _ascii(_device_line(state_mgr))
            if len(device_line) > 95:
                device_line = device_line[:92] + "..."
            cv2.putText(
                frame,
                device_line,
                (15, h - 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if state_mgr.active_target() else (0, 0, 255),
                2,
            )

            # B. Right-hand Current Recognized Gesture & Stability Progress
            if candidate:
                disp_text = f"{candidate.hand}: {candidate.gesture} ({candidate.confidence:.2f})"
                cv2.putText(
                    frame,
                    disp_text,
                    (220, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.80,
                    (0, 255, 255),
                    2,
                )
                bar_width = int(200 * debouncer.progress)
                cv2.rectangle(frame, (220, 50), (420, 62), (60, 60, 60), 1)
                cv2.rectangle(frame, (220, 50), (220 + bar_width, 62), (0, 255, 255), -1)

            # C. Dynamic Modes Visual Status (Realtime Brightness, Realtime RGB, Timer)
            if state_mgr.adjusting_brightness_mode:
                br = current_preview_brightness
                cv2.rectangle(frame, (220, 75), (w - 20, 125), (40, 40, 20), -1)
                cv2.rectangle(frame, (230, 88), (230 + int(br * 1.8), 102), (0, 255, 255), -1)
                cv2.rectangle(frame, (230, 88), (410, 102), (255, 255, 255), 1)
                cv2.putText(
                    frame,
                    f"BRIGHTNESS: {br}% (REALTIME) | Drag UP/DOWN -> OK_SIGN to exit",
                    (230, 118),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 255),
                    1,
                )
            elif state_mgr.drawing_rgb_mode:
                r, g, b = current_preview_rgb
                cv2.rectangle(frame, (220, 75), (w - 20, 125), (30, 30, 30), -1)
                cv2.rectangle(frame, (230, 85), (280, 115), (b, g, r), -1)
                cv2.rectangle(frame, (230, 85), (280, 115), (255, 255, 255), 1)
                cv2.putText(
                    frame,
                    f"RGB: ({r},{g},{b}) (REALTIME) | Drag L/R -> OK_SIGN to exit",
                    (290, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    1,
                )
            elif state_mgr.timer_mode:
                cv2.rectangle(frame, (220, 75), (w - 20, 120), (20, 40, 90), -1)
                cv2.putText(
                    frame,
                    f"AC TIMER: {state_mgr.timer_hours}h | OK_SIGN to set | THUMBS_DOWN to cancel",
                    (230, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

            # D. Cooldown Status or Device Quick Guide Hint
            if debouncer.cooling_down:
                remain = debouncer.cooldown_remaining
                cv2.putText(
                    frame,
                    f"COOLDOWN ({remain:.1f}s)",
                    (220, 150 if (state_mgr.timer_mode or state_mgr.adjusting_brightness_mode or state_mgr.drawing_rgb_mode) else 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                )
            elif not (state_mgr.timer_mode or state_mgr.adjusting_brightness_mode or state_mgr.drawing_rgb_mode):
                # Hint: the default right-hand gestures of the selected device type
                grouped: dict[str, list[str]] = {}
                for key, binding in state_mgr.bindings.default_table(state_mgr.active_device.value).items():
                    hand, gesture = split_binding_key(key)
                    if hand == HAND_RIGHT:
                        grouped.setdefault(binding.action, []).append(gesture)
                parts = [f"{'/'.join(gs)}={a}" for a, gs in grouped.items()]
                hint = f"{state_mgr.active_device.value}: " + " | ".join(parts) if parts else ""
                if len(hint) > 110:
                    hint = hint[:107] + "..."
                if hint:
                    cv2.putText(frame, hint, (220, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 180), 1)

            # E. Bottom Action Banner / Feedback Provider
            banner_text = None
            banner_color = (0, 255, 255)
            if feedback_provider:
                fb = feedback_provider()
                if fb:
                    banner_text, banner_color = fb
            elif last_fired_gesture and (time.monotonic() - last_fired_time < 2.5):
                banner_text = f"ACTION TRIGGERED: {last_fired_gesture}"

            if banner_text:
                cv2.rectangle(frame, (10, h - 55), (w - 10, h - 15), (20, 20, 20), -1)
                cv2.putText(
                    frame,
                    banner_text,
                    (25, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    banner_color,
                    2,
                )

            # F. Hand landmarks visual indicator
            if debug_meta.get("left_hand_landmarks"):
                lw = debug_meta["left_hand_landmarks"][0]
                cv2.circle(frame, (int(lw.x * w), int(lw.y * h)), 7, (0, 255, 0), -1)
            if debug_meta.get("right_hand_landmarks"):
                rw = debug_meta["right_hand_landmarks"][0]
                cv2.circle(frame, (int(rw.x * w), int(rw.y * h)), 7, (255, 0, 0), -1)

            cv2.imshow(window_title, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        pipeline.close()
        cap.release()
        cv2.destroyAllWindows()
        log.info("Gesture perception loop stopped")
