"""Hand Landmark Geometric Feature Extraction & Gesture Classifier.

Analyzes 21 normalized landmarks from MediaPipe Hand Landmarker:
- Counts extended fingers (0 to 5)
- Classifies canonical static gestures:
  * ONE_FINGER, TWO_FINGERS, THREE_FINGERS, FOUR_FINGERS, FIVE_FINGERS
  * OPEN_PALM, FIST
  * OK_SIGN, PINCH
  * POINTING
  * THUMBS_UP, THUMBS_DOWN, THUMB_LEFT, THUMB_RIGHT
  * SHAKA, ROCK, ILOVEYOU, FINGER_GUN, PINKY_UP (HaGRID / MediaPipe vocabulary)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class FingerState:
    thumb: bool = False
    index: bool = False
    middle: bool = False
    ring: bool = False
    pinky: bool = False

    @property
    def count(self) -> int:
        return sum([self.thumb, self.index, self.middle, self.ring, self.pinky])


def _dist(p1: Any, p2: Any) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def _z(p: Any) -> float:
    z = getattr(p, "z", 0.0)
    return float(z) if isinstance(z, (int, float)) else 0.0


def _bend_deg(a: Any, b: Any, c: Any) -> float:
    """Bend at joint b (0 = straight a->b->c), in 3D when depth is available."""
    v1 = (b.x - a.x, b.y - a.y, _z(b) - _z(a))
    v2 = (c.x - b.x, c.y - b.y, _z(c) - _z(b))
    n1, n2 = math.sqrt(sum(v * v for v in v1)), math.sqrt(sum(v * v for v in v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = max(-1.0, min(1.0, sum(x * y for x, y in zip(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def _across_palm(point: Any, index_mcp: Any, pinky_mcp: Any) -> float:
    """Position of `point` along the knuckle line: 0 = index knuckle, 1 = pinky knuckle, < 0 = outside."""
    vx, vy = pinky_mcp.x - index_mcp.x, pinky_mcp.y - index_mcp.y
    n2 = vx * vx + vy * vy
    if n2 < 1e-9:
        return 0.0
    return ((point.x - index_mcp.x) * vx + (point.y - index_mcp.y) * vy) / n2


def hand_scale(landmarks: list[Any]) -> float:
    """Wrist -> middle finger MCP: the scale every distance threshold is relative to.

    Absolute thresholds broke when the hand was far from the camera (small hand in the image):
    an open palm then lost its thumb (read as 4 fingers) or even became OK_SIGN.
    """
    return _dist(landmarks[0], landmarks[9]) or 1e-6


def _angle_deg(a0: Any, a1: Any, b0: Any, b1: Any) -> float:
    """Angle between vectors a0->a1 and b0->b1 in degrees."""
    ax, ay = a1.x - a0.x, a1.y - a0.y
    bx, by = b1.x - b0.x, b1.y - b0.y
    na, nb = math.hypot(ax, ay), math.hypot(bx, by)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cos = max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))
    return math.degrees(math.acos(cos))


def extract_finger_states(landmarks: list[Any], is_right_hand: bool = True) -> FingerState:
    """Detect which fingers are extended based on anatomical landmarks relative to wrist and MCP joints."""
    if not landmarks or len(landmarks) < 21:
        return FingerState()

    wrist = landmarks[0]
    palm = hand_scale(landmarks)

    def _is_extended(tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        mcp = landmarks[mcp_idx]
        dist_tip = _dist(tip, wrist)
        dist_pip = _dist(pip, wrist)
        # Distance rule (works when the finger points up)
        if dist_tip > dist_pip * 1.12 and (tip.y < pip.y or dist_tip > dist_pip * 1.25):
            return True
        # Straight finger in any direction (tilted hand, short pinky): small bend at the PIP joint,
        # tip beyond the PIP and the finger has a real length in the image.
        return (
            _bend_deg(mcp, pip, tip) < 45
            and dist_tip > dist_pip * 1.04
            and _dist(tip, mcp) > 0.45 * palm
        )

    index_ext = _is_extended(8, 6, 5)
    middle_ext = _is_extended(12, 10, 9)
    ring_ext = _is_extended(16, 14, 13)
    pinky_ext = _is_extended(20, 18, 17)

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    index_mcp = landmarks[5]

    # Scale / rotation invariant thumb test (the old absolute 0.09 failed for a hand far from the camera,
    # turning an open palm into 4 fingers):
    # - the tip is beyond the thumb MCP (seen from the wrist),
    # - the tip has not crossed the palm towards the pinky (a thumb folded for "4 fingers" or wrapped
    #   around a fist lies between the index and pinky knuckles),
    # - and the thumb is either straight or clearly away from the index knuckle.
    beyond_mcp = _dist(thumb_tip, wrist) > _dist(thumb_mcp, wrist) * 1.10
    across = _across_palm(thumb_tip, index_mcp, landmarks[17])
    straight = _bend_deg(thumb_mcp, thumb_ip, thumb_tip) < 40
    away_from_index = _dist(thumb_tip, index_mcp) > 0.35 * palm
    thumb_ext = beyond_mcp and across < 0.2 and (straight or away_from_index)

    return FingerState(
        thumb=thumb_ext,
        index=index_ext,
        middle=middle_ext,
        ring=ring_ext,
        pinky=pinky_ext,
    )


def classify_static_hand_gesture(
    landmarks: list[Any],
    canned_name: str | None = None,
    canned_score: float = 0.0,
    is_right_hand: bool = True,
) -> tuple[str, float]:
    """Classify gesture using landmark geometry and MediaPipe canned recognizer fallback."""
    if not landmarks or len(landmarks) < 21:
        return "UNKNOWN", 0.0

    state = extract_finger_states(landmarks, is_right_hand=is_right_hand)
    num_extended = state.count

    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]
    index_tip = landmarks[8]

    palm = hand_scale(landmarks)
    # Thumb-index tip distance relative to the palm (scale invariant)
    thumb_index_dist = _dist(thumb_tip, index_tip) / palm

    # 1. OK_SIGN: Thumb and index touch (index curled into a ring), while middle and ring are extended
    if thumb_index_dist < 0.35 and state.middle and state.ring:
        return "OK_SIGN", 0.94

    # 2. PINCH: Thumb and index touch/pinch, while other fingers are folded or relaxed.
    # In a fist the thumb also rests next to the curled index, but the index tip is then tucked
    # against its own knuckle: a pinch keeps the index half open.
    index_reach = _dist(index_tip, landmarks[5]) / palm
    if thumb_index_dist < 0.30 and index_reach > 0.40 and not (state.middle and state.ring and state.pinky):
        return "PINCH", 0.92

    # 2b. SHAKA: Thumb and pinky extended, while index, middle, and ring are folded
    if state.thumb and state.pinky and not (state.index or state.middle or state.ring):
        return "SHAKA", 0.94

    palm_size = _dist(wrist, landmarks[9]) or 1e-6

    # 3. THUMBS_UP: Thumb extended upwards, others curled
    other_fingers_folded = not (state.index or state.middle or state.ring or state.pinky)
    if other_fingers_folded:
        # 3a. THUMB_LEFT / THUMB_RIGHT: thumb clearly horizontal and away from the fist.
        # Screen coordinates of the mirrored frame, so "left" is the user's perceived left.
        tdx = thumb_tip.x - thumb_mcp.x
        tdy = thumb_tip.y - thumb_mcp.y
        if (
            state.thumb
            and abs(tdx) > abs(tdy) * 1.3
            and abs(tdx) > 0.35 * palm_size
            and _dist(thumb_tip, landmarks[5]) > 0.7 * palm_size
        ):
            return ("THUMB_LEFT" if tdx < 0 else "THUMB_RIGHT"), 0.88
        # A thumb wrapped over the curled fingers (fist) lies across the knuckle line; a thumbs up/down
        # sticks out beside the index knuckle. Thresholds are relative to the hand size.
        thumb_out = _across_palm(thumb_tip, landmarks[5], landmarks[17]) < 0.1
        if (
            thumb_out
            and thumb_tip.y < thumb_mcp.y - 0.25 * palm_size
            and _dist(thumb_tip, wrist) > _dist(thumb_mcp, wrist)
        ):
            return "THUMBS_UP", 0.90
        # 4. THUMBS_DOWN: Thumb extended downwards, others curled
        if thumb_out and thumb_tip.y > thumb_mcp.y + 0.25 * palm_size:
            return "THUMBS_DOWN", 0.90
        return "FIST", 0.95

    # Canned FIST fallback
    if canned_name == "FIST" and canned_score >= 0.70 and num_extended <= 1:
        return "FIST", canned_score

    # 5. OPEN_PALM / FIVE_FINGERS
    if num_extended == 5:
        return "OPEN_PALM", 0.95
    if num_extended == 4 and state.index and state.middle and state.ring and state.pinky:
        return "FOUR_FINGERS", 0.90

    # 5b. ILOVEYOU: thumb + index + pinky (MediaPipe canned "ILoveYou")
    if state.thumb and state.index and state.pinky and not state.middle and not state.ring:
        return "ILOVEYOU", 0.90

    # 5c. ROCK: index + pinky, thumb folded (HaGRID "rock")
    if state.index and state.pinky and not state.middle and not state.ring and not state.thumb:
        return "ROCK", 0.90

    # 5d. FINGER_GUN / L-shape: thumb + index at a wide angle (HaGRID "thumb_index").
    # A relaxed POINTING often has the thumb slightly out, so require a clear L shape and
    # defer to MediaPipe's canned Pointing_Up when it is confident.
    if (
        state.thumb
        and state.index
        and not (state.middle or state.ring or state.pinky)
        and not (canned_name == "Pointing_Up" and canned_score >= 0.60)
        and _angle_deg(thumb_mcp, thumb_tip, landmarks[5], index_tip) >= 55
        and _dist(thumb_tip, landmarks[5]) > 0.8 * palm_size
    ):
        return "FINGER_GUN", 0.86

    # 5e. PINKY_UP: only the little finger (HaGRID "little_finger")
    if state.pinky and not (state.thumb or state.index or state.middle or state.ring):
        return "PINKY_UP", 0.88

    # 6. POINTING: Only index extended
    if state.index and not state.middle and not state.ring and not state.pinky:
        return "POINTING", 0.92

    # 7. TWO_FINGERS: Index and Middle extended
    if state.index and state.middle and not state.ring and not state.pinky:
        return "TWO_FINGERS", 0.92

    # 8. THREE_FINGERS: Index, Middle, Ring extended
    if state.index and state.middle and state.ring and not state.pinky:
        return "THREE_FINGERS", 0.90
    if num_extended == 3:
        return "THREE_FINGERS", 0.88

    # 9. ONE_FINGER: 1 finger extended
    if num_extended == 1:
        return "ONE_FINGER", 0.90

    # 10. Fallbacks to canned name
    if canned_name and canned_score >= 0.70:
        return canned_name, canned_score

    if num_extended == 0:
        return "FIST", 0.85

    return f"FINGERS_{num_extended}", 0.75
