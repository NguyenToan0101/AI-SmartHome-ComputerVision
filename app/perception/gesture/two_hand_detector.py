"""Two-hand gesture detection from a pair of MediaPipe hand landmark sets.

- HAND_HEART (static, HaGRID "hand_heart"): both thumb tips touch and both index tips touch,
  index tips above thumb tips.
- HANDS_APART / HANDS_TOGETHER (dynamic, Jester "zooming in/out with full hand" style):
  both wrists move horizontally in OPPOSITE directions within a short window. Requiring
  opposite motion prevents a one-hand swipe from being read as a two-hand gesture.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from typing import Any


def _dist(p1: Any, p2: Any) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


@dataclass
class _WristSample:
    left_x: float
    right_x: float
    timestamp_ms: int


class TwoHandGestureDetector:
    def __init__(
        self,
        min_hand_travel: float = 0.06,
        min_gap_change: float = 0.15,
        min_duration_ms: int = 150,
        max_duration_ms: int = 1000,
    ):
        self._min_hand_travel = min_hand_travel
        self._min_gap_change = min_gap_change
        self._min_duration_ms = min_duration_ms
        self._max_duration_ms = max_duration_ms
        self._history: collections.deque[_WristSample] = collections.deque(maxlen=40)

    def reset(self) -> None:
        self._history.clear()

    def update(self, left_lms: Any | None, right_lms: Any | None, timestamp_ms: int) -> tuple[str | None, float]:
        """Feed both hands (left = lower screen x). Returns (gesture, confidence)."""
        if not left_lms or not right_lms or len(left_lms) < 21 or len(right_lms) < 21:
            self._history.clear()
            return None, 0.0

        heart = self._detect_heart(left_lms, right_lms)
        if heart:
            self._history.clear()
            return heart, 0.88

        self._history.append(_WristSample(left_lms[0].x, right_lms[0].x, timestamp_ms))
        motion = self._detect_apart_together()
        if motion:
            self._history.clear()
            return motion, 0.85
        return None, 0.0

    @staticmethod
    def _detect_heart(left: Any, right: Any) -> str | None:
        palm = (_dist(left[0], left[9]) + _dist(right[0], right[9])) / 2.0 or 1e-6
        thumbs_touch = _dist(left[4], right[4]) < 0.45 * palm
        index_touch = _dist(left[8], right[8]) < 0.45 * palm
        # Heart opening: index tips on top, thumb tips at the bottom, with a gap between them
        index_y = (left[8].y + right[8].y) / 2.0
        thumb_y = (left[4].y + right[4].y) / 2.0
        if thumbs_touch and index_touch and thumb_y - index_y > 0.5 * palm:
            return "HAND_HEART"
        return None

    def _detect_apart_together(self) -> str | None:
        if len(self._history) < 4:
            return None
        last = self._history[-1]
        for first in self._history:
            dt = last.timestamp_ms - first.timestamp_ms
            if dt > self._max_duration_ms:
                continue
            if dt < self._min_duration_ms:
                break
            d_left = last.left_x - first.left_x
            d_right = last.right_x - first.right_x
            gap_change = (last.right_x - last.left_x) - (first.right_x - first.left_x)
            if abs(gap_change) < self._min_gap_change:
                continue
            if d_left <= -self._min_hand_travel and d_right >= self._min_hand_travel:
                return "HANDS_APART"
            if d_left >= self._min_hand_travel and d_right <= -self._min_hand_travel:
                return "HANDS_TOGETHER"
        return None
