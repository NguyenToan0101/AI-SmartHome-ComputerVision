"""Dynamic Gesture Detection using temporal landmark trajectory and depth scale.

Recognizes motion patterns across sliding temporal buffers:
- SWIPE_LEFT / SWIPE_RIGHT: Fast horizontal hand movement.
- MOVE_UP / MOVE_DOWN: Fast vertical hand movement.
- WAVE / DOUBLE_WAVE: Periodic lateral oscillation.
- PUSH_FORWARD / PULL_BACK: Hand scaling towards/away from camera.
- CIRCLE_CW / CIRCLE_CCW: Clockwise and counter-clockwise circular motion.
- DRAW_LINE_UP_DOWN: Hand drawing a vertical line.
- DRAW_LINE_LEFT_RIGHT: Hand drawing a horizontal line.
"""

from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass
from typing import Any


def count_reversals(xs: list[float], min_swing: float) -> int:
    """Direction reversals of a 1-D trajectory, ignoring back-and-forth jitter smaller than `min_swing`."""
    if len(xs) < 2:
        return 0
    direction, start, extreme, reversals = 0, xs[0], xs[0], 0
    for x in xs[1:]:
        if direction == 0:
            if abs(x - start) >= min_swing:
                direction, extreme = (1 if x > start else -1), x
        elif direction > 0:
            if x > extreme:
                extreme = x
            elif extreme - x >= min_swing:
                reversals, direction, extreme = reversals + 1, -1, x
        else:
            if x < extreme:
                extreme = x
            elif x - extreme >= min_swing:
                reversals, direction, extreme = reversals + 1, 1, x
    return reversals


@dataclass
class PointSample:
    x: float
    y: float
    scale: float
    timestamp_ms: int


# A wave stroke must move at least this much (normalized width) before turning back
WAVE_MIN_SWING = 0.04


class DynamicGestureDetector:
    def __init__(
        self,
        buffer_size: int = 50,
        min_swipe_distance: float = 0.14,
        min_vertical_distance: float = 0.14,
        max_duration_ms: int = 1200,
        min_duration_ms: int = 150,
        min_wave_cycles: int = 2,
        max_swipe_duration_ms: int = 650,
    ):
        self._buffer_size = buffer_size
        self._min_swipe_distance = min_swipe_distance
        self._min_vertical_distance = min_vertical_distance
        self._max_duration_ms = max_duration_ms
        self._min_duration_ms = min_duration_ms
        self._max_swipe_duration_ms = max_swipe_duration_ms
        self._min_wave_cycles = min_wave_cycles
        self._history: collections.deque[PointSample] = collections.deque(maxlen=buffer_size)
        # Last swipe (direction, time): the hand coming back after a swipe is not a swipe the other way
        self._last_swipe: tuple[int, int] | None = None
        self._return_window_ms = 900
        # The rest of a stroke that already fired is not a second swipe
        self._same_direction_ms = 450
        # Only the recent past decides whether a stroke is part of a wave
        self._context_ms = 600

    def is_hand_moving_fast(self, speed_threshold: float = 0.26) -> bool:
        """Check if hand is moving rapidly across recent frames (prevents false static gestures during dynamic motion)."""
        if len(self._history) < 3:
            return False
        p_start = self._history[-3]
        p_end = self._history[-1]
        dt = (p_end.timestamp_ms - p_start.timestamp_ms) / 1000.0
        if dt <= 0.015:
            return False
        speed = math.hypot(p_end.x - p_start.x, p_end.y - p_start.y) / dt
        return speed >= speed_threshold

    def reset(self) -> None:
        """Clear temporal history (e.g. after loss of tracking or gesture fire)."""
        self._history.clear()

    def update(self, hand_landmarks: list[Any] | None, timestamp_ms: int) -> tuple[str | None, float]:
        """Feed normalized hand landmarks for the current frame."""
        if not hand_landmarks or len(hand_landmarks) < 10:
            if self._history and (timestamp_ms - self._history[-1].timestamp_ms > 350):
                self._history.clear()
            return None, 0.0

        wrist = hand_landmarks[0]
        palm = hand_landmarks[9]
        # Use weighted blend of index tip (landmarks[8]) and palm center for rich, agile trajectory
        index_tip = hand_landmarks[8] if len(hand_landmarks) > 8 else palm
        sample_x = index_tip.x * 0.70 + palm.x * 0.30
        sample_y = index_tip.y * 0.70 + palm.y * 0.30
        scale = math.hypot(wrist.x - palm.x, wrist.y - palm.y)

        self._history.append(
            PointSample(x=sample_x, y=sample_y, scale=scale, timestamp_ms=timestamp_ms)
        )

        if len(self._history) < 6:
            return None, 0.0

        # 1. Check for CIRCLE_CW / CIRCLE_CCW (Winding trajectory around centroid)
        circle_result, circle_conf = self._detect_circle()
        if circle_result:
            self._history.clear()
            return circle_result, circle_conf

        # 2. Check for WAVE / DOUBLE_WAVE (Multi-stroke oscillation prioritized before single-stroke swipe)
        wave_result, wave_conf = self._detect_wave()
        if wave_result:
            self._history.clear()
            return wave_result, wave_conf

        # 3. Check for SWIPE_LEFT / SWIPE_RIGHT (Unidirectional fast horizontal stroke)
        swipe_result, swipe_conf = self._detect_swipe()
        if swipe_result:
            self._history.clear()
            return swipe_result, swipe_conf

        # 4. Check for PUSH_FORWARD / PULL_BACK
        push_result, push_conf = self._detect_push_pull()
        if push_result:
            self._history.clear()
            return push_result, push_conf

        # 5. Check for MOVE_UP / MOVE_DOWN
        vertical_result, vert_conf = self._detect_vertical()
        if vertical_result:
            self._history.clear()
            return vertical_result, vert_conf

        return None, 0.0

    def _detect_circle(self) -> tuple[str | None, float]:
        """Detect circular hand trajectory (CIRCLE_CW / CIRCLE_CCW)."""
        if len(self._history) < 10:
            return None, 0.0

        points = list(self._history)
        n = len(points)
        candidate_sizes = [k for k in (12, 16, 20, 26, 34, 44, n) if 10 <= k <= n]
        if n not in candidate_sizes:
            candidate_sizes.append(n)

        # Check candidate sliding windows backwards from recent points
        for k in candidate_sizes:
            sub = points[-k:]
            dt = sub[-1].timestamp_ms - sub[0].timestamp_ms
            if dt < 220 or dt > 2200:
                continue

            xs = [p.x for p in sub]
            ys = [p.y for p in sub]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)

            if w < 0.05 or h < 0.05:
                continue

            aspect = w / h if h > 0 else 0.0
            if aspect < 0.30 or aspect > 3.2:
                continue

            # Centroid using bounding box center (resilient to pauses/offset starts)
            cx = (min(xs) + max(xs)) / 2.0
            cy = (min(ys) + max(ys)) / 2.0

            total_angle = 0.0
            prev_angle = None
            for p in sub:
                dx = p.x - cx
                dy = p.y - cy
                if math.hypot(dx, dy) < 0.012:
                    continue
                angle = math.atan2(dy, dx)
                if prev_angle is not None:
                    diff = angle - prev_angle
                    while diff > math.pi:
                        diff -= 2 * math.pi
                    while diff < -math.pi:
                        diff += 2 * math.pi
                    total_angle += diff
                prev_angle = angle

            if abs(total_angle) >= 1.25 * math.pi:
                conf = min(0.95, 0.70 + (abs(total_angle) / (2 * math.pi)) * 0.25)
                if total_angle > 0:
                    return "CIRCLE_CW", conf
                else:
                    return "CIRCLE_CCW", conf

        return None, 0.0

    def _detect_wave(self) -> tuple[str | None, float]:
        """Detect side-to-side waving motion (direction reversals in x)."""
        if len(self._history) < 6:
            return None, 0.0

        points = list(self._history)
        dt = points[-1].timestamp_ms - points[0].timestamp_ms
        if dt < 200 or dt > 1800:
            return None, 0.0

        # Real swings only: jitter of the hand (or a small adjustment before a swipe) is not a wave
        xs = [p.x for p in points]
        direction_changes = count_reversals(xs, WAVE_MIN_SWING)

        amplitude = max(xs) - min(xs)

        if amplitude >= 0.07:
            if direction_changes >= 4:
                return "DOUBLE_WAVE", min(0.95, 0.75 + (direction_changes * 0.04))
            elif direction_changes >= getattr(self, "_min_wave_cycles", 2):
                return "WAVE", min(0.90, 0.70 + (direction_changes * 0.05))

        return None, 0.0

    def _detect_vertical(self) -> tuple[str | None, float]:
        """Detect rapid vertical movement (MOVE_UP / MOVE_DOWN)."""
        if len(self._history) < 6:
            return None, 0.0

        points = list(self._history)
        first = points[0]
        last = points[-1]
        dt = last.timestamp_ms - first.timestamp_ms

        if dt < self._min_duration_ms or dt > self._max_duration_ms:
            return None, 0.0

        xs = [p.x for p in points]
        max_width = max(xs) - min(xs)
        # In a purely vertical motion, horizontal spread must be small
        if max_width > 0.08:
            return None, 0.0

        dy = last.y - first.y
        dx = last.x - first.x

        if abs(dy) < self._min_vertical_distance or abs(dx) > abs(dy) * 0.75:
            return None, 0.0

        in_dir = 0
        total_steps = len(points) - 1
        for i in range(total_steps):
            step_dy = points[i + 1].y - points[i].y
            if (dy > 0 and step_dy > -0.012) or (dy < 0 and step_dy < 0.012):
                in_dir += 1

        consistency = in_dir / total_steps if total_steps > 0 else 0.0
        if consistency < 0.60:
            return None, 0.0

        confidence = min(0.95, 0.68 + (abs(dy) / (self._min_vertical_distance * 2.0)) * 0.28)

        if dy < 0:
            return "MOVE_UP", confidence
        else:
            return "MOVE_DOWN", confidence

    def _detect_push_pull(self) -> tuple[str | None, float]:
        """Detect hand pushing towards camera or pulling back."""
        if len(self._history) < 6:
            return None, 0.0

        points = list(self._history)
        first = points[0]
        last = points[-1]
        dt = last.timestamp_ms - first.timestamp_ms

        if dt < 180 or dt > 800:
            return None, 0.0

        if first.scale <= 0.01 or last.scale <= 0.01:
            return None, 0.0

        ratio = last.scale / first.scale
        dx = abs(last.x - first.x)
        dy = abs(last.y - first.y)

        if dx > 0.15 or dy > 0.15:
            return None, 0.0

        if ratio >= 1.28:
            conf = min(0.92, 0.70 + (ratio - 1.28) * 0.5)
            return "PUSH_FORWARD", conf
        elif ratio <= 0.75:
            conf = min(0.92, 0.70 + (0.75 - ratio) * 0.5)
            return "PULL_BACK", conf

        return None, 0.0

    def _detect_swipe(self) -> tuple[str | None, float]:
        """Detect rapid horizontal swipe movement (SWIPE_LEFT / SWIPE_RIGHT)."""
        if len(self._history) < 5:
            return None, 0.0

        points = list(self._history)
        n = len(points)
        max_swipe_duration = getattr(self, "_max_swipe_duration_ms", 650)
        min_duration = self._min_duration_ms

        best_gesture = None
        best_conf = 0.0

        # If the hand is oscillating back and forth (>= 2 direction changes), it is a wave, not a swipe.
        # Only the recent past counts: earlier small adjustments of the hand used to block every swipe.
        now_ms = points[-1].timestamp_ms
        recent = [p for p in points if now_ms - p.timestamp_ms <= max_swipe_duration + self._context_ms]
        if count_reversals([p.x for p in recent], WAVE_MIN_SWING) >= 2:
            return None, 0.0

        # Test sliding sub-windows of recent history ending at the latest frame
        for k in range(5, n + 1):
            sub = points[-k:]
            first = sub[0]
            last = sub[-1]
            dt = last.timestamp_ms - first.timestamp_ms

            if dt < min_duration or dt > max_swipe_duration:
                continue

            dx = last.x - first.x
            dy = last.y - first.y

            if abs(dx) < self._min_swipe_distance:
                continue

            # A significant movement in the OPPOSITE direction just before this stroke means it is the second
            # half of a wave. (Moving the hand into position, or a wind-up, no longer blocks the swipe.)
            pre_points = [p for p in points[:-k + 1] if first.timestamp_ms - p.timestamp_ms <= self._context_ms]
            if len(pre_points) >= 2:
                start_x = pre_points[-1].x  # == first.x
                if dx < 0:  # swipe left: how far the hand had just moved right
                    opposite = start_x - min(p.x for p in pre_points)
                else:  # swipe right: how far the hand had just moved left
                    opposite = max(p.x for p in pre_points) - start_x
                if opposite >= 0.07:
                    continue

            # The end of a stroke that already fired, or the return stroke right after it, is not a new swipe:
            # a new stroke must START long enough after the previous swipe fired.
            direction = 1 if dx > 0 else -1
            if self._last_swipe:
                since = first.timestamp_ms - self._last_swipe[1]
                window = self._same_direction_ms if direction == self._last_swipe[0] else self._return_window_ms
                if since < window:
                    continue

            # Velocity check: horizontal speed must be decisive (>= 0.26 screen widths / sec)
            # Prevents slow hand drift or resting palm movements
            speed = abs(dx) / (dt / 1000.0)
            if speed < 0.26:
                continue

            # In natural human swiping, horizontal movement strongly dominates vertical movement
            if abs(dx) < abs(dy) * 1.20:
                continue

            ys = [p.y for p in sub]
            max_height = max(ys) - min(ys)
            # Allow natural arm arc while rejecting vertical/diagonal sweeps
            if max_height > 0.22:
                continue

            # Must be unidirectional (no waving back and forth)
            direction_changes = 0
            last_dir = 0
            for i in range(len(sub) - 1):
                dx_step = sub[i + 1].x - sub[i].x
                if abs(dx_step) >= 0.015:
                    curr_dir = 1 if dx_step > 0 else -1
                    if last_dir != 0 and curr_dir != last_dir:
                        direction_changes += 1
                    last_dir = curr_dir
            if direction_changes >= 2:
                continue

            # Direction consistency
            in_dir = 0
            total_steps = len(sub) - 1
            for i in range(total_steps):
                step_dx = sub[i + 1].x - sub[i].x
                if (dx > 0 and step_dx > -0.012) or (dx < 0 and step_dx < 0.012):
                    in_dir += 1
            consistency = in_dir / total_steps if total_steps > 0 else 0.0
            if consistency < 0.58:
                continue

            conf = min(0.95, 0.65 + (abs(dx) / (self._min_swipe_distance * 2.0)) * 0.30)
            gest = "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"
            if conf > best_conf:
                best_conf = conf
                best_gesture = gest

        if best_gesture:
            self._last_swipe = (1 if best_gesture == "SWIPE_RIGHT" else -1, points[-1].timestamp_ms)
            return best_gesture, best_conf

        return None, 0.0
