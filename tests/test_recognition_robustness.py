"""Robustness of finger counting (5 vs 4 fingers at any distance / angle), hand assignment and swipes."""

from __future__ import annotations

import itertools
import random
from types import SimpleNamespace

import pytest

from app.perception.gesture import debounce as debounce_mod
from app.perception.gesture.debounce import GestureDebouncer, MajorityFilter
from app.perception.gesture.dynamic_detector import DynamicGestureDetector, count_reversals
from app.perception.gesture.hand_features import classify_static_hand_gesture
from app.perception.gesture.recognizer import HandObservation, UnifiedGesturePipeline, assign_hands

from hand_model import make_hand

ALIASES = {"FINGERS_4": "FOUR_FINGERS", "FINGERS_3": "THREE_FINGERS", "ONE_FINGER": "POINTING"}
POSES = list(itertools.product((0.05, 0.08, 0.12, 0.2), (-35, 0, 35), (-30, 0, 30), (False, True)))


def classify(**kw) -> str:
    left = kw.get("left", False)
    name, _ = classify_static_hand_gesture(make_hand(**kw), is_right_hand=not left)
    return ALIASES.get(name, name)


# ---------------------------------------------------------------- finger counting
@pytest.mark.parametrize("fingers,thumb,expected", [
    ("11111", None, "OPEN_PALM"),
    ("11111", "adducted", "OPEN_PALM"),  # thumb relaxed along the index still counts
    ("01111", None, "FOUR_FINGERS"),  # thumb folded across the palm
    ("01110", None, "THREE_FINGERS"),
    ("01100", None, "TWO_FINGERS"),
    ("01000", None, "POINTING"),
    ("00000", "tucked", "FIST"),
])
def test_finger_count_at_any_distance_and_angle(fingers, thumb, expected):
    wrong = [
        (scale, roll, pitch, "L" if left else "R", got)
        for scale, roll, pitch, left in POSES
        if (got := classify(fingers=fingers, thumb=thumb, scale=scale, roll_deg=roll, pitch_deg=pitch, left=left))
        != expected
    ]
    assert wrong == [], f"{expected}: {len(wrong)}/{len(POSES)} wrong, e.g. {wrong[:3]}"


def test_far_open_palm_is_not_ok_sign_or_four_fingers():
    # The old absolute thresholds read a far open palm (palm 0.05 of the image) as OK_SIGN / 4 fingers
    assert classify(fingers="11111", scale=0.05) == "OPEN_PALM"
    assert classify(fingers="11111", scale=0.05, left=True) == "OPEN_PALM"


# ---------------------------------------------------------------- hand assignment
def _obs(x: float, label: str | None = None, score: float = 0.95) -> HandObservation:
    return HandObservation(make_hand(cx=x), label=label, label_score=score if label else 0.0)


def test_right_hand_left_of_center_stays_right_with_mediapipe_label():
    left, right = assign_hands([_obs(0.25, "Right")])
    assert left is None and right is not None


def test_position_fallback_without_label():
    assert assign_hands([_obs(0.25)])[0] is not None  # left side -> left hand
    assert assign_hands([_obs(0.75)])[1] is not None


def test_two_hands_by_label_then_by_position():
    a, b = _obs(0.7, "Left"), _obs(0.3, "Right")  # crossed hands keep their labels
    assert assign_hands([a, b]) == (a, b)
    c, d = _obs(0.7, "Right"), _obs(0.3, "Right")  # inconsistent labels -> screen order
    assert assign_hands([c, d]) == (d, c)


# ---------------------------------------------------------------- swipe through the real pipeline
def _pipeline() -> UnifiedGesturePipeline:
    pipe = UnifiedGesturePipeline.__new__(UnifiedGesturePipeline)
    pipe._min_confidence = 0.6
    pipe._handedness = "mediapipe"
    pipe._dynamic_detector = DynamicGestureDetector()
    from app.perception.gesture.two_hand_detector import TwoHandGestureDetector

    pipe._two_hand_detector = TwoHandGestureDetector()
    return pipe


def _result(hands: list[tuple[list, str]]):
    return SimpleNamespace(
        hand_landmarks=[h for h, _ in hands],
        gestures=[[] for _ in hands],
        handedness=[[SimpleNamespace(category_name=label, score=0.95)] for _, label in hands],
    )


def _run(pipe, frames, monkeypatch):
    """frames: list of MediaPipe-like results (None = hand lost). Returns (fired names, left gestures)."""
    import numpy as np

    from app.perception.gesture import recognizer as rec

    fired, lefts = [], []
    queue = iter(frames)
    pipe._hand_recognizer = SimpleNamespace(recognize_for_video=lambda *_: next(queue))
    monkeypatch.setattr(rec.cv2, "cvtColor", lambda img, _: img)
    monkeypatch.setattr(rec.mp, "Image", lambda **_: None)
    for i in range(len(frames)):
        candidate, meta = pipe.process_frame(np.zeros((4, 4, 3), dtype=np.uint8), i * 33)
        if candidate and candidate.gesture.startswith("SWIPE"):
            fired.append(candidate.gesture)
        lefts.append(meta["two_hand_frame"].left_hand_gesture)
    return fired, lefts


def _swipe_frames(x0: float, x1: float, n: int, seed: int = 1, drop: tuple[int, ...] = ()) -> list:
    rnd = random.Random(seed)
    frames = []
    # hand comes in and settles (small adjustments), then a fast swipe
    for i in range(15):
        frames.append(_result([(make_hand(cx=x0 + rnd.uniform(-0.012, 0.012), cy=0.6), "Right")]))
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        frames.append(None if i in drop else _result([(make_hand(cx=x, cy=0.6 + rnd.uniform(-0.01, 0.01)), "Right")]))
    for i in range(5):
        frames.append(_result([(make_hand(cx=x1, cy=0.6), "Right")]))
    return [f if f is not None else SimpleNamespace(hand_landmarks=[], gestures=[], handedness=[]) for f in frames]


def test_swap_handedness_maps_mediapipe_label_to_user_hand(monkeypatch):
    # MediaPipe Tasks says "Left" for the user's right hand on the mirrored frame
    pipe = _pipeline()
    pipe._swap_handedness = True
    import numpy as np

    from app.perception.gesture import recognizer as rec

    # Hand on the LEFT side of the image, so the position fallback would say "left": only the label decides
    result = _result([(make_hand(cx=0.3, cy=0.6), "Left")])
    pipe._hand_recognizer = SimpleNamespace(recognize_for_video=lambda *_: result)
    monkeypatch.setattr(rec.cv2, "cvtColor", lambda img, _: img)
    monkeypatch.setattr(rec.mp, "Image", lambda **_: None)
    _, meta = pipe.process_frame(np.zeros((4, 4, 3), dtype=np.uint8), 0)
    assert meta["right_hand_landmarks"] is not None
    assert meta["left_hand_landmarks"] is None


@pytest.mark.parametrize("seed", range(5))
def test_right_hand_swipe_left_across_the_center(seed, monkeypatch):
    # From the right side to the left side of the image: the old position rule turned the right hand
    # into the "left hand" half way, wiping the swipe and selecting a device with the left hand.
    fired, lefts = _run(_pipeline(), _swipe_frames(0.78, 0.25, 10, seed=seed, drop=(5, 6)), monkeypatch)
    assert fired == ["SWIPE_LEFT"]
    assert set(lefts) == {None}


@pytest.mark.parametrize("seed", range(5))
def test_right_hand_swipe_right(seed, monkeypatch):
    fired, _ = _run(_pipeline(), _swipe_frames(0.30, 0.80, 10, seed=seed, drop=(4,)), monkeypatch)
    assert fired == ["SWIPE_RIGHT"]


def test_return_stroke_is_not_a_swipe_back(monkeypatch):
    frames = _swipe_frames(0.30, 0.80, 10)
    # bring the hand back quickly right after the swipe
    for i in range(1, 11):
        frames.append(_result([(make_hand(cx=0.80 - 0.05 * i, cy=0.6), "Right")]))
    fired, _ = _run(_pipeline(), frames, monkeypatch)
    assert fired == ["SWIPE_RIGHT"]


def test_wave_needs_real_swings():
    assert count_reversals([0.5, 0.51, 0.5, 0.51, 0.5, 0.51], 0.04) == 0  # jitter
    assert count_reversals([0.4, 0.6, 0.4, 0.6], 0.04) == 2


# ---------------------------------------------------------------- debouncing / smoothing
class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(debounce_mod.time, "monotonic", c)
    return c


def test_flicker_does_not_restart_the_count(clock):
    d = GestureDebouncer(stable_frames=5, cooldown_seconds=2.0)
    seq = ["OPEN_PALM", "OPEN_PALM", "FOUR_FINGERS", "OPEN_PALM", "OPEN_PALM", "OPEN_PALM"]
    assert [d.update(g) for g in seq][-1] == "OPEN_PALM"


def test_swipes_can_follow_each_other_but_open_palm_after_a_swipe_waits(clock):
    d = GestureDebouncer(stable_frames=3, cooldown_seconds=2.0, dynamic_cooldown_seconds=0.8)
    assert d.update("SWIPE_RIGHT") == "SWIPE_RIGHT"
    clock.t += 0.5
    assert d.update("SWIPE_RIGHT") is None  # within the swipe cooldown
    clock.t += 0.4
    assert d.update("SWIPE_RIGHT") == "SWIPE_RIGHT"  # 0.9 s later: next light
    # The open palm that ends the swipe does not turn the light on
    assert [d.update("OPEN_PALM") for _ in range(5)] == [None] * 5
    clock.t += 2.1
    assert [d.update("OPEN_PALM") for _ in range(3)][-1] == "OPEN_PALM"
    # A swipe shortly after a static command is accepted
    clock.t += 0.6
    assert d.update("SWIPE_LEFT") == "SWIPE_LEFT"


def test_majority_filter_ignores_single_misreads():
    f = MajorityFilter(window=7, min_votes=5)
    out = [f.update(g) for g in ["OPEN_PALM"] * 5 + ["FOUR_FINGERS"] + ["OPEN_PALM"] * 2]
    assert out[:4] == [None] * 4
    assert out[4:] == ["OPEN_PALM"] * 4
    out = [f.update(None) for _ in range(3)]
    assert out[-1] is None  # hand gone -> no selection


def test_consecutive_swipes_to_cycle_lights(monkeypatch):
    frames = _swipe_frames(0.30, 0.80, 10)
    for i in range(1, 21):  # slow return to the start (not a swipe)
        frames.append(_result([(make_hand(cx=0.80 - 0.025 * i, cy=0.6), "Right")]))
    for i in range(1, 11):  # second swipe right
        frames.append(_result([(make_hand(cx=0.30 + 0.05 * i, cy=0.6), "Right")]))
    fired, _ = _run(_pipeline(), frames, monkeypatch)
    assert fired == ["SWIPE_RIGHT", "SWIPE_RIGHT"]
