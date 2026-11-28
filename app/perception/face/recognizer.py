"""Real-time face recognition from the door camera.

``RecognitionTracker`` holds the decision logic (pure, unit-tested):
- a person must be matched with an unlock-grade score on ``stable_frames`` consecutive frames
  before ``recognized`` fires (one noisy frame never opens the door), then a per-person cooldown;
- a face nobody matches, seen for ``unknown_report_frames`` frames, fires ``unknown`` (throttled):
  hook for future "stranger in the house" alerts.

``run_face_loop`` reads the camera, runs YuNet + SFace on every frame, feeds the tracker,
calls the gallery self-learning and draws the overlay (press q to quit).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .engine import FaceEngine
from .gallery import FaceGallery, FaceMatch

log = logging.getLogger("perception.face.recognizer")


@dataclass(frozen=True)
class TrackerConfig:
    unlock_threshold: float = 0.48
    stable_frames: int = 5
    unlock_cooldown_seconds: float = 15.0
    unknown_report_frames: int = 25
    unknown_cooldown_seconds: float = 60.0
    min_face_size: int = 60


@dataclass
class TrackerEvents:
    recognized: list[tuple[str, float]] = field(default_factory=list)  # (profile_id, score)
    unknown: float | None = None  # best score of the stranger


class RecognitionTracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self._streak: dict[str, int] = {}
        self._best: dict[str, float] = {}
        self._last_fired: dict[str, float] = {}
        self._unknown_streak = 0
        self._last_unknown = -1e9

    def streak_of(self, profile_id: str) -> int:
        return self._streak.get(profile_id, 0)

    def update(self, matches: list[tuple[FaceMatch, int]], now: float | None = None) -> TrackerEvents:
        """matches = (match, face size in px) of every face of the frame."""
        now = time.monotonic() if now is None else now
        events = TrackerEvents()
        strong: dict[str, float] = {}
        stranger_score: float | None = None
        for match, size in matches:
            if size < self.cfg.min_face_size:
                continue
            if match.profile_id and match.score >= max(self.cfg.unlock_threshold, match.threshold):
                strong[match.profile_id] = max(strong.get(match.profile_id, 0.0), match.score)
            elif match.profile_id is None:
                stranger_score = max(stranger_score or 0.0, match.score)

        for pid in list(self._streak):
            if pid not in strong:
                self._streak.pop(pid, None)
                self._best.pop(pid, None)
        for pid, score in strong.items():
            self._streak[pid] = self._streak.get(pid, 0) + 1
            self._best[pid] = max(self._best.get(pid, 0.0), score)
            if self._streak[pid] == self.cfg.stable_frames:
                if now - self._last_fired.get(pid, -1e9) >= self.cfg.unlock_cooldown_seconds:
                    self._last_fired[pid] = now
                    events.recognized.append((pid, self._best[pid]))

        if stranger_score is not None and not strong:
            self._unknown_streak += 1
            if (self._unknown_streak >= self.cfg.unknown_report_frames
                    and now - self._last_unknown >= self.cfg.unknown_cooldown_seconds):
                self._last_unknown = now
                self._unknown_streak = 0
                events.unknown = stranger_score
        else:
            self._unknown_streak = 0
        return events


def _put_text(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.6) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _ascii(text: str) -> str:
    """OpenCV Hershey fonts cannot draw Vietnamese accents: strip them for the overlay."""
    import unicodedata

    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def run_face_loop(
    camera_index: int,
    engine: FaceEngine,
    gallery: FaceGallery,
    tracker: RecognitionTracker,
    on_recognized: Callable[[str, float], None],
    on_unknown: Callable[[float], None] | None = None,
    self_learning: bool = True,
    status_provider: Callable[[], list[str]] | None = None,
    feedback_provider: Callable[[], tuple[str, tuple[int, int, int]] | None] | None = None,
    window_title: str = "SYNA Face AI - Cua chinh (q de thoat)",
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index} (check FACE_CAMERA_INDEX / CAMERA_INDEX)")
    log.info("Face AI camera opened (index=%s), %d people known", camera_index, len(gallery))
    fps_t0, fps_frames, fps = time.monotonic(), 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.warning("Camera frame read failed")
                break
            frame = cv2.flip(frame, 1)
            view = frame.copy()
            matches: list[tuple[FaceMatch, int]] = []
            for face in engine.detect(frame)[:3]:
                obs = engine.observe(frame, face)
                match = gallery.identify(obs.embedding)
                matches.append((match, face.size))
                if self_learning and match.profile_id:
                    gallery.learn(match.profile_id, obs.embedding, match)

                x, y, w, h = face.box
                known = match.profile_id is not None
                unlock_grade = known and match.score >= max(tracker.cfg.unlock_threshold, match.threshold)
                color = (0, 200, 0) if unlock_grade else (0, 200, 255) if known else (0, 0, 255)
                cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
                label = f"{_ascii(match.name)} {match.score:.2f}" if known else f"Nguoi la {match.score:.2f}"
                if known:
                    label += f" [{tracker.streak_of(match.profile_id)}/{tracker.cfg.stable_frames}]"
                _put_text(view, label, (x, max(18, y - 8)), color)

            events = tracker.update(matches)
            for pid, score in events.recognized:
                on_recognized(pid, score)
            if events.unknown is not None and on_unknown:
                on_unknown(events.unknown)

            fps_frames += 1
            if time.monotonic() - fps_t0 >= 1.0:
                fps = fps_frames / (time.monotonic() - fps_t0)
                fps_t0, fps_frames = time.monotonic(), 0
            lines = [f"Face AI | {len(gallery)} nguoi da hoc | {fps:.0f} FPS"]
            if status_provider:
                lines.extend(status_provider())
            for i, line in enumerate(lines):
                _put_text(view, _ascii(line), (10, 24 + 22 * i), (255, 255, 255), 0.55)
            feedback = feedback_provider() if feedback_provider else None
            if feedback:
                _put_text(view, _ascii(feedback[0]), (10, view.shape[0] - 16), feedback[1], 0.7)

            cv2.imshow(window_title, view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
