"""Phòng con: nhận diện SÁCH / VỞ trước mặt con -> chỉ tính giờ học khi con đang ngồi với sách vở.

Dùng chung model RF-DETR nano với Camera TV (COCO, lớp "book" - gồm cả sách, vở, tập đang mở), chạy ở
luồng nền ~1 lần/giây. Một quyển sách / vở được coi là "trước mặt con" khi (``book_in_front``):
  1. nằm thấp hơn mặt (trên bàn học), không cao hơn cằm,
  2. lệch ngang so với mặt không quá ``book_max_dx_faces`` lần bề ngang mặt,
  3. không quá nhỏ so với mặt (sách trên giá phía sau trông nhỏ hơn nhiều): rộng >= ``book_min_width_faces`` lần mặt,
  4. có độ sâu (D455): không xa camera hơn mặt quá ``book_max_behind_m`` (sách trên giá sau lưng con -> loại).

Lúc viết bài tay / tay áo che mất sách thì model có thể bỏ sót vài lần -> vẫn giữ sách đã thấy thêm
``book_hold_seconds`` giây. Các phần tính toán là hàm thuần (có test); ``BookWatcher`` bọc model + luồng nền.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..tv.scene import TV_DETECTOR_MODEL, TvBox, TvDetector, region_depth

log = logging.getLogger("perception.study.scene")

BOOK_DETECTOR_MODEL = TV_DETECTOR_MODEL  # cùng 1 file model với Camera TV
COCO_BOOK = 84  # chỉ số lớp "book" trong đầu ra của RF-DETR (COCO 91 lớp)
BookBox = TvBox


@dataclass(frozen=True)
class StudySceneConfig:
    require_book: bool = True  # False = như cũ: chỉ cần thấy mặt con là tính giờ học
    book_detect_conf: float = 0.35  # vở mở / sách nằm trên bàn thường có điểm thấp hơn TV
    book_detect_interval: float = 1.0  # giây giữa 2 lần tìm sách vở
    book_hold_seconds: float = 10.0  # không thấy sách vở quá N giây -> coi như đã cất sách
    book_max_dx_faces: float = 3.0
    book_max_below_faces: float = 7.0  # mép trên quyển sách thấp hơn mặt tối đa N lần chiều cao mặt
    book_min_width_faces: float = 0.6
    book_max_behind_m: float = 0.4

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "StudySceneConfig":
        cfg = cfg or {}
        kwargs: dict[str, Any] = {}
        for name, f in cls.__dataclass_fields__.items():
            value = cfg.get(name)
            if value is None:
                continue
            if isinstance(f.default, bool):
                kwargs[name] = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            else:
                kwargs[name] = type(f.default)(value)
        return cls(**kwargs)


def book_in_front(cfg: StudySceneConfig, face_box: tuple[int, int, int, int], books: list[BookBox],
                  depth: np.ndarray | None = None) -> BookBox | None:
    """Quyển sách / vở trước mặt người có khuôn mặt ``face_box`` (x, y, w, h); None nếu không có."""
    x, y, w, h = face_box
    w, h = max(w, 1), max(h, 1)
    fcx = x + w / 2.0
    face_z = region_depth(depth, (x, y, x + w, y + h)) if depth is not None else None
    best: tuple[float, BookBox] | None = None
    for b in books:
        bcx, bcy = b.center
        if b.y2 <= y + h or bcy < y + h / 2.0:  # cao hơn cằm / tâm cao hơn giữa mặt: giá sách, tường
            continue
        if b.y1 > y + h + cfg.book_max_below_faces * h:  # quá xa phía dưới (dưới gầm bàn, sàn nhà)
            continue
        if abs(bcx - fcx) > cfg.book_max_dx_faces * w + b.width / 2.0:
            continue
        if b.width < cfg.book_min_width_faces * w:
            continue
        if face_z is not None:
            book_z = region_depth(depth, b.as_int())
            if book_z is not None and book_z > face_z + cfg.book_max_behind_m:
                continue
        dist = abs(bcx - fcx) / w + abs(bcy - (y + h)) / h
        if best is None or dist < best[0]:
            best = (dist, b)
    return best[1] if best else None


class BookHold:
    """Giữ các quyển sách đã thấy thêm ``hold_seconds`` khi model bỏ sót (tay che, cúi xuống viết)."""

    def __init__(self, hold_seconds: float = 10.0):
        self.hold_seconds = hold_seconds
        self.books: list[BookBox] = []
        self.last_seen = -1e9

    def update(self, books: list[BookBox], now: float) -> None:
        if books:
            self.books, self.last_seen = list(books), now

    def current(self, now: float) -> list[BookBox]:
        return self.books if now - self.last_seen <= self.hold_seconds else []


class BookWatcher:
    """Tìm sách vở ở luồng nền (~1 lần/giây trên khung mới nhất), không làm chậm nhận diện khuôn mặt."""

    def __init__(self, cfg: StudySceneConfig, detector: TvDetector | None):
        self.cfg = cfg
        self.detector = detector
        self.hold = BookHold(cfg.book_hold_seconds)
        self._lock = threading.Lock()
        self._busy = False
        self._last_submit = -1e9
        self.detect_ms = 0.0

    def _run(self, frame: np.ndarray, now: float) -> None:
        t0 = time.perf_counter()
        try:
            books = self.detector.detect(frame) if self.detector else []
        except Exception:  # noqa: BLE001 - không làm chết camera
            log.exception("Lỗi nhận diện sách vở")
            books = []
        self.detect_ms = (time.perf_counter() - t0) * 1000
        with self._lock:
            self.hold.update(books, now)
            self._busy = False

    def update(self, frame_bgr: np.ndarray, now: float) -> list[BookBox]:
        with self._lock:
            start = not self._busy and now - self._last_submit >= self.cfg.book_detect_interval
            if start:
                self._busy, self._last_submit = True, now
            books = self.hold.current(now)
        if start:
            threading.Thread(target=self._run, args=(frame_bgr.copy(), now), daemon=True).start()
        return books


def build_book_watcher(cfg: StudySceneConfig, model_path) -> BookWatcher | None:
    if not cfg.require_book:
        return None
    return BookWatcher(cfg, TvDetector(model_path, cfg.book_detect_conf, class_id=COCO_BOOK))
