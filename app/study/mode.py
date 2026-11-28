"""Camera phòng con: nhận diện khuôn mặt + sách vở, đếm thời gian học.

    python -m app.main --mode study [--child "Bin"] [--camera auto|realsense|webcam]

Thời gian học = thời gian camera nhận ra khuôn mặt của con (đã qua chống giả mạo nếu dùng D455,
nên không thể để ảnh trước camera để "học hộ") VÀ thấy sách / vở trước mặt con (RF-DETR, lớp "book",
xem scene.py). Ngồi ở bàn mà không có sách vở (chơi điện thoại, ngồi không) -> không tính.
Tắt kiểm tra sách vở: ``home.study.require_book: false``.
Ghi vào data/study/study_log.json mỗi 5 giây.
Không có --child: đếm cho mọi người đã đăng ký khuôn mặt xuất hiện trước camera.
Phần quy đổi ra giờ chơi + tắt TV / máy tính nằm ở cửa sổ trung tâm (launcher, rewards.py).
"""

from __future__ import annotations

import logging
import time

import cv2

from ..config import PROJECT_ROOT, Settings
from ..perception.overlay import put_text
from .scene import BOOK_DETECTOR_MODEL, StudySceneConfig, book_in_front, build_book_watcher
from .tracker import StudyLog, StudyTracker, fmt_duration

log = logging.getLogger("perception.study")

STUDY_LOG = "data/study/study_log.json"
REWARDS = "data/study/rewards.json"

GREEN, GRAY = (0, 200, 0), (150, 150, 150)


def run_study(settings: Settings, child: str | None = None, camera: str | None = None,
              camera_index: int | None = None) -> None:
    from ..perception.face import service as face_service
    from ..perception.face.local_face import LOCAL_GALLERY, find_by_name, run_local_face

    cfg = (settings.home or {}).get("study") or {}
    grace = float(cfg.get("grace_seconds", 8))
    min_session = float(cfg.get("min_session_seconds", 20))
    scene_cfg = StudySceneConfig.from_dict(cfg)
    try:
        books_watcher = build_book_watcher(scene_cfg, PROJECT_ROOT / BOOK_DETECTOR_MODEL)
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}\n(hoặc đặt home.study.require_book: false để chỉ đếm theo khuôn mặt)") from exc
    gallery = face_service.build_gallery(settings, LOCAL_GALLERY)
    target: str | None = None
    if child:
        identity = find_by_name(gallery, child)
        if identity is None:
            raise SystemExit(f"Chưa đăng ký khuôn mặt cho '{child}'. Bấm 'Đăng ký khuôn mặt' trong cửa sổ trung tâm "
                             f"(hoặc: python -m app.main --mode face-local --name \"{child}\").")
        target = identity.profile_id
        log.info("Phòng con: đếm thời gian học của %s", identity.name)
    else:
        log.info("Phòng con: đếm thời gian học cho mọi người đã đăng ký khuôn mặt")
    log.info("Kiểm tra sách vở trước mặt: %s", "BẬT" if books_watcher else "TẮT (chỉ cần thấy mặt)")

    study_log = StudyLog(PROJECT_ROOT / STUDY_LOG)
    trackers: dict[str, StudyTracker] = {}
    names: dict[str, str] = {}
    at_desk: dict[str, tuple[bool, float]] = {}  # pid -> (có sách vở trước mặt, lúc thấy mặt)
    state = {"flushed": time.monotonic()}

    def on_scene(frame, seen, view, now: float) -> None:
        books = books_watcher.update(frame.color, now) if books_watcher else []
        used: set[tuple[int, int, int, int]] = set()
        present: dict[str, str] = {}
        for s in seen:
            pid = s.match.profile_id
            if not pid or (target is not None and pid != target):
                continue
            names[pid] = s.match.name or names.get(pid, pid)
            book = book_in_front(scene_cfg, s.face.box, books, frame.depth) if books_watcher else None
            has_book = book is not None or not books_watcher
            at_desk[pid] = (has_book, now)
            if book is not None:
                used.add(book.as_int())
            if has_book:
                present[pid] = names[pid]
            if books_watcher:
                x, y, w, h = s.face.box
                put_text(view, "có sách vở" if book else "không thấy sách vở -> không tính",
                         (x, min(view.shape[0] - 8, y + h + 20)), GREEN if book else (0, 165, 255), 0.5)
            if pid not in trackers:
                trackers[pid] = StudyTracker(grace, min_session)
        for b in books:  # vẽ sách vở: xanh = trước mặt con, xám = chỗ khác (giá sách...)
            box = b.as_int()
            color = GREEN if box in used else GRAY
            cv2.rectangle(view, box[:2], box[2:], color, 2)
            put_text(view, f"Sách/vở ({b.score:.2f})", (box[0], max(18, box[1] - 8)), color, 0.5)

        for pid, tracker in trackers.items():
            was_counting = tracker.counting
            added = tracker.update(pid in present, now)
            if added:
                study_log.add(pid, names.get(pid, pid), added)
            if tracker.counting and not was_counting:
                log.info("%s bắt đầu học", names.get(pid, pid))
            elif was_counting and not tracker.studying:
                log.info("%s ngừng học (hôm nay %s)", names.get(pid, pid), fmt_duration(study_log.on_day(pid)))
        if now - state["flushed"] > 5:
            study_log.flush()
            state["flushed"] = now

    def status_lines() -> list[str]:
        now = time.monotonic()
        pids = [target] if target else list(trackers)
        lines = []
        for pid in pids:
            tracker = trackers.get(pid)
            name = names.get(pid) or (gallery.get(pid).name if gallery.get(pid) else pid)
            has_book, seen_at = at_desk.get(pid, (False, -1e9))
            if tracker and tracker.counting:
                status = "ĐANG HỌC"
            elif tracker and tracker.studying:
                status = "đang kiểm tra..."
            elif now - seen_at < 3.0 and not has_book:
                status = "ngồi ở bàn nhưng KHÔNG có sách vở -> không tính"
            else:
                status = "không thấy ở bàn học"
            lines.append(f"{name}: {status} | hôm nay {fmt_duration(study_log.on_day(pid))} "
                         f"| tổng {fmt_duration(study_log.total(pid))}")
        return lines or ["Chưa thấy ai ngồi học"]

    try:
        run_local_face(settings, camera=camera, camera_index=camera_index, recognize_only=True,
                       interactive=False, on_scene=on_scene, status_lines=status_lines,
                       title="SYNA - Camera phong con (Q thoat)",
                       on_recognized=lambda pid, name, score: None)
    finally:
        study_log.flush()
