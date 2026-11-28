"""Phòng con: nhận diện sách vở trước mặt con (giải mã lớp "book", vị trí sách so với mặt, giữ sách khi bị che)."""

from __future__ import annotations

import numpy as np

from app.study.scene import COCO_BOOK, BookBox, BookHold, BookWatcher, StudySceneConfig, book_in_front
from app.study.tracker import StudyTracker
from app.tv.scene import COCO_TV, decode_tv

CFG = StudySceneConfig()
W, H = 848, 480
FACE = (380, 100, 80, 100)  # x, y, w, h: con ngồi giữa khung hình, cằm ở y = 200


def test_config_from_yaml_dict():
    cfg = StudySceneConfig.from_dict({"require_book": "false", "book_detect_conf": "0.25", "book_hold_seconds": 5})
    assert cfg.require_book is False and cfg.book_detect_conf == 0.25 and cfg.book_hold_seconds == 5.0
    assert StudySceneConfig.from_dict({"require_book": False}).require_book is False
    assert StudySceneConfig.from_dict(None) == StudySceneConfig()


def test_decode_book_class_only():
    boxes = np.zeros((1, 3, 4), np.float32)
    logits = np.full((1, 3, 91), -10.0, np.float32)
    boxes[0, 0] = [0.5, 0.7, 0.3, 0.2]
    logits[0, 0, COCO_BOOK] = 2.0  # quyển vở
    boxes[0, 1] = [0.2, 0.3, 0.3, 0.3]
    logits[0, 1, COCO_TV] = 3.0  # TV: không phải sách
    books = decode_tv(boxes, logits, (H, W), conf=0.35, class_id=COCO_BOOK)
    assert len(books) == 1 and abs(books[0].center[0] - 0.5 * W) < 1


def test_book_on_desk_in_front_of_face():
    book = BookBox(360, 260, 520, 360, 0.6)  # trên bàn, ngay dưới mặt
    assert book_in_front(CFG, FACE, [book]) == book


def test_book_on_shelf_above_or_beside_is_ignored():
    shelf = BookBox(600, 40, 680, 140, 0.8)  # giá sách cao ngang mặt
    far_side = BookBox(20, 300, 140, 380, 0.7)  # đầu kia căn phòng
    under_desk = BookBox(380, 470, 520, 480, 0.5)  # thấp hơn cằm 270 px = 2.7 lần chiều cao mặt
    assert book_in_front(CFG, FACE, [shelf, far_side]) is None
    assert book_in_front(StudySceneConfig(book_max_below_faces=2.0), FACE, [under_desk]) is None


def test_small_book_far_behind_is_ignored():
    tiny = BookBox(400, 220, 430, 260, 0.6)  # rộng 30 px < 0.6 x 80
    assert book_in_front(CFG, FACE, [tiny]) is None


def test_depth_rejects_book_behind_child():
    depth = np.zeros((H, W), np.float32)
    depth[100:200, 380:460] = 0.7  # mặt con cách camera 0.7 m
    depth[260:360, 360:520] = 1.6  # "sách" ở kệ phía sau con
    book = BookBox(360, 260, 520, 360, 0.6)
    assert book_in_front(CFG, FACE, [book], depth) is None
    depth[260:360, 360:520] = 0.5  # sách trên bàn, gần camera hơn mặt
    assert book_in_front(CFG, FACE, [book], depth) == book


def test_closest_book_is_chosen():
    near = BookBox(380, 210, 480, 300, 0.4)
    other = BookBox(560, 300, 700, 400, 0.9)
    assert book_in_front(CFG, FACE, [other, near]) == near


def test_book_hold_survives_short_misses():
    hold = BookHold(hold_seconds=10)
    book = BookBox(360, 260, 520, 360, 0.6)
    hold.update([book], 0.0)
    hold.update([], 5.0)  # tay che sách khi viết
    assert hold.current(9.0) == [book]
    assert hold.current(11.0) == []  # cất sách quá 10 s


def test_watcher_without_detector_finds_nothing():
    watcher = BookWatcher(CFG, None)
    assert watcher.update(np.zeros((H, W, 3), np.uint8), 0.0) == []


def test_no_book_means_no_study_time():
    """Ngồi ở bàn (thấy mặt) nhưng không có sách vở -> không cộng giờ; có sách -> cộng."""
    tracker = StudyTracker(grace_seconds=8, min_session_seconds=20)
    hold = BookHold(10)
    book = BookBox(360, 260, 520, 360, 0.6)
    total, t = 0.0, 0.0
    while t <= 60:  # 60 s chơi điện thoại ở bàn
        total += tracker.update(book_in_front(CFG, FACE, hold.current(t)) is not None, t)
        t += 0.5
    assert total == 0
    hold.update([book], t)
    while t <= 120:  # lấy vở ra học 60 s
        if int(t) % 3 == 0:
            hold.update([book], t)
        total += tracker.update(book_in_front(CFG, FACE, hold.current(t)) is not None, t)
        t += 0.5
    assert 55 <= total <= 61
