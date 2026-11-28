"""Camera giám sát: nhận diện TV + máy tính + người (giải mã RF-DETR), TV bật / tắt, lọc người trên màn hình,
người ngồi trước laptop / PC."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.config import PROJECT_ROOT
from app.tv.scene import (
    COCO_KEYBOARD,
    COCO_LAPTOP,
    COCO_MOUSE,
    COCO_PERSON,
    COCO_TV,
    LAPTOP,
    PC,
    ComputerTracker,
    ScreenMonitor,
    SceneState,
    ScreenState,
    TvBox,
    TvSceneConfig,
    TvTracker,
    TvWatcher,
    assign_users,
    decode_tv,
    filter_people,
    is_monitor,
    person_at_computer,
    region_depth,
    split_monitors,
)

CFG = TvSceneConfig()
W, H = 848, 480
F = 420.0


# ---------------------------------------------------------------- nhận diện TV

def test_decode_tv_keeps_only_tv_class_and_merges_duplicates():
    q, c = 5, 91
    boxes = np.zeros((1, q, 4), np.float32)
    logits = np.full((1, q, c), -9.0, np.float32)
    boxes[0, 0] = [0.5, 0.4, 0.3, 0.2]
    logits[0, 0, COCO_TV] = 3.0  # TV chắc chắn
    boxes[0, 1] = [0.505, 0.4, 0.3, 0.2]
    logits[0, 1, COCO_TV] = 1.0  # cùng TV, điểm thấp hơn -> bỏ
    boxes[0, 2] = [0.2, 0.2, 0.1, 0.1]
    logits[0, 2, 62] = 5.0  # ghế, không phải TV
    tvs = decode_tv(boxes, logits, (H, W), conf=0.45)
    assert len(tvs) == 1
    t = tvs[0]
    assert t.score == pytest.approx(1 / (1 + math.exp(-3.0)), abs=1e-4)
    assert (round(t.x1), round(t.y1), round(t.x2), round(t.y2)) == (297, 144, 551, 240)


def test_tv_tracker_holds_and_smooths():
    tr = TvTracker(hold_seconds=5)
    assert tr.current(0) is None
    tr.update([TvBox(100, 100, 300, 220, 0.9)], 0.0)
    tr.update([], 1.0)  # lần tìm sau không thấy: vẫn giữ
    assert tr.current(4.0) is not None
    tr.update([TvBox(110, 100, 310, 220, 0.8)], 4.5)
    assert 100 < tr.current(4.5).x1 < 110  # làm mượt, không nhảy
    assert tr.current(10.0) is None  # quá lâu không thấy


# ---------------------------------------------------------------- TV bật / tắt

def scene(screen_value: int | np.ndarray, room: int = 120) -> np.ndarray:
    img = np.full((H, W), room, np.uint8)
    img[150:330, 250:600] = 20  # viền TV
    img[160:320, 260:590] = screen_value
    return img


TV = TvBox(250, 150, 600, 330, 0.9)


def test_screen_off_when_dark_and_static():
    mon = ScreenMonitor(CFG)
    for t in range(10):
        state = mon.update(scene(15), TV, t * 0.1)
    assert not state.on and state.luma < 25


def test_screen_on_when_bright():
    mon = ScreenMonitor(CFG)
    for t in range(10):
        state = mon.update(scene(170), TV, t * 0.1)
    assert state.on and state.ratio > 1


def test_screen_on_when_dark_movie_is_moving():
    """Cảnh phim tối (màn hình tối hơn phòng) nhưng có nhân vật di chuyển -> vẫn là TV đang bật."""
    mon = ScreenMonitor(CFG)
    for t in range(15):
        screen = np.full((160, 330), 15, np.uint8)
        x = 20 * t
        screen[40:120, x:x + 60] = 140  # vật thể sáng chạy ngang màn hình
        state = mon.update(scene(screen), TV, t * 0.1)
    assert state.ratio < CFG.screen_on_ratio  # tối hơn xung quanh...
    assert state.on and state.motion >= CFG.screen_motion  # ...nhưng hình đang chạy


def test_dark_room_with_tv_off_is_off():
    mon = ScreenMonitor(CFG)
    for t in range(10):
        state = mon.update(scene(8, room=10), TV, t * 0.1)
    assert not state.on  # cả phòng tối: tỉ lệ ~1 nhưng màn hình quá tối


# ---------------------------------------------------------------- người trong phòng

def test_decode_many_classes_from_one_output():
    q, c = 4, 91
    boxes = np.zeros((1, q, 4), np.float32)
    logits = np.full((1, q, c), -9.0, np.float32)
    boxes[0, 0] = [0.5, 0.3, 0.4, 0.3]
    logits[0, 0, COCO_TV] = 3.0
    boxes[0, 1] = [0.2, 0.6, 0.15, 0.6]
    logits[0, 1, COCO_PERSON] = 2.0
    assert len(decode_tv(boxes, logits, (H, W), 0.5, COCO_PERSON)) == 1
    assert len(decode_tv(boxes, logits, (H, W), 0.5, COCO_TV)) == 1


def test_filter_people_drops_actors_on_tv_screen_and_tiny_boxes():
    cfg = TvSceneConfig()
    sofa = TvBox(50, 150, 200, 470, 0.9)  # người ngồi sofa
    actor = TvBox(300, 170, 380, 310, 0.8)  # người trong phim, nằm trong màn hình TV
    poster = TvBox(700, 20, 720, 60, 0.7)  # ảnh người trên tường, quá nhỏ
    standing = TvBox(560, 120, 700, 470, 0.9)  # người đứng che một phần TV: vẫn là người thật
    kept = filter_people([sofa, actor, poster, standing], TV, H, cfg)
    assert kept == [sofa, standing]
    assert filter_people([actor], None, H, cfg) == [actor]  # không thấy TV: không lọc được


def test_scene_state_tv_on():
    on = ScreenState(True, 100, 2, 0)
    assert SceneState(TV, on, []).tv_on
    assert not SceneState(None, None, [TvBox(0, 0, 10, 10, 1)]).tv_on


class FakeDetector:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def detect_many(self, frame, classes):
        self.calls.append(dict(classes))
        return self.result


def test_watcher_detects_tv_and_people_in_background():
    import time as _time

    person = TvBox(50, 150, 200, 470, 0.9)
    det = FakeDetector({COCO_TV: [TV], COCO_PERSON: [person]})
    w = TvWatcher(TvSceneConfig(), det)
    frame = np.full((H, W, 3), 120, np.uint8)
    frame[160:320, 260:590] = 200
    w.update(frame, 0.0)  # lần đầu: gửi đi tìm ở luồng nền
    deadline = _time.time() + 3
    while w._busy and _time.time() < deadline:
        _time.sleep(0.01)
    state = w.update(frame, 0.5)
    assert state.tv is not None and state.people == [person] and state.tv_on
    assert set(det.calls[0]) == {COCO_TV, COCO_PERSON, COCO_LAPTOP, COCO_KEYBOARD, COCO_MOUSE}
    assert w.update(frame, 0.5 + TvSceneConfig().person_hold_seconds + 0.1).people == []  # kết quả quá cũ


def test_camera_on_tv_only_looks_for_people():
    det = FakeDetector({COCO_PERSON: []})
    w = TvWatcher(TvSceneConfig(placement="camera_on_tv", watch_computer=False), det)
    assert w._classes() == {COCO_PERSON: 0.5}


def test_camera_on_tv_still_finds_computers_but_no_tv():
    w = TvWatcher(TvSceneConfig(placement="camera_on_tv"), None)
    assert set(w._classes()) == {COCO_PERSON, COCO_TV, COCO_LAPTOP, COCO_KEYBOARD, COCO_MOUSE}
    tvs, pcs = w._split({COCO_TV: [TV]})  # "tv" không có bàn phím: là TV -> bỏ vì camera gắn ở TV
    assert tvs == [] and pcs == []




def test_region_depth_median_and_missing():
    depth = np.zeros((H, W), np.float32)
    depth[100:200, 100:200] = 1.5
    assert region_depth(depth, (100, 100, 200, 200)) == pytest.approx(1.5)
    assert region_depth(depth, (400, 300, 500, 400)) is None
    assert region_depth(None, (0, 0, 10, 10)) is None


def test_config_from_yaml_dict():
    cfg = TvSceneConfig.from_dict({"placement": "Camera_On_TV", "person_detect_conf": "0.4", "unknown": 1})
    assert cfg.placement == "camera_on_tv" and cfg.person_detect_conf == 0.4
    assert TvSceneConfig.from_dict({"watch_computer": "false"}).watch_computer is False
    assert TvSceneConfig.from_dict({"watch_computer": False}).watch_computer is False
    assert TvSceneConfig.from_dict({}).watch_computer is True


# ---------------------------------------------------------------- máy tính (laptop / PC)

MONITOR = TvBox(300, 100, 460, 210, 0.8)  # màn hình PC trên bàn
KEYBOARD = TvBox(320, 225, 450, 250, 0.6)  # bàn phím ngay dưới màn hình
LAPTOP_BOX = TvBox(600, 260, 700, 330, 0.9)


def test_monitor_is_tv_box_with_keyboard_or_mouse_below():
    assert is_monitor(MONITOR, [KEYBOARD])
    assert is_monitor(MONITOR, [TvBox(470, 230, 490, 245, 0.5)])  # chỉ thấy chuột bên phải bàn phím
    assert not is_monitor(TV, [])  # TV phòng khách: không có bàn phím
    assert not is_monitor(TV, [TvBox(20, 440, 70, 470, 0.5)])  # bàn phím ở góc khác của phòng
    assert not is_monitor(MONITOR, [TvBox(320, 20, 450, 45, 0.5)])  # "bàn phím" nằm phía trên: không phải
    tvs, monitors = split_monitors([TV, MONITOR], [KEYBOARD])
    assert tvs == [TV] and monitors == [MONITOR]


def test_person_at_computer():
    sitting = TvBox(560, 180, 720, 470, 0.9)  # ngồi sau laptop (thân người chồng lên laptop)
    beside = TvBox(250, 120, 340, 470, 0.9)  # ngồi lệch bên trái màn hình PC
    far = TvBox(20, 100, 120, 470, 0.9)  # đứng ở góc phòng
    assert person_at_computer(sitting, LAPTOP_BOX)
    assert person_at_computer(beside, MONITOR)
    assert not person_at_computer(far, MONITOR) and not person_at_computer(far, LAPTOP_BOX)


def test_assign_users_counts_each_person_once():
    between = TvBox(450, 150, 600, 470, 0.9)  # chạm vùng quanh cả 2 máy -> chỉ tính cho máy gần hơn
    far = TvBox(20, 100, 120, 470, 0.9)
    computers = assign_users([between, far], [(MONITOR, PC), (LAPTOP_BOX, LAPTOP)])
    assert sum(c.users for c in computers) == 1
    assert [c.kind for c in computers] == [PC, LAPTOP]
    assert assign_users([], [(MONITOR, PC)])[0].in_use is False


def test_computer_tracker_holds_while_person_blocks_it_and_remembers_pc():
    tr = ComputerTracker(hold_seconds=10)
    tr.update([(MONITOR, PC)], 0.0)
    tr.update([(TvBox(302, 100, 462, 210, 0.7), LAPTOP)], 1.0)  # lần sau không thấy bàn phím: vẫn là PC
    assert [k for _, k in tr.current(1.0)] == [PC]
    tr.update([], 8.0)  # người ngồi che màn hình
    assert len(tr.current(8.0)) == 1
    tr.update([(LAPTOP_BOX, LAPTOP)], 12.0)
    assert [k for _, k in tr.current(12.0)] == [LAPTOP]  # màn hình PC quá 10 giây không thấy -> bỏ


def test_watcher_splits_tv_monitor_and_laptop():
    w = TvWatcher(TvSceneConfig(), None)
    laptop_as_tv = TvBox(602, 258, 698, 328, 0.6)  # màn hình laptop bị nhận thêm thành "tv"
    weak_tv = TvBox(20, 20, 200, 120, 0.40)  # dưới tv_detect_conf 0.45
    tvs, pcs = w._split({COCO_TV: [TV, MONITOR, laptop_as_tv, weak_tv], COCO_KEYBOARD: [KEYBOARD],
                         COCO_LAPTOP: [LAPTOP_BOX]})
    assert tvs == [TV]
    assert pcs == [(LAPTOP_BOX, LAPTOP), (MONITOR, PC)]
    assert TvWatcher(TvSceneConfig(watch_computer=False), None)._split({COCO_TV: [TV, MONITOR]}) == ([TV, MONITOR], [])


def test_watcher_reports_person_at_laptop():
    import time as _time

    kid = TvBox(560, 180, 720, 470, 0.9)
    det = FakeDetector({COCO_TV: [], COCO_PERSON: [kid], COCO_LAPTOP: [LAPTOP_BOX], COCO_KEYBOARD: [],
                        COCO_MOUSE: []})
    w = TvWatcher(TvSceneConfig(), det)
    frame = np.full((H, W, 3), 120, np.uint8)
    w.update(frame, 0.0)
    deadline = _time.time() + 3
    while w._busy and _time.time() < deadline:
        _time.sleep(0.01)
    state = w.update(frame, 0.5)
    assert state.tv is None and state.people == [kid]
    assert len(state.computers) == 1 and state.computers[0].kind == LAPTOP and state.computer_users == 1


def test_filter_people_drops_people_shown_on_computer_screen():
    on_screen = TvBox(320, 110, 380, 200, 0.7)  # người trong video call trên màn hình PC
    kid = TvBox(250, 120, 340, 470, 0.9)
    assert filter_people([on_screen, kid], [TV, MONITOR], H, TvSceneConfig(person_min_height=0.1)) == [kid]


MODEL = PROJECT_ROOT / "models" / "tv_detector_rfdetr_nano_384.onnx"
COCO_LIVING_ROOM = PROJECT_ROOT / "tests" / "data" / "living_room_tv.jpg"


@pytest.mark.skipif(not MODEL.exists() or MODEL.stat().st_size < 50e6 or not COCO_LIVING_ROOM.exists(),
                    reason="chưa tải model nhận diện TV / ảnh mẫu")
def test_real_model_finds_tv_in_living_room_photo():
    import cv2

    from app.tv.scene import TvDetector

    img = cv2.imread(str(COCO_LIVING_ROOM))
    tvs = TvDetector(MODEL, 0.45).detect(img)
    assert tvs and tvs[0].score > 0.5


@pytest.mark.skipif(not MODEL.exists() or MODEL.stat().st_size < 50e6 or not COCO_LIVING_ROOM.exists(),
                    reason="chưa tải model nhận diện TV / ảnh mẫu")
def test_real_model_finds_tv_and_person_in_one_pass():
    import cv2

    from app.tv.scene import TvDetector

    img = cv2.imread(str(COCO_LIVING_ROOM))
    found = TvDetector(MODEL).detect_many(img, {COCO_TV: 0.45, COCO_PERSON: 0.5})
    assert found[COCO_TV] and found[COCO_PERSON]  # ảnh COCO phòng khách có TV và 1 người đứng
