"""Camera giám sát: nhận diện TV (bật / tắt), MÁY TÍNH (laptop, PC) và NGƯỜI trong phòng.

Xem TV - chỉ tính khi (cách đặt camera ``tv_in_view``, mặc định):
  1. Thấy TV trong khung hình  - RF-DETR nano (COCO, lớp "tv").
  2. TV đang bật              - màn hình sáng so với xung quanh, hoặc hình trên màn hình đang thay đổi.
  3. Có người trong khung hình - cùng model RF-DETR, lớp "person" (KHÔNG cần nhận diện khuôn mặt, quay
                                 lưng / nằm / ngồi nghiêng vẫn nhận ra). Người xuất hiện TRÊN màn hình TV
                                 (diễn viên trong phim) bị bỏ qua.
Chơi máy tính (``watch_computer``) - có NGƯỜI NGỒI TRƯỚC máy tính:
  - Laptop: lớp "laptop".
  - PC: COCO gộp màn hình máy tính vào lớp "tv" -> hộp "tv" có BÀN PHÍM / CHUỘT ngay bên dưới là màn hình PC,
    không phải TV (``split_monitors``).
  - "Ngồi trước máy tính" = hộp người chạm vùng quanh máy tính (``person_at_computer``). Không xét màn hình
    bật / tắt vì camera thường chỉ thấy lưng laptop / màn hình.
TV, máy tính và người được tìm trong cùng 1 lần chạy model, ở luồng nền ~1 lần/giây.
Cách đặt ``camera_on_tv`` (camera gắn trên / dưới TV, không thấy TV): có người = đang xem (chưa biết TV bật hay tắt).

Các phần tính toán là hàm thuần (có test); ``TvDetector`` / ``TvWatcher`` bọc model + luồng nền.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("perception.tv.scene")

TV_DETECTOR_MODEL = "models/tv_detector_rfdetr_nano_384.onnx"
# chỉ số lớp trong đầu ra của RF-DETR (COCO 91 lớp, đánh số theo category id của COCO)
COCO_PERSON = 1
COCO_TV = 72
COCO_LAPTOP = 73
COCO_MOUSE = 74
COCO_KEYBOARD = 76
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class TvSceneConfig:
    placement: str = "tv_in_view"  # tv_in_view | camera_on_tv
    tv_detect_conf: float = 0.45
    tv_detect_interval: float = 1.0  # giây giữa 2 lần tìm TV + người
    tv_hold_seconds: float = 6.0  # không thấy TV quá N giây -> coi như mất TV
    person_detect_conf: float = 0.5  # ngưỡng nhận diện người
    person_hold_seconds: float = 3.0  # lần tìm gần nhất cũ hơn N giây -> coi như không có người
    person_min_height: float = 0.12  # người cao < N lần chiều cao khung hình -> bỏ (quá xa / ảnh treo tường nhỏ)
    person_max_in_tv: float = 0.6  # >= N phần hộp người nằm trong màn hình TV -> người trong phim, bỏ
    screen_min_luma: float = 25.0  # màn hình tối hơn mức này -> không coi là sáng
    screen_on_ratio: float = 0.8  # màn hình sáng >= 0.8 lần vùng xung quanh -> đang bật
    screen_motion: float = 3.0  # hoặc hình trên màn hình thay đổi (chênh lệch trung bình 0-255) >= N
    screen_window_seconds: float = 3.0
    # ---- máy tính (laptop / PC)
    watch_computer: bool = True  # false = chỉ giám sát TV
    computer_detect_conf: float = 0.45  # ngưỡng nhận diện laptop / màn hình PC
    keyboard_detect_conf: float = 0.35  # bàn phím / chuột (để biết màn hình là PC chứ không phải TV)
    computer_hold_seconds: float = 10.0  # người ngồi che máy tính < N giây vẫn coi là còn máy tính
    computer_near: float = 0.5  # người chạm vùng quanh máy tính (nới thêm N lần kích thước máy) = ngồi trước máy

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "TvSceneConfig":
        cfg = cfg or {}
        kwargs: dict[str, Any] = {}
        for name, f in cls.__dataclass_fields__.items():
            if cfg.get(name) is None:
                continue
            base, value = type(f.default), cfg[name]
            if base is bool:
                kwargs[name] = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            else:
                kwargs[name] = str(value).lower() if base is str else base(value)
        return cls(**kwargs)


# ====================================================================== phát hiện TV / người

@dataclass(frozen=True)
class TvBox:
    """Hộp phát hiện của RF-DETR (TV, người, sách vở...)."""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    def as_int(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)


def decode_tv(boxes: np.ndarray, logits: np.ndarray, image_size: tuple[int, int], conf: float,
              class_id: int = COCO_TV) -> list[TvBox]:
    """Đầu ra RF-DETR: boxes (1, Q, 4) cxcywh chuẩn hoá 0-1, logits (1, Q, C) chưa sigmoid -> các hộp 1 lớp."""
    h, w = image_size
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    lg = np.asarray(logits, np.float32).reshape(b.shape[0], -1)
    scores = 1.0 / (1.0 + np.exp(-lg[:, class_id]))
    out = []
    for (cx, cy, bw, bh), s in zip(b, scores):
        if s < conf:
            continue
        x1, y1 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
        x2, y2 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
        if x2 - x1 > 4 and y2 - y1 > 4:
            out.append(TvBox(x1, y1, x2, y2, float(s)))
    out.sort(key=lambda t: t.score, reverse=True)
    # bỏ hộp trùng (các truy vấn DETR có thể cùng trúng 1 vật)
    kept: list[TvBox] = []
    for t in out:
        if all(_iou(t, k) < 0.5 for k in kept):
            kept.append(t)
    return kept


def _iou(a: TvBox, b: TvBox) -> float:
    inter = _intersection(a, b)
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def _intersection(a: TvBox, b: TvBox) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return ix * iy


class TvDetector:
    """RF-DETR nano 384 (open-image-models, Apache-2.0) chạy bằng onnxruntime. ``detect`` lấy 1 lớp COCO
    (mặc định "tv"; phòng con dùng lớp "book"), ``detect_many`` lấy nhiều lớp trong 1 lần chạy (TV + người)."""

    def __init__(self, model_path: Path, conf: float = 0.45, class_id: int = COCO_TV):
        import onnxruntime as ort

        if not Path(model_path).exists():
            raise FileNotFoundError(f"Thiếu model RF-DETR (nhận diện TV / người / sách vở): {model_path} "
                                    "-> chạy: python scripts/download_models.py")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 2  # chạy nền, không tranh hết CPU với phần hiển thị
        self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        self._input = inp.name
        self.size = (int(inp.shape[2]), int(inp.shape[3])) if isinstance(inp.shape[2], int) else (384, 384)
        self.conf = conf
        self.class_id = class_id

    def _infer(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (self.size[1], self.size[0])), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        boxes, logits = self._sess.run(None, {self._input: np.ascontiguousarray(x, dtype=np.float32)})[:2]
        return boxes, logits

    def detect(self, frame_bgr: np.ndarray) -> list[TvBox]:
        boxes, logits = self._infer(frame_bgr)
        return decode_tv(boxes, logits, frame_bgr.shape[:2], self.conf, self.class_id)

    def detect_many(self, frame_bgr: np.ndarray, classes: dict[int, float]) -> dict[int, list[TvBox]]:
        """{lớp COCO: ngưỡng} -> {lớp COCO: các hộp}, chỉ chạy model 1 lần."""
        boxes, logits = self._infer(frame_bgr)
        return {cid: decode_tv(boxes, logits, frame_bgr.shape[:2], conf, cid) for cid, conf in classes.items()}


class TvTracker:
    """Giữ vị trí TV ổn định giữa các lần phát hiện (TV không di chuyển)."""

    def __init__(self, hold_seconds: float = 6.0):
        self.hold_seconds = hold_seconds
        self.box: TvBox | None = None
        self.last_seen = -1e9

    def update(self, boxes: list[TvBox], now: float) -> None:
        if not boxes:
            return
        best = boxes[0]
        if self.box is not None:  # ưu tiên TV gần vị trí cũ, làm mượt
            best = max(boxes, key=lambda b: _iou(b, self.box) + b.score * 0.1)
            if _iou(best, self.box) > 0.3:
                k = 0.3
                best = TvBox(*(old * (1 - k) + new * k for old, new in zip(
                    (self.box.x1, self.box.y1, self.box.x2, self.box.y2), (best.x1, best.y1, best.x2, best.y2))),
                    best.score)
        self.box = best
        self.last_seen = now

    def current(self, now: float) -> TvBox | None:
        return self.box if self.box is not None and now - self.last_seen <= self.hold_seconds else None


def filter_people(people: list[TvBox], screens: TvBox | list[TvBox] | None, frame_height: int,
                  cfg: TvSceneConfig) -> list[TvBox]:
    """Bỏ người quá nhỏ (ảnh treo tường, quá xa) và người nằm trong màn hình TV / máy tính (nhân vật trong
    phim, game, video call)."""
    screens = [screens] if isinstance(screens, TvBox) else list(screens or [])
    out = []
    for p in people:
        if p.height < cfg.person_min_height * frame_height:
            continue
        area = max(p.width * p.height, 1.0)
        if any(_intersection(p, s) / area >= cfg.person_max_in_tv for s in screens):
            continue
        out.append(p)
    return out


# ====================================================================== máy tính (laptop / PC)

LAPTOP, PC = "laptop", "pc"
COMPUTER_NAMES_VI = {LAPTOP: "Laptop", PC: "Máy tính bàn"}


@dataclass(frozen=True)
class Computer:
    box: TvBox
    kind: str  # LAPTOP | PC
    users: int = 0  # số người đang ngồi trước máy

    @property
    def in_use(self) -> bool:
        return self.users > 0


def is_monitor(screen: TvBox, peripherals: list[TvBox]) -> bool:
    """Hộp "tv" có bàn phím / chuột ngay bên dưới (hoặc phía trước, chồng lên mép dưới) = màn hình PC."""
    for k in peripherals:
        kx, _ = k.center
        if not (screen.x1 - 0.25 * screen.width <= kx <= screen.x2 + 0.25 * screen.width):
            continue
        if screen.y2 - 0.4 * screen.height <= k.y1 <= screen.y2 + 1.0 * screen.height:
            return True
    return False


def split_monitors(screens: list[TvBox], peripherals: list[TvBox]) -> tuple[list[TvBox], list[TvBox]]:
    """Các hộp lớp "tv" -> (TV, màn hình PC)."""
    tvs: list[TvBox] = []
    monitors: list[TvBox] = []
    for s in screens:
        (monitors if is_monitor(s, peripherals) else tvs).append(s)
    return tvs, monitors


def person_at_computer(person: TvBox, computer: TvBox, near: float = 0.5) -> bool:
    """Người ngồi trước máy tính: hộp người chạm vùng quanh máy tính (nới thêm ``near`` lần kích thước máy;
    laptop nhỏ ở xa thì nới theo ít nhất 1/2 bề ngang / 1/4 chiều cao người)."""
    mx = near * max(computer.width, 0.5 * person.width)
    my = near * max(computer.height, 0.25 * person.height)
    area = TvBox(computer.x1 - mx, computer.y1 - my, computer.x2 + mx, computer.y2 + my, computer.score)
    return _intersection(person, area) > 0


def assign_users(people: list[TvBox], computers: list[tuple[TvBox, str]], near: float = 0.5) -> list["Computer"]:
    """Mỗi người tính cho 1 máy tính gần nhất mà người đó đang ngồi trước (1 người không tính cho 2 máy)."""
    users = [0] * len(computers)
    for p in people:
        near_ones = [i for i, (box, _) in enumerate(computers) if person_at_computer(p, box, near)]
        if near_ones:
            px, py = p.center
            best = min(near_ones, key=lambda i: (computers[i][0].center[0] - px) ** 2
                       + (computers[i][0].center[1] - py) ** 2)
            users[best] += 1
    return [Computer(box, kind, n) for (box, kind), n in zip(computers, users)]


class ComputerTracker:
    """Giữ vị trí các máy tính giữa các lần phát hiện (người ngồi trước có thể che mất laptop vài giây)."""

    def __init__(self, hold_seconds: float = 10.0):
        self.hold_seconds = hold_seconds
        self._items: list[dict[str, Any]] = []  # {"box", "kind", "seen"}

    def update(self, found: list[tuple[TvBox, str]], now: float) -> None:
        for box, kind in found:
            match = max(self._items, key=lambda it: _iou(it["box"], box), default=None)
            if match is not None and _iou(match["box"], box) > 0.3:
                old, k = match["box"], 0.3
                match["box"] = TvBox(*(o * (1 - k) + n * k for o, n in zip(
                    (old.x1, old.y1, old.x2, old.y2), (box.x1, box.y1, box.x2, box.y2))), box.score)
                match["seen"] = now
                if match["kind"] != PC:  # đã thấy bàn phím 1 lần thì vẫn là PC (bàn phím hay bị tay che)
                    match["kind"] = kind
            else:
                self._items.append({"box": box, "kind": kind, "seen": now})
        self._items = [it for it in self._items if now - it["seen"] <= self.hold_seconds]

    def current(self, now: float) -> list[tuple[TvBox, str]]:
        return [(it["box"], it["kind"]) for it in self._items if now - it["seen"] <= self.hold_seconds]


# ====================================================================== TV bật / tắt

@dataclass(frozen=True)
class ScreenState:
    on: bool
    luma: float  # độ sáng trung bình màn hình
    ratio: float  # độ sáng màn hình / vùng xung quanh
    motion: float  # chênh lệch trung bình giữa các khung (hình đang chạy)


class ScreenMonitor:
    """TV bật khi: màn hình sáng (>= screen_min_luma và >= screen_on_ratio lần xung quanh) HOẶC hình trên màn
    hình thay đổi. Quyết định trên ``screen_window_seconds`` gần nhất (cảnh phim tối vài giây vẫn là đang bật)."""

    def __init__(self, cfg: TvSceneConfig):
        self.cfg = cfg
        self._prev: np.ndarray | None = None
        self._evidence: deque[tuple[float, bool]] = deque()
        self.state = ScreenState(False, 0.0, 0.0, 0.0)

    def update(self, gray: np.ndarray, box: TvBox, now: float) -> ScreenState:
        h, w = gray.shape[:2]
        x1, y1, x2, y2 = box.as_int()
        bw, bh = x2 - x1, y2 - y1
        # phần trong màn hình (bỏ viền TV) và vành xung quanh TV
        sx1, sy1, sx2, sy2 = x1 + bw // 8, y1 + bh // 8, x2 - bw // 8, y2 - bh // 8
        if sx2 - sx1 < 4 or sy2 - sy1 < 4:
            return self.state
        screen = gray[sy1:sy2, sx1:sx2]
        rx1, ry1 = max(0, x1 - bw // 3), max(0, y1 - bh // 3)
        rx2, ry2 = min(w, x2 + bw // 3), min(h, y2 + bh // 3)
        ring = gray[ry1:ry2, rx1:rx2].astype(np.float32)
        ring_sum = float(ring.sum()) - float(gray[y1:y2, x1:x2].astype(np.float32).sum())
        ring_n = ring.size - (y2 - y1) * (x2 - x1)
        luma = float(screen.mean())
        surround = ring_sum / ring_n if ring_n > 0 else luma
        ratio = luma / max(surround, 1.0)
        small = cv2.resize(screen, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        motion = float(np.abs(small - self._prev).mean()) if self._prev is not None else 0.0
        self._prev = small
        bright = luma >= self.cfg.screen_min_luma and ratio >= self.cfg.screen_on_ratio
        moving = motion >= self.cfg.screen_motion
        self._evidence.append((now, bright or moving))
        while self._evidence and now - self._evidence[0][0] > self.cfg.screen_window_seconds:
            self._evidence.popleft()
        on = sum(1 for _, e in self._evidence if e) >= max(1, len(self._evidence) // 3)
        self.state = ScreenState(on, luma, ratio, motion)
        return self.state

    def reset(self) -> None:
        self._prev = None
        self._evidence.clear()
        self.state = ScreenState(False, 0.0, 0.0, 0.0)


def region_depth(depth: np.ndarray | None, box: tuple[int, int, int, int], shrink: float = 0.25) -> float | None:
    """Trung vị độ sâu (m) phần giữa hộp; None nếu không đo được (màn hình bóng loáng hay mất độ sâu)."""
    if depth is None:
        return None
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * shrink), int((y2 - y1) * shrink)
    patch = depth[max(0, y1 + dy):max(0, y2 - dy), max(0, x1 + dx):max(0, x2 - dx)]
    vals = patch[(patch > 0.2) & (patch < 8.0)] if patch.size else patch
    return float(np.median(vals)) if vals.size >= 0.2 * max(1, patch.size) and vals.size > 5 else None


# ====================================================================== bọc lại: luồng nền tìm TV + người

@dataclass(frozen=True)
class SceneState:
    tv: TvBox | None  # None: không thấy TV (hoặc camera_on_tv)
    screen: ScreenState | None
    people: list[TvBox]  # người trong phòng (đã bỏ người trên màn hình TV / máy tính)
    computers: list[Computer] = field(default_factory=list)

    @property
    def tv_on(self) -> bool:
        return self.screen is not None and self.screen.on

    @property
    def computer_users(self) -> int:
        """Số người đang ngồi trước máy tính."""
        return sum(c.users for c in self.computers)


class TvWatcher:
    """Tìm TV + máy tính + người ở luồng nền (~1 lần/giây trên khung mới nhất) + theo dõi TV bật/tắt mỗi khung."""

    def __init__(self, cfg: TvSceneConfig, detector: TvDetector | None):
        self.cfg = cfg
        self.detector = detector
        self.tracker = TvTracker(cfg.tv_hold_seconds)
        self.computers = ComputerTracker(cfg.computer_hold_seconds)
        self.screen = ScreenMonitor(cfg)
        self._lock = threading.Lock()
        self._busy = False
        self._last_submit = -1e9
        self._people: list[TvBox] = []
        self._people_at = -1e9
        self.detect_ms = 0.0

    def _classes(self) -> dict[int, float]:
        classes = {COCO_PERSON: self.cfg.person_detect_conf}
        if self.cfg.placement != "camera_on_tv":
            classes[COCO_TV] = self.cfg.tv_detect_conf
        if self.cfg.watch_computer:
            # màn hình PC cũng là lớp "tv": lấy ngưỡng thấp hơn, TV lọc lại theo tv_detect_conf ở _split
            classes[COCO_TV] = min(classes.get(COCO_TV, 1.0), self.cfg.computer_detect_conf)
            classes[COCO_LAPTOP] = self.cfg.computer_detect_conf
            classes[COCO_KEYBOARD] = self.cfg.keyboard_detect_conf
            classes[COCO_MOUSE] = self.cfg.keyboard_detect_conf
        return classes

    def _split(self, found: dict[int, list[TvBox]]) -> tuple[list[TvBox], list[tuple[TvBox, str]]]:
        """Kết quả model -> (các TV, các máy tính kèm loại LAPTOP / PC)."""
        screens = found.get(COCO_TV, [])
        if not self.cfg.watch_computer:
            return screens, []
        tvs, monitors = split_monitors(screens, found.get(COCO_KEYBOARD, []) + found.get(COCO_MOUSE, []))
        laptops = found.get(COCO_LAPTOP, [])
        # màn hình laptop hay bị nhận thêm thành "tv": bỏ TV / màn hình trùng laptop
        tvs = [t for t in tvs if t.score >= self.cfg.tv_detect_conf and all(_iou(t, lp) < 0.5 for lp in laptops)]
        monitors = [m for m in monitors if all(_iou(m, lp) < 0.5 for lp in laptops)]
        if self.cfg.placement == "camera_on_tv":
            tvs = []
        return tvs, [(lp, LAPTOP) for lp in laptops] + [(m, PC) for m in monitors]

    def _run(self, frame: np.ndarray, now: float) -> None:
        t0 = time.perf_counter()
        try:
            found = self.detector.detect_many(frame, self._classes()) if self.detector else {}
            ok = self.detector is not None
        except Exception:  # noqa: BLE001 - không làm chết camera
            log.exception("Lỗi nhận diện TV / người")
            found, ok = {}, False
        self.detect_ms = (time.perf_counter() - t0) * 1000
        tvs, computers = self._split(found)
        with self._lock:
            self.tracker.update(tvs, now)
            if ok:
                self.computers.update(computers, now)
                self._people, self._people_at = found.get(COCO_PERSON, []), now
            self._busy = False

    def update(self, frame_bgr: np.ndarray, now: float) -> SceneState:
        with self._lock:
            start = not self._busy and now - self._last_submit >= self.cfg.tv_detect_interval
            if start:
                self._busy, self._last_submit = True, now
            tv = self.tracker.current(now) if self.cfg.placement != "camera_on_tv" else None
            people = list(self._people) if now - self._people_at <= self.cfg.person_hold_seconds else []
            found_pcs = self.computers.current(now) if self.cfg.watch_computer else []
        if start:
            threading.Thread(target=self._run, args=(frame_bgr.copy(), now), daemon=True).start()
        screens = ([tv] if tv is not None else []) + [box for box, _ in found_pcs]
        people = filter_people(people, screens, frame_bgr.shape[0], self.cfg)
        computers = assign_users(people, found_pcs, self.cfg.computer_near)
        if tv is None:
            self.screen.reset()
            return SceneState(None, None, people, computers)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return SceneState(tv, self.screen.update(gray, tv, now), people, computers)
