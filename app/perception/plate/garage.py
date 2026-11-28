"""Camera Garage: nhận diện biển số xe -> tự mở cửa garage cho xe trong danh sách được phép.

    python -m app.main --mode garage [--camera webcam|realsense|auto] [--dry-run]

Mỗi khung hình: YOLOv9 tìm biển số -> OCR đọc chữ -> chuẩn hoá theo định dạng biển Việt Nam ->
bỏ phiếu nhiều khung (cùng 1 biển đọc được >= ``min_votes`` lần trong ``window`` khung gần nhất) ->
so với danh sách được phép (data/garage/plates.json, quản lý trong cửa sổ trung tâm) ->
khớp thì gửi lệnh mở cửa garage (mỗi xe tối đa 1 lần / ``open_cooldown_seconds``).
Mọi lần xác nhận biển số được ghi vào data/garage/events.jsonl (lịch sử ra vào, sau này gửi lên app).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ...config import PROJECT_ROOT, Settings
from ...live_frames import app_ui
from ..overlay import put_text
from . import vn_plate
from .anti_spoof import AntiSpoofSwitch, PlaneCheckConfig, PlaneResult, check_plate_plane
from .models import PlateBox, PlateDetector, PlateOCR, PlateReading

log = logging.getLogger("perception.garage")

WINDOW = "SYNA - Camera Garage (Q thoat)"
DETECTOR_MODEL = "models/plate_detector_yolov9t_384.onnx"
OCR_MODEL = "models/plate_ocr_cct_s_v2_global.onnx"
OCR_CONFIG = "models/plate_ocr_cct_s_v2_global.yaml"
GREEN, ORANGE, RED, WHITE, GRAY = (0, 200, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255), (160, 160, 160)


@dataclass(frozen=True)
class GarageConfig:
    plates_file: str = "data/garage/plates.json"
    events_file: str = "data/garage/events.jsonl"
    detect_conf: float = 0.40
    min_plate_width: int = 32  # px quy về khung rộng 640 (tự nhân theo độ phân giải thật của camera)
    display_width: int = 1280  # thu nhỏ hình hiển thị còn N px (camera 4K quá lớn so với màn hình); 0 = giữ nguyên
    min_char_conf: float = 0.55
    require_vn_format: bool = True
    window: int = 12
    min_votes: int = 4
    open_cooldown_seconds: float = 60.0
    max_edit_distance: int = 0
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # x, y, w, h (tỉ lệ khung hình)
    tile_fallback: bool = True  # không thấy biển -> thử vùng cắt nhỏ hơn (phóng to biển ở xa)
    anti_spoof: bool = True  # mặc định khi chưa bấm nút bật / tắt lần nào (sau đó lưu ở settings_file)
    settings_file: str = "data/garage/settings.json"
    spoof_alert_seconds: float = 10.0  # cùng 1 biển nghi giả mạo: báo / ghi lịch sử tối đa 1 lần / N giây

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "GarageConfig":
        cfg = cfg or {}
        kwargs: dict[str, Any] = {}
        for name, f in cls.__dataclass_fields__.items():
            if cfg.get(name) is None:
                continue
            value, base = cfg[name], type(f.default)
            if base is bool:
                kwargs[name] = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            elif base is tuple:
                kwargs[name] = tuple(float(v) for v in value)
            else:
                kwargs[name] = base(value)
        return cls(**kwargs)


# ====================================================================== danh sách biển số được phép

@dataclass(frozen=True)
class AllowedPlate:
    plate: str  # dạng chuẩn hoá, vd 30A12345
    owner: str = ""
    note: str = ""


class PlateWhitelist:
    """data/garage/plates.json: {"plates": [{"plate": "30A12345", "owner": "Bố", "note": ""}]}."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._plates: dict[str, AllowedPlate] = {}
        self._mtime = -1.0
        self.reload(force=True)

    def reload(self, force: bool = False) -> bool:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            if self._plates or force:
                self._plates, self._mtime = {}, -1.0
            return False
        if not force and mtime == self._mtime:
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError) as exc:
            log.warning("Không đọc được %s: %s", self.path, exc)
            return False
        plates = {}
        for item in data.get("plates") or []:
            key = vn_plate.canonical(item.get("plate", ""))
            if key:
                plates[key] = AllowedPlate(key, str(item.get("owner") or ""), str(item.get("note") or ""))
        self._plates, self._mtime = plates, mtime
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"plates": [{"plate": p.plate, "owner": p.owner, "note": p.note} for p in self._plates.values()]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self._mtime = self.path.stat().st_mtime

    def add(self, plate: str, owner: str = "", note: str = "") -> AllowedPlate:
        key = vn_plate.canonical(plate)
        if not vn_plate.is_valid(key):
            raise ValueError(f"Biển số không đúng định dạng Việt Nam: {plate}")
        entry = AllowedPlate(key, owner.strip(), note.strip())
        self._plates[key] = entry
        self.save()
        return entry

    def remove(self, plate: str) -> bool:
        removed = self._plates.pop(vn_plate.canonical(plate), None) is not None
        if removed:
            self.save()
        return removed

    def all(self) -> list[AllowedPlate]:
        return sorted(self._plates.values(), key=lambda p: p.plate)

    def __len__(self) -> int:
        return len(self._plates)

    def match(self, plate: str, max_edit_distance: int = 0) -> AllowedPlate | None:
        key = vn_plate.canonical(plate)
        if key in self._plates:
            return self._plates[key]
        if max_edit_distance <= 0:
            return None
        best = min(self._plates.values(), key=lambda p: vn_plate.edit_distance(key, p.plate), default=None)
        if best is not None and vn_plate.edit_distance(key, best.plate) <= max_edit_distance:
            return best
        return None


# ====================================================================== bỏ phiếu nhiều khung

def accept_reading(reading: PlateReading, cfg: GarageConfig) -> str | None:
    """Chuỗi biển số chuẩn hoá nếu đủ tin cậy (và đúng định dạng VN khi bắt buộc), ngược lại None."""
    if reading.min_conf < cfg.min_char_conf:
        return None
    plate = vn_plate.canonical(reading.text)
    if len(plate) < 5:
        return None
    if cfg.require_vn_format and not vn_plate.is_valid(plate):
        return None
    return plate


class PlateVoter:
    def __init__(self, window: int = 12, min_votes: int = 4, cooldown_seconds: float = 60.0):
        self.window = max(1, window)
        self.min_votes = max(1, min_votes)
        self.cooldown = cooldown_seconds
        self._frames: deque[set[str]] = deque(maxlen=self.window)
        self._last_fired: dict[str, float] = {}

    def votes(self, plate: str) -> int:
        return sum(1 for f in self._frames if plate in f)

    def reset(self) -> None:
        """Xoá phiếu đang đếm (giữ thời gian chờ để xe vừa mở cửa không bị mở lại)."""
        self._frames.clear()

    def update(self, plates: list[str], now: float) -> list[str]:
        """Biển số trong khung hiện tại -> các biển vừa được xác nhận (đủ phiếu, hết thời gian chờ)."""
        self._frames.append(set(plates))
        confirmed = []
        for plate in set(plates):
            if self.votes(plate) >= self.min_votes and now - self._last_fired.get(plate, -1e9) >= self.cooldown:
                self._last_fired[plate] = now
                confirmed.append(plate)
        return confirmed


# ====================================================================== vòng lặp camera

def garage_camera_kind(configured: str, spoof_on: bool) -> str:
    """Camera garage cần mở. ``auto``: chống giả mạo BẬT -> realsense (cần độ sâu), TẮT -> webcam.
    ``webcam`` / ``realsense``: luôn dùng camera đó, không đổi theo nút."""
    configured = (configured or "auto").lower()
    if configured in ("webcam", "realsense"):
        return configured
    return "realsense" if spoof_on else "webcam"


def _tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Vùng cắt nhỏ hơn (trái, phải, giữa-dưới) để phóng to biển số ở xa."""
    return [(0, 0, int(w * 0.6), h), (int(w * 0.4), 0, w - int(w * 0.4), h),
            (int(w * 0.2), int(h * 0.35), int(w * 0.6), int(h * 0.65))]


def detect_plates(detector: PlateDetector, frame: np.ndarray, cfg: GarageConfig, frame_no: int) -> list[PlateBox]:
    h, w = frame.shape[:2]
    rx, ry, rw, rh = cfg.roi
    x0, y0 = int(rx * w), int(ry * h)
    roi = frame[y0:y0 + max(1, int(rh * h)), x0:x0 + max(1, int(rw * w))]
    boxes = detector.detect(roi)
    if not boxes and cfg.tile_fallback:
        tiles = _tiles(roi.shape[1], roi.shape[0])
        tx, ty, tw, th = tiles[frame_no % len(tiles)]
        boxes = [PlateBox(b.x1 + tx, b.y1 + ty, b.x2 + tx, b.y2 + ty, b.score)
                 for b in detector.detect(roi[ty:ty + th, tx:tx + tw])]
    return [PlateBox(b.x1 + x0, b.y1 + y0, b.x2 + x0, b.y2 + y0, b.score) for b in boxes]


def _crop(frame: np.ndarray, box: PlateBox, pad: float = 0.04) -> np.ndarray:
    h, w = frame.shape[:2]
    px, py = int(box.width * pad), int(box.height * pad)
    return frame[max(0, box.y1 - py):min(h, box.y2 + py), max(0, box.x1 - px):min(w, box.x2 + px)]


def append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def run_garage(settings: Settings, camera: str | None = None, dry_run: bool = False,
               on_allowed: Callable[[str, AllowedPlate], None] | None = None,
               camera_index: int | None = None) -> None:
    from ...command.home_actions import HomeActions
    from ..face.camera_source import open_source
    from ..face.local_face import _next_frame, _safe_console

    _safe_console()
    home = settings.home or {}
    cfg = GarageConfig.from_dict(home.get("garage"))
    cam = (home.get("cameras") or {}).get("garage") or {}
    try:
        detector = PlateDetector(PROJECT_ROOT / DETECTOR_MODEL, cfg.detect_conf)
        ocr = PlateOCR(PROJECT_ROOT / OCR_MODEL, PROJECT_ROOT / OCR_CONFIG)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    whitelist = PlateWhitelist(PROJECT_ROOT / cfg.plates_file)
    events_path = PROJECT_ROOT / cfg.events_file
    spoof_switch = AntiSpoofSwitch(PROJECT_ROOT / cfg.settings_file, cfg.anti_spoof)
    plane_cfg = PlaneCheckConfig.from_dict((home.get("garage") or {}).get("plane_check"))
    last_spoof_alert: dict[str, float] = {}
    voter = PlateVoter(cfg.window, cfg.min_votes, cfg.open_cooldown_seconds)
    actions = HomeActions(settings, dry_run=dry_run)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    feedback = {"text": "", "color": WHITE, "at": 0.0}
    lock = threading.Lock()
    log.info("Garage: %d biển số được phép (%s)%s", len(whitelist), whitelist.path, " [CHẠY THỬ]" if dry_run else "")

    def _set_feedback(text: str, color: tuple[int, int, int]) -> None:
        with lock:
            feedback.update(text=text, color=color, at=time.monotonic())

    def _open(plate: str, entry: AllowedPlate) -> None:
        outcome = actions.open_garage()
        log.info("Mở cửa garage cho %s (%s): %s", vn_plate.display(plate), entry.owner or "?", outcome.message)
        _set_feedback(f"MỞ CỬA GARAGE: {vn_plate.display(plate)} {entry.owner} - {outcome.message}",
                      GREEN if outcome.ok else ORANGE)
        append_event(events_path, {"time": time.time(), "plate": plate, "owner": entry.owner, "allowed": True,
                                   "opened": outcome.ok and outcome.sent, "message": outcome.message})
        if on_allowed:
            on_allowed(plate, entry)

    configured = (camera or str(cam.get("camera", "auto"))).lower()
    index = int(cam.get("index", 0)) if camera_index is None else camera_index
    # RealSense cho garage: cấu hình chung (face.local.realsense) + ghi đè riêng (cameras.garage.realsense)
    rs_cfg = {**((settings.face.get("local") or {}).get("realsense") or {}), **(cam.get("realsense") or {})}

    def _open_camera(spoof_on: bool):
        """auto: chống giả mạo BẬT -> D455 (có độ sâu), TẮT -> webcam. D455 lỗi -> tạm dùng webcam."""
        kind = garage_camera_kind(configured, spoof_on)
        waiting = np.zeros((480, 848, 3), np.uint8)
        put_text(waiting, f"Đang mở {'RealSense D455' if kind == 'realsense' else 'webcam'} cho Garage...",
                 (24, 240), WHITE, 0.8)
        cv2.imshow(WINDOW, waiting)
        cv2.waitKey(1)
        try:
            src = open_source(kind, index, rs_cfg, webcam=cam)
        except RuntimeError as exc:
            if kind != "realsense" or configured == "realsense":
                raise
            log.warning("Không mở được RealSense (%s) -> dùng webcam, KHÔNG có độ sâu: sẽ không mở cửa "
                        "khi chống giả mạo đang bật", exc)
            src = open_source("webcam", index, rs_cfg, webcam=cam)
        log.info("Camera Garage: %s | chống giả mạo (mặt phẳng): %s%s", src.name,
                 "BẬT" if spoof_on else "TẮT",
                 " - camera KHÔNG có độ sâu: sẽ không mở cửa cho xe nào" if spoof_on and not src.has_depth else "")
        return src, kind

    try:
        source, source_kind = _open_camera(spoof_switch.enabled)
    except RuntimeError as exc:
        cv2.destroyAllWindows()
        raise SystemExit(f"{exc}\n-> Kiểm tra camera Garage (config.yaml home.cameras.garage).") from exc
    # (hộp biển số trên khung gốc, màu, nhãn, độ dày viền, cỡ chữ)
    Annotation = tuple[PlateBox, tuple[int, int, int], str, int, float]

    def _spoof_alert(plate: str, check: PlaneResult) -> None:
        now = time.monotonic()
        if now - last_spoof_alert.get(plate, -1e9) < cfg.spoof_alert_seconds:
            return
        last_spoof_alert[plate] = now
        if check.reason == "FLAT":
            log.warning("Nghi giả mạo biển số %s: %s (lệch mặt phẳng %.0f%%)", vn_plate.display(plate),
                        check.message, check.offplane_ratio * 100)
            _set_feedback(f"NGHI GIẢ MẠO: {vn_plate.display(plate)} - {check.message}", RED)
            append_event(events_path, {"time": time.time(), "plate": plate, "owner": "", "allowed": False,
                                       "opened": False, "spoof": True, "message": check.message})
        else:  # không đo được độ sâu: chỉ nhắc, không coi là giả mạo
            _set_feedback(f"{vn_plate.display(plate)}: {check.message} - chưa mở cửa", ORANGE)

    def _analyze(frame_full: Any, frame_no: int, spoof_on: bool) -> list[Annotation]:
        """Tìm biển + đọc chữ (+ chống giả mạo) + bỏ phiếu trên khung GỐC. Chạy ở luồng nền."""
        frame, depth = frame_full.color, frame_full.depth
        now = time.monotonic()
        min_w = cfg.min_plate_width * frame.shape[1] / 640.0
        boxes = detect_plates(detector, frame, cfg, frame_no)[:3]
        big = [b for b in boxes if b.width >= min_w]
        readings = ocr.read([_crop(frame, b) for b in big])
        notes: list[Annotation] = [(b, GRAY, "xa quá", 1, 0.45) for b in boxes if b.width < min_w]
        plates: list[str] = []
        for b, reading in zip(big, readings):
            plate = accept_reading(reading, cfg)
            check: PlaneResult | None = None
            if plate and spoof_on:
                check = PlaneResult(False, "NO_DEPTH_CAMERA") if depth is None \
                    else check_plate_plane(depth, b, plane_cfg)
            if plate and check is not None and not check.real:
                # không được bỏ phiếu -> không bao giờ mở cửa; vẫn hiện để biết lý do
                _spoof_alert(plate, check)
                extra = f" {check.offplane_ratio * 100:.0f}%" if check.reason == "FLAT" else ""
                notes.append((b, RED if check.reason in ("FLAT", "NO_DEPTH") else ORANGE,
                              f"{vn_plate.display(plate)} | {check.short}{extra}", 2, 0.6))
                continue
            if plate:
                plates.append(plate)
                allowed = whitelist.match(plate, cfg.max_edit_distance)
                color = GREEN if allowed else RED
                label = f"{vn_plate.display(plate)} [{min(voter.votes(plate) + 1, cfg.min_votes)}/{cfg.min_votes}]"
                if allowed and allowed.owner:
                    label += f" {allowed.owner}"
                if check is not None:
                    label += f" | 3D {check.offplane_ratio * 100:.0f}%"
            else:
                color, label = ORANGE, f"? {reading.text} ({reading.min_conf:.2f})"
            notes.append((b, color, label, 2, 0.6))

        for plate in voter.update(plates, now):
            entry = whitelist.match(plate, cfg.max_edit_distance)
            if entry is not None:
                _set_feedback(f"Xe được phép: {vn_plate.display(plate)} - đang mở cửa...", ORANGE)
                executor.submit(_open, plate, entry)
            else:
                log.warning("Biển số lạ trước garage: %s", vn_plate.display(plate))
                _set_feedback(f"Biển số lạ: {vn_plate.display(plate)} (không mở cửa)", RED)
                append_event(events_path, {"time": time.time(), "plate": plate, "owner": "", "allowed": False,
                                           "opened": False, "message": "Không có trong danh sách"})
        return notes

    # Hiển thị camera ở tốc độ đầy đủ; nhận diện chạy ở luồng riêng trên khung MỚI NHẤT, xong lượt này
    # mới nhận khung tiếp theo -> hình không bị giật dù nhận diện chậm hơn camera (khung bỏ qua không xếp hàng).
    analyzer = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="plate-analyzer")
    pending: concurrent.futures.Future | None = None
    notes: list[Annotation] = []
    frame_no, last_reload = 0, time.monotonic()
    fps_t0, fps_n, fps = time.monotonic(), 0, 0.0
    ai_n, ai_fps = 0, 0.0
    try:
        while True:
            if garage_camera_kind(configured, spoof_switch.enabled) != source_kind:
                # vừa bật / tắt chống giả mạo -> đổi camera (chờ lượt nhận diện đang chạy xong trước)
                if pending is not None:
                    concurrent.futures.wait([pending])
                    pending = None
                old, source = source, None
                old.close()
                try:
                    source, source_kind = _open_camera(spoof_switch.enabled)
                except RuntimeError as exc:
                    raise SystemExit(f"{exc}\n-> Kiểm tra camera Garage (config.yaml home.cameras.garage).") from exc
                notes = []
                voter.reset()  # không trộn phiếu của 2 camera khác nhau
            frame_full = _next_frame(source, mirror=False)  # KHÔNG lật ảnh: chữ trên biển sẽ bị ngược
            frame = frame_full.color
            now = time.monotonic()
            frame_no += 1
            if now - last_reload > 2.0:
                if whitelist.reload():
                    log.info("Đã cập nhật danh sách biển số: %d xe", len(whitelist))
                if spoof_switch.reload():  # bấm nút ở cửa sổ trung tâm
                    log.info("Chống giả mạo biển số: %s", "BẬT" if spoof_switch.enabled else "TẮT")
                last_reload = now
            if pending is not None and pending.done():
                try:
                    notes = pending.result()
                except Exception:  # lỗi 1 khung không được làm sập camera
                    log.exception("Lỗi nhận diện biển số")
                    notes = []
                pending = None
                ai_n += 1
            if pending is None:
                pending = analyzer.submit(_analyze, frame_full, frame_no, spoof_switch.enabled)

            fh, fw = frame.shape[:2]
            s = min(1.0, cfg.display_width / fw) if cfg.display_width > 0 else 1.0
            view = cv2.resize(frame, (int(fw * s), int(fh * s)), interpolation=cv2.INTER_AREA) if s < 1.0 \
                else frame.copy()
            for b, color, label, thick, scale in notes:
                p1, p2 = (int(b.x1 * s), int(b.y1 * s)), (int(b.x2 * s), int(b.y2 * s))
                cv2.rectangle(view, p1, p2, color, thick)
                put_text(view, label, (p1[0], max(18, p1[1] - 8)), color, scale)

            fps_n += 1
            if now - fps_t0 >= 1.0:
                fps, ai_fps = fps_n / (now - fps_t0), ai_n / (now - fps_t0)
                fps_t0, fps_n, ai_n = now, 0, 0
            lines = [f"Garage | {len(whitelist)} xe được phép | {fps:.0f} FPS (nhận diện {ai_fps:.0f}/s) | {source.name}"
                     + (" | CHẠY THỬ" if dry_run else "")] + ([] if app_ui() else ["Q: thoát"])
            if spoof_switch.enabled and not source.has_depth:
                spoof_line = ("Chống giả mạo: BẬT nhưng camera KHÔNG có độ sâu -> không mở cửa", ORANGE)
            elif spoof_switch.enabled:
                spoof_line = ("Chống giả mạo (mặt phẳng): BẬT", GREEN)
            else:
                spoof_line = ("Chống giả mạo: TẮT - chế độ demo", ORANGE)
            if not app_ui():  # chạy từ app: phím A là nút trong app
                spoof_line = (spoof_line[0] + ("  (A: tắt)" if spoof_switch.enabled else "  (A: bật)"),
                              spoof_line[1])
            for i, line in enumerate(lines):
                put_text(view, line, (10, 24 + 22 * i), WHITE, 0.55)
            if not app_ui():  # chạy từ app: chỉ giữ dòng trên cùng + khung biển số (trạng thái là nút trong app)
                put_text(view, spoof_line[0], (10, 24 + 22 * len(lines)), spoof_line[1], 0.55)
                with lock:
                    if feedback["text"] and now - feedback["at"] < 5.0:
                        put_text(view, feedback["text"], (10, view.shape[0] - 16), feedback["color"], 0.7)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("a"), ord("A")):
                spoof_switch.set(not spoof_switch.enabled)
                log.info("Chống giả mạo biển số: %s (phím A)", "BẬT" if spoof_switch.enabled else "TẮT")
                _set_feedback(f"Chống giả mạo: {'BẬT' if spoof_switch.enabled else 'TẮT'}",
                              GREEN if spoof_switch.enabled else ORANGE)
    finally:
        analyzer.shutdown(wait=True)
        if source is not None:
            source.close()
        executor.shutdown(wait=True)
        cv2.destroyAllWindows()
