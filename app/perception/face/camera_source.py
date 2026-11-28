"""Nguồn khung hình cho Face AI / Garage: webcam thường hoặc Intel RealSense D455.

- ``WebcamSource``: chỉ có ảnh màu (không chống giả mạo được).
- ``RealSenseSource``: ảnh màu + độ sâu (đã căn theo ảnh màu, đơn vị mét) + ảnh hồng ngoại trái (IR1).

Cả hai đọc camera ở **luồng riêng** và chỉ giữ khung hình MỚI NHẤT: vòng xử lý (nhận diện) không phải
chờ camera và không bao giờ xử lý khung cũ đã xếp hàng -> hình không bị trễ / "đơ" khi máy xử lý chậm
hơn tốc độ camera. Với RealSense, việc căn độ sâu theo ảnh màu cũng làm ở luồng này (chạy song song).

D455 cắm cổng USB 2 không đủ băng thông cho 3 luồng 848x480@30 -> tự hạ xuống 640x480@15 và báo.
``open_source(kind)`` chọn nguồn: ``auto`` = RealSense nếu cắm máy, ngược lại webcam.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol

import cv2
import numpy as np

log = logging.getLogger("perception.face.camera")


@dataclass(frozen=True)
class Frame:
    color: np.ndarray  # BGR uint8
    depth: np.ndarray | None = None  # float32 mét, căn theo ảnh màu, 0 = không đo được
    ir: np.ndarray | None = None  # uint8 xám (camera hồng ngoại trái), KHÔNG căn theo ảnh màu
    fx: float | None = None  # tiêu cự ngang của camera màu (pixel), để đổi kích thước px -> mét

    def flipped(self) -> "Frame":
        """Lật ngang như gương (ảnh màu, độ sâu và hồng ngoại cùng lật để vẫn khớp nhau)."""
        return replace(
            self,
            color=cv2.flip(self.color, 1),
            depth=None if self.depth is None else np.ascontiguousarray(self.depth[:, ::-1]),
            ir=None if self.ir is None else cv2.flip(self.ir, 1),
        )


class FrameSource(Protocol):
    name: str
    has_depth: bool
    has_ir: bool

    def read(self) -> Frame | None: ...

    def close(self) -> None: ...


class LatestFrameGrabber:
    """Luồng nền gọi ``grab()`` liên tục, chỉ giữ khung mới nhất.

    ``read()`` trả về khung MỚI hơn khung đã trả lần trước (chờ tối đa ``timeout`` giây), None nếu
    camera không gửi khung nào trong thời gian đó."""

    def __init__(self, grab: Callable[[], Frame | None], name: str = "camera-grabber"):
        self._grab = grab
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0
        self._read_seq = 0
        self._stop = threading.Event()
        self.error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._grab()
            except Exception as exc:  # camera rút ra / lỗi driver: báo cho read()
                self.error = exc
                log.warning("Lỗi đọc camera: %s", exc)
                time.sleep(0.2)
                continue
            if frame is None:
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> Frame | None:
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq or self._stop.is_set(), timeout):
                return None
            self._read_seq = self._seq
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3)


class WebcamSource:
    has_depth = False
    has_ir = False

    def __init__(self, index: int = 0, width: int = 0, height: int = 0, fps: int = 0):
        """width/height/fps = 0: giữ mặc định của driver (thường 640x480)."""
        self.name = f"Webcam #{index}"
        self.index = index
        self.size: tuple[int, int] | None = None  # độ phân giải thật (chỉ biết khi có đặt width/height)
        # CAP_DSHOW mở webcam trên Windows nhanh hơn nhiều so với backend mặc định (MSMF).
        # Nhưng khi đặt độ phân giải cao, DSHOW hay bỏ qua yêu cầu MJPG và rơi về YUY2 thô
        # (đo thực tế: 1080p chỉ 5 FPS) -> dùng MSMF (tự chọn định dạng nén: 1080p@60, 4K@30 đủ FPS).
        high_res = width > 0 and height > 0
        if _is_windows() and high_res and hasattr(cv2, "CAP_MSMF"):
            backend = cv2.CAP_MSMF
        elif _is_windows() and hasattr(cv2, "CAP_DSHOW"):
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Không mở được webcam index {index} (kiểm tra FACE_CAMERA_INDEX / CAMERA_INDEX)")
        if high_res:
            # Độ phân giải cao (1080p / 4K) qua USB chỉ chạy đủ FPS khi nén MJPG (YUY2 thô quá nặng).
            # Phải đặt FOURCC TRƯỚC kích thước, nếu không driver giữ định dạng cũ và từ chối độ phân giải cao.
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps > 0:
                self._cap.set(cv2.CAP_PROP_FPS, fps)
            got_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            got_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            got_fps = self._cap.get(cv2.CAP_PROP_FPS)
            self.size = (got_w, got_h)
            if (got_w, got_h) != (width, height):
                log.info("Webcam #%d không hỗ trợ %dx%d -> %dx%d", index, width, height, got_w, got_h)
            log.info("Webcam #%d: %dx%d @ %.0f FPS", index, got_w, got_h, got_fps)
            self.name = f"Webcam #{index} {got_w}x{got_h}"
        self._grabber = LatestFrameGrabber(self._grab, "webcam-grabber")

    def _grab(self) -> Frame | None:
        ok, frame = self._cap.read()
        if not ok:
            time.sleep(0.01)
            return None
        return Frame(frame)

    def read(self) -> Frame | None:
        return self._grabber.read()

    def close(self) -> None:
        self._grabber.stop()
        self._cap.release()


def _is_windows() -> bool:
    import os

    return os.name == "nt"


def realsense_available() -> bool:
    """pyrealsense2 đã cài và có ít nhất 1 camera RealSense đang cắm."""
    try:
        import pyrealsense2 as rs
    except ImportError:
        return False
    try:
        return len(rs.context().query_devices()) > 0
    except Exception:  # driver / USB lỗi
        return False


def realsense_profiles(width: int, height: int, fps: int, usb: str) -> list[tuple[int, int, int]]:
    """Các cấu hình thử lần lượt. USB 2.x: băng thông thấp -> 640x480@15 trước."""
    if usb.startswith("2"):
        candidates = [(640, 480, 15), (640, 480, 6)]
    else:
        candidates = [(width, height, fps), (640, 480, fps), (640, 480, 15)]
    return list(dict.fromkeys(candidates))


class RealSenseSource:
    has_depth = True

    def __init__(
        self,
        width: int = 848,
        height: int = 480,
        fps: int = 30,
        enable_ir: bool = True,
        emitter: bool = False,
        laser_power: float | None = None,
        serial: str | None = None,
        timeout_ms: int = 2000,
        spatial_filter: bool = False,
        temporal_filter: bool = True,
        busy_wait_seconds: float = 10.0,
    ):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("Chưa cài pyrealsense2: pip install pyrealsense2") from exc
        self._rs = rs
        self._timeout_ms = timeout_ms
        self.has_ir = enable_ir
        t0 = time.monotonic()

        devices = list(rs.context().query_devices())
        if serial:
            devices = [d for d in devices if d.get_info(rs.camera_info.serial_number) == serial]
        if not devices:
            raise RuntimeError("Không thấy camera RealSense nào (No device connected)")
        dev = devices[0]
        self.usb = dev.get_info(rs.camera_info.usb_type_descriptor) \
            if dev.supports(rs.camera_info.usb_type_descriptor) else ""
        if self.usb.startswith("2"):
            log.warning("D455 đang cắm cổng USB %s: KHÔNG đủ băng thông cho 848x480@30 -> dùng 640x480@15. "
                        "Cắm vào cổng USB 3 (cổng xanh / USB-C 3.x) bằng cáp USB 3 để mượt hơn.", self.usb)

        self._pipe = rs.pipeline()
        last_error: Exception | None = None
        profile = None
        # D455 vừa được tiến trình khác / luồng xem trực tiếp trả lại có thể còn "busy" vài giây khi driver
        # đóng pipeline -> chờ và thử lại thay vì báo lỗi ngay.
        busy_deadline = time.monotonic() + busy_wait_seconds
        while profile is None:
            busy = False
            for w, h, f in realsense_profiles(width, height, fps, self.usb):
                cfg = rs.config()
                cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
                cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, f)
                cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, f)
                if enable_ir:
                    cfg.enable_stream(rs.stream.infrared, 1, w, h, rs.format.y8, f)
                try:
                    profile = self._pipe.start(cfg)
                    self.mode = (w, h, f)
                    break
                except RuntimeError as exc:
                    last_error = exc
                    if "busy" in str(exc).lower():
                        busy = True
                        break  # profile khác cũng sẽ busy: chờ camera được trả rồi thử lại từ đầu
                    log.warning("RealSense không chạy được %dx%d@%d: %s", w, h, f, exc)
            if profile is not None or not busy or time.monotonic() >= busy_deadline:
                break
            log.info("RealSense đang bận (vừa được trả lại?) -> chờ rồi thử lại")
            time.sleep(0.7)
        if profile is None:
            raise RuntimeError(f"Không khởi động được RealSense: {last_error}")

        device = profile.get_device()
        usb_tag = f", USB {self.usb}" if self.usb else ""
        self.name = (f"{device.get_info(rs.camera_info.name)} {self.mode[0]}x{self.mode[1]}@{self.mode[2]}"
                     f"{usb_tag}")
        depth_sensor = device.first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)
        if laser_power is not None and depth_sensor.supports(rs.option.laser_power):
            depth_sensor.set_option(rs.option.laser_power, float(laser_power))

        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.fx = float(intr.fx)
        self._align = rs.align(rs.stream.color)
        # Bộ lọc spatial rất tốn CPU (hàng chục ms/khung) -> mặc định tắt; kiểm tra chống giả mạo đã
        # dùng trung vị nên chịu được nhiễu. Temporal rẻ, giữ lại.
        self._spatial = rs.spatial_filter() if spatial_filter else None
        self._temporal = rs.temporal_filter() if temporal_filter else None
        log.info("Đã mở %s trong %.1fs: depth scale %.5f, fx=%.1f, IR=%s, emitter=%s",
                 self.name, time.monotonic() - t0, self._depth_scale, self.fx, enable_ir, emitter)
        self._grabber = LatestFrameGrabber(self._grab, "realsense-grabber")

    def _grab(self) -> Frame | None:
        try:
            frames = self._pipe.wait_for_frames(self._timeout_ms)
        except RuntimeError as exc:  # timeout: USB chập chờn / băng thông thiếu
            log.warning("RealSense không trả khung hình trong %.1fs: %s", self._timeout_ms / 1000, exc)
            return None
        aligned = self._align.process(frames)
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if not color or not depth:
            return None
        if self._spatial is not None:
            depth = self._spatial.process(depth)
        if self._temporal is not None:
            depth = self._temporal.process(depth)
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * self._depth_scale
        ir = None
        if self.has_ir:
            ir_frame = frames.get_infrared_frame(1)
            if ir_frame:
                ir = np.asanyarray(ir_frame.get_data()).copy()
        return Frame(np.asanyarray(color.get_data()).copy(), depth_m, ir, self.fx)

    def read(self) -> Frame | None:
        return self._grabber.read(timeout=self._timeout_ms / 1000 + 0.5)

    def close(self) -> None:
        self._grabber.stop()
        try:
            self._pipe.stop()
        except RuntimeError:
            pass


def open_source(kind: str, webcam_index: int = 0, realsense: dict[str, Any] | None = None,
                webcam: dict[str, Any] | None = None) -> FrameSource:
    """kind: auto | realsense | webcam. ``webcam``: {width, height, fps} (bỏ trống = mặc định driver)."""
    kind = (kind or "auto").lower()
    if kind not in ("auto", "webcam", "realsense"):
        raise ValueError(f"camera không hợp lệ: {kind} (auto | realsense | webcam)")
    rs_cfg = realsense or {}
    if kind in ("realsense", "auto"):
        try:  # mở thẳng (không dò thiết bị 2 lần: mỗi lần dò trên Windows mất vài trăm ms)
            return RealSenseSource(
                width=int(rs_cfg.get("width", 848)),
                height=int(rs_cfg.get("height", 480)),
                fps=int(rs_cfg.get("fps", 30)),
                enable_ir=bool(rs_cfg.get("ir", True)),
                emitter=bool(rs_cfg.get("emitter", False)),
                laser_power=rs_cfg.get("laser_power"),
                serial=str(rs_cfg.get("serial") or "") or None,
                spatial_filter=bool(rs_cfg.get("spatial_filter", False)),
            )
        except RuntimeError as exc:
            if kind == "realsense":
                raise
            log.info("Không dùng được RealSense (%s) -> dùng webcam (KHÔNG có chống giả mạo)", exc)
    wc = webcam or {}
    return open_webcam(webcam_index, int(wc.get("width") or 0), int(wc.get("height") or 0), int(wc.get("fps") or 0))


def open_webcam(index: int, width: int = 0, height: int = 0, fps: int = 0, max_index: int = 5) -> WebcamSource:
    """Mở webcam theo số thứ tự. Có đặt độ phân giải mà camera ở số đó không chạy được (vd số thứ tự bị
    Windows đổi sau khi mở / đóng D455: camera màu của D455 chiếm số 0) -> dò các số khác, lấy camera
    chạy ĐÚNG độ phân giải đó; không có thì giữ camera ban đầu."""
    src = WebcamSource(index, width, height, fps)
    if not (width > 0 and height > 0) or src.size == (width, height):
        return src
    for i in range(max_index):
        if i == index:
            continue
        try:
            alt = WebcamSource(i, width, height, fps)
        except RuntimeError:
            continue
        if alt.size == (width, height):
            log.info("Webcam #%d chỉ chạy được %dx%d -> dùng webcam #%d (%dx%d)", index, *src.size, i, width, height)
            src.close()
            return alt
        alt.close()
    log.warning("Không webcam nào chạy được %dx%d -> dùng webcam #%d (%dx%d)", width, height, index, *src.size)
    return src
