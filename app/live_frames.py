"""Hình camera cho app Hesta (xem camera ngay trong app, không cần nhìn cửa sổ OpenCV trên máy tính).

Hai nguồn hình:

1. **Camera đang chạy AI** (tiến trình ``python -m app.main --mode ...`` do API bật): ``install_publisher`` bọc
   ``cv2.imshow`` nên mọi khung hình mà chế độ đó hiển thị (đã vẽ khung nhận diện, chữ trạng thái...) cũng được ghi
   ra ``data/live/<camera>.jpg`` (~10 hình/giây, ghi nguyên tử). Không phải sửa vòng lặp của từng chế độ.
2. **Camera chưa bật AI**: ``PreviewHub`` trong API tự mở camera (webcam hoặc RealSense D455) và giữ khung hình
   mới nhất. Camera tự đóng khi không còn ai xem vài giây, và được trả lại ngay khi một chế độ AI cần mở camera đó.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("perception.live")

LIVE_DIR = "data/live"
ENV_KEY = "PERCEPTION_LIVE_KEY"
ENV_DIR = "PERCEPTION_LIVE_DIR"
ENV_HEADLESS = "PERCEPTION_HEADLESS"
ENV_APP_UI = "PERCEPTION_APP_UI"
MAX_WIDTH = 960
JPEG_QUALITY = 72


def frame_path(root: Path, key: str) -> Path:
    return Path(root) / LIVE_DIR / f"{key}.jpg"


def ready_path(root: Path, key: str) -> Path:
    """Có file này = chế độ AI đã tải xong model và đang phát hình đều (app tắt hiệu ứng loading)."""
    return Path(root) / LIVE_DIR / f"{key}.ready"


def keys_path(root: Path, key: str) -> Path:
    """Phím do app gửi (nút trong app thay cho bàn phím trên cửa sổ camera)."""
    return Path(root) / LIVE_DIR / f"{key}.keys"


def toggles_path(root: Path, key: str) -> Path:
    """Trạng thái BẬT / TẮT các nút chỉ tiến trình AI biết (vd D = xem độ sâu / hồng ngoại) -> app tô màu nút."""
    return Path(root) / LIVE_DIR / f"{key}.toggles.json"


def read_toggles(root: Path, key: str) -> dict[str, bool]:
    import json

    try:
        data = json.loads(toggles_path(root, key).read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError):
        return {}
    return {str(k): bool(v) for k, v in data.items()} if isinstance(data, dict) else {}


def publish_toggles(states: dict[str, bool], key: str | None = None, root: Path | None = None) -> None:
    """Gọi trong tiến trình AI mỗi khi đổi trạng thái một nút. Không chạy từ app (không có PERCEPTION_LIVE_KEY)
    thì bỏ qua."""
    import json

    key = key or os.getenv(ENV_KEY)
    if not key:
        return
    if root is None:
        from .config import PROJECT_ROOT

        root = Path(os.getenv(ENV_DIR) or PROJECT_ROOT)
    try:
        write_atomic(toggles_path(root, key), json.dumps({k: bool(v) for k, v in states.items()}).encode("utf-8"))
    except OSError:
        log.debug("Không ghi được trạng thái nút", exc_info=True)


def app_ui() -> bool:
    """Camera được bật từ app: không ghi hướng dẫn phím (Q: thoát, A:, D:...) lên hình vì đã có nút trong app."""
    return os.getenv(ENV_APP_UI, "").lower() in ("1", "true", "yes")


def send_key(root: Path, key: str, ch: str) -> None:
    path = keys_path(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(ch)


class KeyInbox:
    """Đọc các phím app gửi tới (file ``data/live/<camera>.keys``), mỗi lần lấy một phím."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._queue: list[str] = []
        self.path.unlink(missing_ok=True)  # bỏ phím cũ của lần chạy trước

    def pop(self) -> int:
        if not self._queue:
            try:
                if self.path.stat().st_size > 0:
                    taking = self.path.with_suffix(".taking")
                    os.replace(self.path, taking)
                    self._queue.extend(taking.read_text(encoding="utf-8"))
                    taking.unlink(missing_ok=True)
            except OSError:
                return -1
        return ord(self._queue.pop(0)) if self._queue else -1


def encode_jpeg(img: Any, max_width: int = MAX_WIDTH, quality: int = JPEG_QUALITY) -> bytes | None:
    import cv2

    if img is None or getattr(img, "size", 0) == 0:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if max_width and w > max_width:
        img = cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    for _ in range(5):  # Windows: API đang đọc file -> thử lại ngay
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01)
    tmp.unlink(missing_ok=True)


# ====================================================================== 1. tiến trình AI: ghi khung hình


class FramePublisher:
    """Giữ khung hình mới nhất, luồng nền nén JPEG và ghi file (không làm chậm vòng lặp camera)."""

    # Màn hình chờ (đang mở camera) chỉ hiện 1-2 khung -> cần >= READY_FRAMES khung trong >= READY_SECONDS
    # mới coi là vòng lặp nhận diện đã chạy.
    READY_FRAMES = 5
    READY_SECONDS = 1.0

    def __init__(self, path: Path, fps: float = 10.0, ready_file: Path | None = None):
        self.path = Path(path)
        self.interval = 1.0 / max(1.0, fps)
        self.ready_file = Path(ready_file) if ready_file else None
        if self.ready_file:
            self.ready_file.unlink(missing_ok=True)
        self._latest: Any = None
        self._last_take = 0.0
        self._recent: list[float] = []
        self.ready = False
        self._cond = threading.Condition()
        threading.Thread(target=self._run, name="live-publisher", daemon=True).start()

    def offer(self, img: Any) -> None:
        now = time.monotonic()
        if now - self._last_take < self.interval:
            return
        self._last_take = now
        if not self.ready:
            self._recent = [t for t in self._recent if now - t < 3.0] + [now]
            if len(self._recent) >= self.READY_FRAMES and now - self._recent[0] >= self.READY_SECONDS:
                self.ready = True
                if self.ready_file:
                    self.ready_file.parent.mkdir(parents=True, exist_ok=True)
                    self.ready_file.touch()
        with self._cond:
            self._latest = img.copy()
            self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._latest is None:
                    self._cond.wait()
                img, self._latest = self._latest, None
            try:
                data = encode_jpeg(img)
                if data:
                    write_atomic(self.path, data)
            except Exception:  # noqa: BLE001 - không được làm chết camera
                log.debug("Không ghi được khung hình", exc_info=True)


def install_publisher(key: str | None = None, root: Path | None = None) -> FramePublisher | None:
    """Gọi đầu tiến trình camera. Có biến môi trường PERCEPTION_LIVE_KEY thì mọi cv2.imshow cũng ghi khung hình
    cho app; PERCEPTION_HEADLESS=1 thì không mở cửa sổ OpenCV trên máy tính (chỉ xem trong app)."""
    import cv2

    key = key or os.getenv(ENV_KEY)
    if not key:
        return None
    if root is None:
        from .config import PROJECT_ROOT

        root = Path(os.getenv(ENV_DIR) or PROJECT_ROOT)
    publisher = FramePublisher(frame_path(root, key), ready_file=ready_path(root, key))
    headless = os.getenv(ENV_HEADLESS, "").lower() in ("1", "true", "yes")
    original: Callable[..., Any] = cv2.imshow

    def imshow(winname: str, mat: Any) -> None:
        publisher.offer(mat)
        if not headless:
            original(winname, mat)

    cv2.imshow = imshow

    inbox = KeyInbox(keys_path(root, key))
    original_wait: Callable[..., Any] = cv2.waitKey

    def wait_key(delay: int = 0) -> int:
        pressed = original_wait(delay)
        if pressed is not None and pressed != -1:
            return pressed
        return inbox.pop()

    cv2.waitKey = wait_key
    log.info("Phát hình camera cho app: %s%s", publisher.path, " (không mở cửa sổ)" if headless else "")
    return publisher


# ====================================================================== 2. API: xem trực tiếp khi chưa bật AI


class _Preview:
    def __init__(self, source: str, opener: Callable[[str], Any]):
        self.source = source
        self.jpeg: bytes | None = None
        self.seq = 0
        self.error: str | None = None
        self.last_access = time.monotonic()
        self.created = time.monotonic()
        self._stop = threading.Event()
        self._opener = opener
        self.thread = threading.Thread(target=self._run, name=f"preview-{source}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            src = self._opener(self.source)
        except Exception as exc:  # noqa: BLE001 - camera bận / đã rút cáp
            self.error = str(exc) or exc.__class__.__name__
            log.info("Không mở được %s để xem trực tiếp: %s", self.source, self.error)
            return
        try:
            while not self._stop.is_set():
                frame = src.read()
                if frame is None:
                    continue
                data = encode_jpeg(frame.color)
                if data:
                    self.jpeg, self.seq = data, self.seq + 1
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            try:
                src.close()
            except Exception:  # noqa: BLE001
                pass

    def stop(self, wait: float = 4.0) -> None:
        self._stop.set()
        self.thread.join(wait)

    @property
    def alive(self) -> bool:
        return self.thread.is_alive()


def open_preview_source(source: str) -> Any:
    """source: 'webcam:<số>' hoặc 'realsense' (chỉ ảnh màu, không bật độ sâu / hồng ngoại cho nhẹ)."""
    from .perception.face.camera_source import RealSenseSource, WebcamSource

    if source == "realsense":
        # Cùng 848x480 (16:9) như các chế độ AI -> khung hình trong app không đổi kích thước khi bật / tắt AI.
        return RealSenseSource(width=848, height=480, fps=30, enable_ir=False, emitter=False, temporal_filter=False,
                               busy_wait_seconds=0)  # xem trực tiếp: camera đang chạy AI thì thôi, không chờ
    return WebcamSource(int(source.split(":", 1)[1]))


class _HeldPreview:
    jpeg = None
    seq = 0
    error = None
    alive = True


_HELD = _HeldPreview()


class PreviewHub:
    """Mỗi camera vật lý một luồng xem trực tiếp; tự đóng khi không ai xem ``idle_seconds`` giây."""

    def __init__(self, opener: Callable[[str], Any] = open_preview_source, idle_seconds: float = 8.0):
        self._opener = opener
        self.idle_seconds = idle_seconds
        self._previews: dict[str, _Preview] = {}
        self._holds: dict[str, float] = {}  # camera đang được nhường cho chế độ AI khởi động
        self._lock = threading.Lock()
        threading.Thread(target=self._reaper, name="preview-reaper", daemon=True).start()

    def get(self, source: str) -> Any:
        with self._lock:
            if self._holds.get(source, 0) > time.monotonic():
                return _HELD  # không mở lại camera trong lúc tiến trình AI đang mở nó
            p = self._previews.get(source)
            # Lỗi mở camera: thử lại sau 3 giây (camera có thể vừa được tiến trình khác trả lại).
            if p is None or (not p.alive and time.monotonic() - p.created > 3):
                p = _Preview(source, self._opener)
                self._previews[source] = p
            p.last_access = time.monotonic()
            return p

    def release(self, source: str, hold_seconds: float = 0.0) -> None:
        """Trả camera cho chế độ AI sắp mở nó; ``hold_seconds``: không tự mở lại trong khoảng đó (AI khởi động)."""
        with self._lock:
            if hold_seconds > 0:
                self._holds[source] = time.monotonic() + hold_seconds
            p = self._previews.pop(source, None)
        if p is not None:
            # Chờ luồng xem đóng hẳn camera (RealSense: đọc khung tối đa ~2,5 s + dừng pipeline) rồi mới cho
            # tiến trình AI mở; RealSense cần thêm chút thời gian để driver nhả thiết bị.
            p.stop(wait=10.0)
            time.sleep(1.0 if source == "realsense" else 0.3)

    def unhold(self, source: str) -> None:
        with self._lock:
            self._holds.pop(source, None)

    def release_all(self) -> None:
        for source in list(self._previews):
            self.release(source)

    def _reaper(self) -> None:
        while True:
            time.sleep(1.0)
            now = time.monotonic()
            with self._lock:
                idle = [s for s, p in self._previews.items() if now - p.last_access > self.idle_seconds]
                stale = [self._previews.pop(s) for s in idle]
            for p in stale:
                p.stop(wait=0)
