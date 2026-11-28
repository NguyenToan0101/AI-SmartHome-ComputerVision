"""Trung tâm camera cho app Hesta (qua API, không cần cửa sổ tkinter).

Dùng lại đúng cách chạy của cửa sổ trung tâm (`app/launcher.py`): mỗi camera là một tiến trình
`python -m app.main --mode ...`; hai nút dùng chung một camera vật lý thì bật nút này sẽ tự dừng nút kia.

Lưu ý: cửa sổ trung tâm và API là hai nơi quản lý tiến trình riêng. Dùng một trong hai để bật / tắt camera,
nếu không hai bên có thể cùng mở một camera (bên mở sau sẽ báo lỗi không mở được camera).
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections import deque
from typing import Any

from .config import PROJECT_ROOT, Settings

log = logging.getLogger("perception.hub")

ENROLL_KEY = "enroll"
ENROLL_CAMERAS = ("front_door", "kid_room")
LOG_LINES = 200

# Nút trong app thay cho phím trên cửa sổ camera (Q = nút dừng AI của app).
# ``toggle``: nút bật / tắt -> status() trả thêm ``on`` để app tô màu nút đang BẬT.
# ``offline``: bấm được cả khi camera chưa chạy AI (hub tự đổi cài đặt, không gửi phím cho tiến trình).
MODE_ACTIONS: dict[str, list[dict[str, Any]]] = {
    "door": [{"key": "d", "label": "Độ sâu / hồng ngoại", "toggle": True},
             {"key": "u", "label": "Thông báo người lạ", "toggle": True, "offline": True}],
    "study": [{"key": "d", "label": "Độ sâu / hồng ngoại", "toggle": True}],
    "face-local": [{"key": "r", "label": "Đăng ký lại ngay"}],
    "garage": [{"key": "a", "label": "Chống giả mạo", "toggle": True}],
    # Số phút cho phép chỉnh ở màn "Giám sát con" (phím +/-/[/] vẫn dùng được trên cửa sổ camera).
    "tv": [{"key": "g", "label": "Giám sát", "toggle": True}],
}
DOOR_NOTIFY_KEY = "u"
STOP_WAIT_SECONDS = 6.0


class HubError(Exception):
    """Lỗi do người dùng (sai tên camera, thiếu khuôn mặt...) -> API trả 4xx."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


class CameraHub:
    def __init__(self, settings: Settings, python: str = sys.executable, preview: Any = None):
        from .launcher import MODE_INFO, camera_configs

        self.settings = settings
        self.python = python
        self.cameras = camera_configs(settings)
        self.mode_info = MODE_INFO
        self.procs: dict[str, Any] = {}
        self.logs: dict[str, deque[str]] = {}
        self.started_at: dict[str, float] = {}
        self.last_exit: dict[str, dict[str, Any]] = {}
        self.extra: dict[str, dict[str, Any]] = {}  # child / dryRun / tên người đăng ký đang dùng
        # Camera AI bị dừng để nhường D455 cho việc đăng ký khuôn mặt -> bật lại khi đăng ký xong
        self._resume_after_enroll: list[tuple[str, dict[str, Any]]] = []
        self._out: queue.Queue = queue.Queue()
        self._lock = threading.RLock()
        self._realsense: tuple[float, bool] | None = None
        self.preview = preview  # PreviewHub của API (xem trực tiếp khi chưa bật AI), trả camera trước khi bật AI
        threading.Thread(target=self._drain, name="hub-drain", daemon=True).start()

    # ------------------------------------------------------------------ trạng thái

    def realsense_present(self, max_age: float = 5.0) -> bool:
        cached = self._realsense
        if cached and time.monotonic() - cached[0] < max_age:
            return cached[1]
        try:
            from .perception.face.camera_source import realsense_available

            present = bool(realsense_available())
        except Exception:  # noqa: BLE001 - thiếu pyrealsense2 / lỗi driver = coi như không có
            present = False
        self._realsense = (time.monotonic(), present)
        return present

    def _garage_spoof_on(self) -> bool:
        from .perception.plate.anti_spoof import AntiSpoofSwitch
        from .perception.plate.garage import GarageConfig

        cfg = GarageConfig.from_dict((self.settings.home or {}).get("garage"))
        return AntiSpoofSwitch(PROJECT_ROOT / cfg.settings_file, cfg.anti_spoof).enabled

    def _source_key(self, cam: dict[str, Any]) -> str:
        from .launcher import source_key

        return source_key(cam, self.realsense_present(), self._garage_spoof_on())

    @staticmethod
    def source_label(source: str) -> str:
        if source == "realsense":
            return "RealSense D455"
        return f"Webcam số {source.split(':', 1)[1]}" if source.startswith("webcam:") else source

    @staticmethod
    def _frame_ready(key: str) -> bool:
        from .live_frames import ready_path

        return ready_path(PROJECT_ROOT, key).exists()

    def send_key(self, key: str, ch: str) -> dict[str, Any]:
        from .live_frames import send_key

        mode = self.status(key)["mode"]
        action = next((a for a in MODE_ACTIONS.get(mode, []) if a["key"] == ch), None)
        if action is None:
            raise HubError(f"Chế độ này không có nút '{ch}'", 422)
        if mode == "door" and ch == DOOR_NOTIFY_KEY:
            switch = self._door_notify()
            switch.set(not switch.enabled)
            log.info("Thông báo người lạ (cửa chính): %s", "BẬT" if switch.enabled else "TẮT")
            return {"ok": True, "on": switch.enabled}
        if not self.running(key):
            raise HubError("Camera này chưa chạy AI", 409)
        send_key(PROJECT_ROOT, key, ch)
        return {"ok": True}

    @staticmethod
    def _door_notify() -> Any:
        from .perception.face.door import notify_unknown_switch

        return notify_unknown_switch(PROJECT_ROOT)

    def _monitor_active(self) -> bool:
        from .tv.watch import LEGACY_AWAY_FILE, MONITOR_FILE, MonitorMode

        cfg = (self.settings.home or {}).get("tv") or {}
        default_min = float(cfg.get("default_alert_minutes", 30))
        return MonitorMode(PROJECT_ROOT / MONITOR_FILE, default_min,
                           float(cfg.get("default_computer_alert_minutes", default_min)),
                           legacy_path=PROJECT_ROOT / LEGACY_AWAY_FILE).active

    def _toggle_on(self, key: str, mode: str, ch: str, running: bool) -> bool:
        """Trạng thái BẬT / TẮT hiện tại của nút ``ch`` (lỗi đọc file = coi như TẮT)."""
        from .live_frames import read_toggles

        try:
            if ch == DOOR_NOTIFY_KEY and mode == "door":
                return self._door_notify().enabled
            if ch == "a" and mode == "garage":
                return self._garage_spoof_on()
            if ch == "g" and mode == "tv":
                return self._monitor_active()
            return running and read_toggles(PROJECT_ROOT, key).get(ch, False)
        except Exception:  # noqa: BLE001 - không làm hỏng API trạng thái camera
            log.debug("Không đọc được trạng thái nút %s/%s", key, ch, exc_info=True)
            return False

    def _actions(self, key: str, mode: str, running: bool) -> list[dict[str, Any]]:
        return [{**a, "on": self._toggle_on(key, mode, a["key"], running)} if a.get("toggle") else dict(a)
                for a in MODE_ACTIONS.get(mode, [])]

    def running(self, key: str) -> bool:
        proc = self.procs.get(key)
        return bool(proc and proc.running)

    def status(self, key: str, log_lines: int = 0) -> dict[str, Any]:
        if key == ENROLL_KEY:
            cam = self.procs[key].cam if key in self.procs else self.cameras[ENROLL_CAMERAS[0]]
            name, mode = "Đăng ký khuôn mặt", "face-local"
        else:
            if key not in self.cameras:
                raise HubError(f"Không có camera '{key}'", 404)
            cam = self.cameras[key]
            name, mode = str(cam.get("name", key)), str(cam.get("mode", ""))
        source = self._source_key(cam)
        running = self.running(key)
        out: dict[str, Any] = {
            "key": key, "name": name, "mode": mode, "purpose": self.mode_info.get(mode, ""),
            "camera": str(cam.get("camera", "auto")), "index": int(cam.get("index", 0)),
            "source": source, "sourceLabel": self.source_label(source),
            "running": running, "startedAt": self.started_at.get(key) if running else None,
            "lastExit": self.last_exit.get(key), **({"options": self.extra[key]} if key in self.extra else {}),
            # AI đã tải xong model và có khung hình đầu tiên (app tắt hiệu ứng loading)
            "ready": running and self._frame_ready(key),
            "actions": self._actions(key, mode, running),
        }
        busy_by = [k for k, p in self.procs.items() if k != key and p.running and p.cam
                   and self._source_key(p.cam) == source]
        out["sharedWithRunning"] = busy_by
        if log_lines:
            out["log"] = list(self.logs.get(key, ()))[-log_lines:]
        return out

    def all_status(self) -> list[dict[str, Any]]:
        from .launcher import CAMERA_ORDER

        return [self.status(k) for k in CAMERA_ORDER]

    def source_of(self, key: str) -> str:
        if key == ENROLL_KEY:
            cam = self.procs[key].cam if key in self.procs else self.cameras[ENROLL_CAMERAS[0]]
        elif key in self.cameras:
            cam = self.cameras[key]
        else:
            raise HubError(f"Không có camera '{key}'", 404)
        return self._source_key(cam)

    def running_on(self, source: str) -> str | None:
        """Camera (nút) đang chạy AI trên camera vật lý ``source``, nếu có."""
        for k, p in self.procs.items():
            if p.running and p.cam and self._source_key(p.cam) == source:
                return k
        return None

    # ------------------------------------------------------------------ bật / tắt

    def start(self, key: str, child: str | None = None, dry_run: bool = False) -> dict[str, Any]:
        from .launcher import build_command

        if key not in self.cameras:
            raise HubError(f"Không có camera '{key}'", 404)
        cam = self.cameras[key]
        if self.running(key):
            return self.status(key)
        if cam["mode"] in ("door", "study") and not self._has_faces():
            raise HubError("Chưa có ai đăng ký khuôn mặt. Đăng ký khuôn mặt trước khi bật camera này.")
        self._launch(key, str(cam["name"]), build_command(cam, dry_run, child, python=self.python), cam)
        self.extra[key] = {k: v for k, v in (("child", child), ("dryRun", dry_run)) if v}
        return self.status(key)

    def enroll(self, name: str, camera_key: str = "front_door", overwrite: bool = False) -> dict[str, Any]:
        from .launcher import enroll_command

        name = (name or "").strip()
        if not name:
            raise HubError("Vui lòng nhập tên người cần đăng ký", 422)
        if camera_key not in ENROLL_CAMERAS:
            raise HubError(f"Camera đăng ký phải là một trong {list(ENROLL_CAMERAS)}", 422)
        if self.running(ENROLL_KEY):
            raise HubError("Đang đăng ký một khuôn mặt khác, đợi xong rồi thử lại", 423)
        cam = self.cameras[camera_key]
        self._launch(ENROLL_KEY, f"Đăng ký khuôn mặt ({name})",
                     enroll_command(cam, name, overwrite, python=self.python), cam)
        self.extra[ENROLL_KEY] = {"name": name, "camera": camera_key}
        return self.status(ENROLL_KEY)

    def stop(self, key: str, wait: bool = True) -> dict[str, Any]:
        if key != ENROLL_KEY and key not in self.cameras:
            raise HubError(f"Không có camera '{key}'", 404)
        proc = self.procs.get(key)
        if proc and proc.running:
            self._log(key, "Đang dừng...")
            proc.stop()
            if wait:
                self._wait_stopped(proc)
        if self.preview is not None and proc is not None and proc.cam:
            self.preview.unhold(self._source_key(proc.cam))  # xem trực tiếp lại được ngay
        return self.status(key)

    def stop_all(self, wait: bool = False) -> None:
        """Dừng mọi camera. ``wait``: chờ tắt hẳn, quá hạn thì kill (khi tắt API, không để tiến trình AI chạy
        mồ côi giữ RealSense D455)."""
        procs = [p for p in self.procs.values() if p.running]
        for proc in procs:
            proc.stop()
        if not wait:
            return
        for proc in procs:
            self._wait_stopped(proc)
            if proc.running and proc.proc is not None:
                try:
                    proc.proc.kill()
                except OSError:
                    pass

    def _launch(self, key: str, title: str, cmd: list[str], cam: dict[str, Any]) -> None:
        from .launcher import CameraProcess, child_env

        with self._lock:
            wanted = self._source_key(cam)
            stopped = []
            for other_key, other in list(self.procs.items()):
                if other_key != key and other.running and other.cam and self._source_key(other.cam) == wanted:
                    self._log(other_key, f"Dùng chung camera với {title} -> dừng")
                    other.stop()
                    self._wait_stopped(other)
                    stopped.append(other_key)
            if key == ENROLL_KEY:
                self._resume_after_enroll = [(k, dict(self.extra.get(k, {}))) for k in stopped if k != ENROLL_KEY]
            if self.preview is not None:
                # nhường camera và không cho luồng xem trực tiếp mở lại trong lúc tiến trình AI khởi động
                self.preview.release(wanted, hold_seconds=12.0)
            from .live_frames import ENV_KEY, frame_path, ready_path

            from .live_frames import toggles_path

            for old in (frame_path(PROJECT_ROOT, key), ready_path(PROJECT_ROOT, key), toggles_path(PROJECT_ROOT, key)):
                try:  # không hiện khung hình cũ của lần trước
                    old.unlink(missing_ok=True)
                except PermissionError:  # Windows: luồng xem đang đọc file, tiến trình mới sẽ ghi đè
                    pass
            env = {**child_env(cam), ENV_KEY: key, "PERCEPTION_APP_UI": "1"}
            proc = CameraProcess(key, title, cmd, env, self._out, cam)
            self.logs[key] = deque(maxlen=LOG_LINES)
            self._log(key, f"Bật {title}: {' '.join(cmd[1:])}")
            try:
                proc.start()
            except OSError as exc:
                raise HubError(f"Không chạy được {title}: {exc}", 500) from exc
            self.procs[key] = proc
            self.started_at[key] = time.time()
            self.last_exit.pop(key, None)
            log.info("Bật %s", title)

    @staticmethod
    def _wait_stopped(proc: Any) -> None:
        deadline = time.monotonic() + STOP_WAIT_SECONDS
        while proc.running and time.monotonic() < deadline:
            time.sleep(0.05)

    # ------------------------------------------------------------------ nhật ký

    def _log(self, key: str, text: str) -> None:
        self.logs.setdefault(key, deque(maxlen=LOG_LINES)).append(f"{time.strftime('%H:%M:%S')} {text}")

    def _drain(self) -> None:
        while True:
            kind, key, payload = self._out.get()
            if kind == "line":
                self.logs.setdefault(key, deque(maxlen=LOG_LINES)).append(str(payload))
            elif kind == "exit":
                self.last_exit[key] = {"code": payload, "at": time.time()}
                self._log(key, "Đã dừng" + (f" (mã {payload})" if payload not in (0, None) else ""))
                if key == ENROLL_KEY and self._resume_after_enroll:
                    resume, self._resume_after_enroll = self._resume_after_enroll, []
                    threading.Thread(target=self._resume, args=(resume,), daemon=True).start()

    # ------------------------------------------------------------------ khuôn mặt

    def _resume(self, items: list[tuple[str, dict[str, Any]]]) -> None:
        """Bật lại camera AI đã nhường D455 cho việc đăng ký (nạp lại danh sách khuôn mặt mới)."""
        for key, opts in items:
            try:
                self.start(key, child=opts.get("child"), dry_run=bool(opts.get("dryRun")))
                log.info("Bật lại %s sau khi đăng ký khuôn mặt", key)
            except Exception:  # noqa: BLE001 - không làm chết luồng nhật ký
                log.exception("Không bật lại được %s", key)

    def _has_faces(self) -> bool:
        from .perception.face import service as face_service
        from .perception.face.local_face import LOCAL_GALLERY

        return len(face_service.build_gallery(self.settings, LOCAL_GALLERY)) > 0
