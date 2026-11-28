"""Cửa sổ trung tâm camera Hesta: 4 nút camera + quản lý khuôn mặt, giờ học / giờ chơi, biển số garage.

    .venv\\Scripts\\python.exe launcher.py

- Camera phòng khách -> nhận diện cử chỉ (python -m app.main --mode gesture)
- Camera cửa chính   -> nhận diện khuôn mặt, mở cửa chính (--mode door)
- Camera phòng con   -> nhận diện khuôn mặt, đếm thời gian học (--mode study)
- Camera Garage      -> nhận diện biển số, mở cửa garage (--mode garage)
- Camera giám sát    -> "Giám sát con chơi game, xem TV": có người xem TV / ngồi trước laptop, PC quá N phút
                        thì báo phụ huynh, phụ huynh tắt máy tính / TV từ xa (--mode tv)

Mỗi camera chạy thành 1 tiến trình riêng (model không gộp), log hiện ở tab "Nhật ký". Bấm lại nút
(hoặc Q trên cửa sổ camera) để dừng. Hai nút dùng chung 1 camera thì bật nút này sẽ tự dừng nút kia.
Tab "Phòng con": quy đổi giờ học -> giờ chơi, hết giờ tự gửi lệnh tắt TV / máy tính (cửa sổ này phải mở).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import messagebox, scrolledtext, simpledialog, ttk
from typing import Any, Callable

from .config import PROJECT_ROOT, Settings, load_settings

log = logging.getLogger("perception.launcher")

CAMERA_ORDER = ("living_room", "garage", "kid_room", "front_door", "tv_room")
DEFAULT_CAMERAS = {
    "living_room": {"name": "Camera phòng khách", "mode": "gesture", "camera": "webcam", "index": 0},
    "garage": {"name": "Camera Garage", "mode": "garage", "camera": "webcam", "index": 0},
    "kid_room": {"name": "Camera phòng con", "mode": "study", "camera": "auto", "index": 0},
    "front_door": {"name": "Camera cửa chính", "mode": "door", "camera": "auto", "index": 0},
    "tv_room": {"name": "Camera giám sát", "mode": "tv", "camera": "auto", "index": 0},
}
MODE_INFO = {
    "gesture": "Cử chỉ → điều khiển thiết bị",
    "door": "Khuôn mặt → mở cửa chính",
    "study": "Khuôn mặt → đếm giờ học của con",
    "garage": "Biển số → mở cửa garage",
    "tv": "Giám sát con chơi game, xem TV",
}
DEVICE_CHOICES = (("tv", "TV"), ("computer", "Máy tính"))


# ====================================================================== phần thuần (có test)

def camera_configs(settings: Settings) -> dict[str, dict[str, Any]]:
    cams = (settings.home or {}).get("cameras") or {}
    return {key: {**DEFAULT_CAMERAS[key], **(cams.get(key) or {})} for key in CAMERA_ORDER}


def source_key(cam: dict[str, Any], realsense_present: bool, garage_spoof_on: bool = False) -> str:
    """Thiết bị vật lý mà nút camera sẽ mở (2 nút cùng khoá = không chạy cùng lúc được)."""
    kind = str(cam.get("camera", "webcam")).lower()
    index = int(cam.get("index", 0))
    if cam.get("mode") == "garage" and kind == "auto":  # garage: chống giả mạo BẬT -> D455, TẮT -> webcam
        kind = "realsense" if garage_spoof_on else "webcam"
    if kind == "realsense" or (kind == "auto" and realsense_present):
        return "realsense"
    return f"webcam:{index}"


def build_command(cam: dict[str, Any], dry_run: bool = False, child: str | None = None,
                  python: str = sys.executable) -> list[str]:
    mode = str(cam["mode"])
    cmd = [python, "-m", "app.main", "--mode", mode]
    cmd += ["--camera", str(cam.get("camera", "auto")), "--camera-index", str(int(cam.get("index", 0)))]
    if mode == "study" and child:
        cmd += ["--child", child]
    if dry_run and mode in ("gesture", "door", "garage"):
        cmd.append("--dry-run")
    return cmd


def enroll_command(cam: dict[str, Any], name: str, overwrite: bool, python: str = sys.executable) -> list[str]:
    kind = str(cam.get("camera", "auto"))
    cmd = [python, "-m", "app.main", "--mode", "face-local", "--enroll-only", "--name", name,
           "--camera", kind if kind in ("auto", "realsense", "webcam") else "auto",
           "--camera-index", str(int(cam.get("index", 0)))]
    if overwrite:
        cmd.append("--yes")
    return cmd


def child_env(cam: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    index = str(int(cam.get("index", 0)))
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", CAMERA_INDEX=index, FACE_CAMERA_INDEX=index)
    return env


# ====================================================================== tiến trình camera

class CameraProcess:
    """Một tiến trình `python -m app.main --mode ...`; stdout được đẩy vào hàng đợi của cửa sổ."""

    def __init__(self, key: str, title: str, cmd: list[str], env: dict[str, str], out: "queue.Queue",
                 cam: dict[str, Any] | None = None):
        self.key, self.title, self.cmd, self.env, self.out = key, title, cmd, env, out
        self.cam = cam or {}  # cấu hình camera đang dùng (để biết 2 tiến trình có tranh 1 camera không)
        self.proc: subprocess.Popen | None = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.proc = subprocess.Popen(self.cmd, cwd=str(PROJECT_ROOT), env=self.env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace", creationflags=flags)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            self.out.put(("line", self.key, line.rstrip()))
        self.proc.wait()
        self.out.put(("exit", self.key, self.proc.returncode))

    def stop(self, timeout: float = 5.0) -> None:
        """Dừng nhẹ nhàng (CTRL_BREAK -> tiến trình đóng camera, lưu dữ liệu), quá thời gian thì kill."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return

        def _wait_then_kill() -> None:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.kill()

        threading.Thread(target=_wait_then_kill, daemon=True).start()


class _QueueLogHandler(logging.Handler):
    def __init__(self, out: "queue.Queue"):
        super().__init__()
        self.out = out
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        self.out.put(("line", "launcher", self.format(record)))


# ====================================================================== cửa sổ

class Launcher(tk.Tk):
    def __init__(self, settings: Settings | None = None):
        super().__init__()
        from .command.home_actions import HomeActions
        from .perception.face.camera_source import realsense_available
        from .perception.plate.garage import GarageConfig, PlateWhitelist
        from .study.mode import REWARDS, STUDY_LOG
        from .study.rewards import RewardStore
        from .study.tracker import StudyLog

        self.settings = settings or load_settings()
        self.home = self.settings.home or {}
        self.cameras = camera_configs(self.settings)
        self.out: queue.Queue = queue.Queue()
        self.procs: dict[str, CameraProcess] = {}
        self.realsense_present = realsense_available()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.study_cfg = self.home.get("study") or {}
        self.study_log = StudyLog(PROJECT_ROOT / STUDY_LOG)
        self.rewards = RewardStore(PROJECT_ROOT / REWARDS, self.study_log)
        garage_cfg = GarageConfig.from_dict(self.home.get("garage"))
        self.whitelist = PlateWhitelist(PROJECT_ROOT / garage_cfg.plates_file)
        self.events_path = PROJECT_ROOT / garage_cfg.events_file
        from .perception.plate.anti_spoof import AntiSpoofSwitch

        self.spoof_switch = AntiSpoofSwitch(PROJECT_ROOT / garage_cfg.settings_file, garage_cfg.anti_spoof)
        from .tv.watch import ALERTS_FILE, LEGACY_AWAY_FILE, LIVE_FILE, MONITOR_FILE, MonitorMode

        tv_cfg = self.home.get("tv") or {}
        default_min = float(tv_cfg.get("default_alert_minutes", 30))
        self.tv_monitor = MonitorMode(PROJECT_ROOT / MONITOR_FILE, default_min,
                                      float(tv_cfg.get("default_computer_alert_minutes", default_min)),
                                      legacy_path=PROJECT_ROOT / LEGACY_AWAY_FILE)
        self.tv_live_path = PROJECT_ROOT / LIVE_FILE
        self.tv_alerts_path = PROJECT_ROOT / ALERTS_FILE
        # chỉ bật cửa sổ cảnh báo cho thông báo MỚI (sau khi mở cửa sổ); thông báo cũ vẫn có trong danh sách
        self.tv_alert_offset = self.tv_alerts_path.stat().st_size if self.tv_alerts_path.exists() else 0
        self.dry_run = tk.BooleanVar(value=False)
        self._make_actions = lambda: HomeActions(self.settings, dry_run=self.dry_run.get())
        self._busy_off: set[str] = set()  # session id đang gửi lệnh tắt

        handler = _QueueLogHandler(self.out)
        for name in ("perception.launcher", "perception.home", "perception.dispatch", "perception.device"):
            logging.getLogger(name).addHandler(handler)
            logging.getLogger(name).setLevel(logging.INFO)

        self.title("Hesta SmartHome - Trung tâm camera")
        self.geometry("1040x760")
        self.minsize(900, 640)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        style = ttk.Style(self)
        style.configure("Big.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Head.TLabel", font=("Segoe UI", 15, "bold"))
        self._build()
        self.after(100, self._drain)
        self.after(1000, self._tick)
        log.info("Trung tâm camera sẵn sàng. RealSense: %s", "có" if self.realsense_present else "không thấy")

    # ------------------------------------------------------------------ bố cục

    def _build(self) -> None:
        top = ttk.Frame(self, padding=(12, 10))
        top.pack(fill="x")
        ttk.Label(top, text="Hesta SmartHome – Trung tâm camera", style="Head.TLabel").pack(side="left")
        ttk.Button(top, text="Dừng tất cả camera", command=self._stop_all).pack(side="right")
        ttk.Checkbutton(top, text="Chạy thử (không gửi lệnh tới thiết bị)", variable=self.dry_run
                        ).pack(side="right", padx=12)

        grid = ttk.Frame(self, padding=(12, 0))
        grid.pack(fill="x")
        self.cam_buttons: dict[str, tk.Button] = {}
        self.cam_status: dict[str, ttk.Label] = {}
        for i, key in enumerate(CAMERA_ORDER):
            cam = self.cameras[key]
            cell = ttk.Frame(grid, padding=6)
            cell.grid(row=i // 3, column=i % 3, sticky="nsew")
            grid.columnconfigure(i % 3, weight=1)
            btn = tk.Button(cell, text=f"{cam['name']}\n{MODE_INFO.get(cam['mode'], cam['mode'])}",
                            font=("Segoe UI", 13, "bold"), height=3, wraplength=320,
                            bg="#e8eef7", activebackground="#d0dcef",
                            relief="groove", command=lambda k=key: self._toggle_camera(k))
            btn.pack(fill="x")
            status = ttk.Label(cell, text=self._source_text(cam))
            status.pack(anchor="w", pady=(2, 0))
            self.cam_buttons[key], self.cam_status[key] = btn, status

        tabs = ttk.Notebook(self, padding=(12, 8))
        tabs.pack(fill="both", expand=True)
        self.tabs = tabs
        self._build_log_tab(tabs)
        self._build_face_tab(tabs)
        self._build_kid_tab(tabs)
        self._build_garage_tab(tabs)
        self._build_tv_tab(tabs)
        self._refresh_faces()  # nạp danh sách người cho cả tab Khuôn mặt và ô chọn con

    def _src_key(self, cam: dict[str, Any]) -> str:
        return source_key(cam, self.realsense_present, self.spoof_switch.enabled)

    def _source_text(self, cam: dict[str, Any]) -> str:
        kind = cam.get("camera", "webcam")
        src = "RealSense D455" if self._src_key(cam) == "realsense" else f"webcam #{int(cam.get('index', 0))}"
        if cam.get("mode") == "garage" and kind == "auto":
            return f"Đang dừng · {src} (theo nút chống giả mạo ở tab Garage)"
        return f"Đang dừng · {src}" + (" (tự chọn)" if kind == "auto" else "")

    def _build_log_tab(self, tabs: ttk.Notebook) -> None:
        frame = ttk.Frame(tabs, padding=6)
        tabs.add(frame, text="Nhật ký")
        self.log_text = scrolledtext.ScrolledText(frame, height=12, font=("Consolas", 9), state="disabled")
        self.log_text.pack(fill="both", expand=True)

    def _build_face_tab(self, tabs: ttk.Notebook) -> None:
        frame = ttk.Frame(tabs, padding=10)
        tabs.add(frame, text="Khuôn mặt")
        ttk.Label(frame, text="Người đã đăng ký (dùng cho Camera cửa chính và Camera phòng con):").pack(anchor="w")
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True, pady=6)
        self.face_list = tk.Listbox(body, height=8, font=("Segoe UI", 11))
        self.face_list.pack(side="left", fill="both", expand=True)
        side = ttk.Frame(body, padding=(10, 0))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Camera dùng để đăng ký:").pack(anchor="w")
        self.enroll_cam = ttk.Combobox(side, state="readonly", width=24,
                                       values=[self.cameras[k]["name"] for k in ("front_door", "kid_room")])
        self.enroll_cam.current(0)
        self.enroll_cam.pack(anchor="w", pady=(0, 8))
        ttk.Button(side, text="Đăng ký khuôn mặt mới", command=self._enroll).pack(fill="x", pady=2)
        ttk.Button(side, text="Đăng ký lại người đã chọn", command=lambda: self._enroll(selected=True)
                   ).pack(fill="x", pady=2)
        ttk.Button(side, text="Xoá người đã chọn", command=self._delete_face).pack(fill="x", pady=2)
        ttk.Button(side, text="Làm mới", command=self._refresh_faces).pack(fill="x", pady=2)
        ttk.Label(frame, foreground="#555", wraplength=900, text=(
            "Đăng ký: cửa sổ camera mở ra và hướng dẫn nhìn thẳng → quay trái → quay phải. Thất bại sẽ tự đăng ký "
            "lại. Camera cửa chính / phòng con đang chạy cần bật lại để nhận người mới.")).pack(anchor="w")
        self._refresh_faces()

    def _build_kid_tab(self, tabs: ttk.Notebook) -> None:
        frame = ttk.Frame(tabs, padding=10)
        tabs.add(frame, text="Phòng con (giờ học → giờ chơi)")
        row = ttk.Frame(frame)
        row.pack(fill="x")
        ttk.Label(row, text="Con:").pack(side="left")
        self.child_box = ttk.Combobox(row, state="readonly", width=24)
        self.child_box.pack(side="left", padx=6)
        self.child_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_kid())
        ttk.Label(row, foreground="#555", text="(Camera phòng con chỉ đếm giờ của con được chọn ở đây)"
                  ).pack(side="left", padx=6)

        stats = ttk.Frame(frame, padding=(0, 8))
        stats.pack(fill="x")
        self.kid_labels: dict[str, ttk.Label] = {}
        for i, (key, text) in enumerate((("today", "Hôm nay đã học"), ("total", "Tổng đã học"),
                                         ("available", "Chưa quy đổi"), ("reward", "Giờ chơi còn"))):
            box = ttk.Frame(stats, padding=(0, 0, 24, 0))
            box.grid(row=0, column=i, sticky="w")
            ttk.Label(box, text=text).pack(anchor="w")
            self.kid_labels[key] = ttk.Label(box, text="00:00", style="Big.TLabel")
            self.kid_labels[key].pack(anchor="w")

        conv = ttk.LabelFrame(frame, text="Quy đổi (phụ huynh)", padding=8)
        conv.pack(fill="x", pady=4)
        self.ratio_study = tk.StringVar(value=str(self.study_cfg.get("default_study_minutes", 2)))
        self.ratio_play = tk.StringVar(value=str(self.study_cfg.get("default_play_minutes", 1)))
        self.convert_minutes = tk.StringVar(value="")
        ttk.Spinbox(conv, from_=1, to=120, width=5, textvariable=self.ratio_study).pack(side="left")
        ttk.Label(conv, text="phút học  =").pack(side="left", padx=4)
        ttk.Spinbox(conv, from_=1, to=120, width=5, textvariable=self.ratio_play).pack(side="left")
        ttk.Label(conv, text="phút chơi.     Quy đổi").pack(side="left", padx=4)
        ttk.Entry(conv, width=6, textvariable=self.convert_minutes).pack(side="left")
        ttk.Label(conv, text="phút học (trống = tất cả)").pack(side="left", padx=4)
        ttk.Button(conv, text="Quy đổi", command=self._convert).pack(side="left", padx=10)

        play = ttk.LabelFrame(frame, text="Giờ chơi", padding=8)
        play.pack(fill="x", pady=4)
        self.play_device = tk.StringVar(value="tv")
        for key, text in DEVICE_CHOICES:
            ttk.Radiobutton(play, text=text, value=key, variable=self.play_device).pack(side="left", padx=4)
        self.power_on_start = tk.BooleanVar(value=True)
        ttk.Checkbutton(play, text="Bật thiết bị khi bắt đầu", variable=self.power_on_start).pack(side="left", padx=10)
        ttk.Button(play, text="Bắt đầu giờ chơi", command=self._start_play).pack(side="left", padx=4)
        ttk.Button(play, text="Dừng sớm (tắt thiết bị)", command=self._stop_play).pack(side="left", padx=4)
        self.countdown = ttk.Label(frame, text="Không có giờ chơi nào đang chạy", style="Head.TLabel")
        self.countdown.pack(anchor="w", pady=6)
        ttk.Label(frame, text="Lịch sử:").pack(anchor="w")
        self.kid_history = tk.Listbox(frame, height=5, font=("Segoe UI", 10))
        self.kid_history.pack(fill="both", expand=True)

    def _build_garage_tab(self, tabs: ttk.Notebook) -> None:
        frame = ttk.Frame(tabs, padding=10)
        tabs.add(frame, text="Garage (biển số)")
        spoof = ttk.Frame(frame, padding=(0, 0, 0, 8))
        spoof.pack(fill="x")
        self.spoof_var = tk.BooleanVar(value=self.spoof_switch.enabled)
        ttk.Checkbutton(spoof, text="Chống giả mạo biển số (kiểm tra mặt phẳng bằng RealSense)",
                        variable=self.spoof_var, command=self._toggle_spoof).pack(side="left")
        self.spoof_hint = ttk.Label(spoof, foreground="#555")
        self.spoof_hint.pack(side="left", padx=10)
        self._show_spoof_state()
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="Biển số được tự mở cửa garage:").pack(anchor="w")
        self.plate_tree = ttk.Treeview(left, columns=("plate", "owner"), show="headings", height=7)
        self.plate_tree.heading("plate", text="Biển số")
        self.plate_tree.heading("owner", text="Chủ xe / ghi chú")
        self.plate_tree.pack(fill="both", expand=True)
        form = ttk.Frame(left, padding=(0, 6))
        form.pack(fill="x")
        self.plate_var, self.owner_var = tk.StringVar(), tk.StringVar()
        ttk.Label(form, text="Biển số").pack(side="left")
        ttk.Entry(form, width=14, textvariable=self.plate_var).pack(side="left", padx=4)
        ttk.Label(form, text="Chủ xe").pack(side="left")
        ttk.Entry(form, width=16, textvariable=self.owner_var).pack(side="left", padx=4)
        ttk.Button(form, text="Thêm", command=self._add_plate).pack(side="left", padx=4)
        ttk.Button(form, text="Xoá dòng đã chọn", command=self._remove_plate).pack(side="left", padx=4)
        right = ttk.Frame(body, padding=(12, 0))
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="Xe gần đây trước garage:").pack(anchor="w")
        self.plate_events = tk.Listbox(right, height=10, font=("Segoe UI", 10))
        self.plate_events.pack(fill="both", expand=True)
        ttk.Label(frame, foreground="#555", text="Ví dụ: 30A-123.45, 51G12345, 29B1-123.45 (biển 2 dòng nhập liền)."
                  ).pack(anchor="w")
        self._refresh_plates()

    # ------------------------------------------------------------------ camera

    def _toggle_camera(self, key: str) -> None:
        proc = self.procs.get(key)
        if proc and proc.running:
            proc.stop()
            self._log(f"Đang dừng {self.cameras[key]['name']}...")
            return
        cam = self.cameras[key]
        child = None
        if cam["mode"] == "study":
            child = self.child_box.get() or None
            if not child and self.face_list.size() and not messagebox.askyesno(
                    "Phòng con", "Chưa chọn con ở tab 'Phòng con'. Đếm giờ học cho mọi người đã đăng ký?"):
                return
        if cam["mode"] in ("door", "study") and self.face_list.size() == 0:
            messagebox.showwarning("Khuôn mặt", "Chưa có ai đăng ký khuôn mặt. Vào tab 'Khuôn mặt' để đăng ký trước.")
            return
        self._start(key, cam["name"], build_command(cam, self.dry_run.get(), child), cam)

    def _start(self, key: str, title: str, cmd: list[str], cam: dict[str, Any]) -> None:
        wanted = self._src_key(cam)
        for other_key, other in list(self.procs.items()):
            if other.running and other_key != key and other.cam \
                    and self._src_key(other.cam) == wanted:
                self._log(f"{other.title} dùng chung camera -> dừng để mở {title}")
                other.stop()
                deadline = time.monotonic() + 6
                while other.running and time.monotonic() < deadline:
                    self.update()
                    time.sleep(0.05)
        proc = CameraProcess(key, title, cmd, child_env(cam), self.out, cam)
        self._log(f"Bật {title}: {' '.join(cmd[1:])}")
        try:
            proc.start()
        except OSError as exc:
            messagebox.showerror(title, f"Không chạy được: {exc}")
            return
        self.procs[key] = proc
        if key in self.cam_buttons:
            self.cam_buttons[key].configure(bg="#c8ecc8", activebackground="#b0e0b0")
            self.cam_status[key].configure(text="● Đang chạy – bấm lại nút (hoặc Q trên cửa sổ camera) để dừng",
                                           foreground="#0a7d0a")

    def _refresh_realsense_async(self) -> None:
        from .perception.face.camera_source import realsense_available

        if getattr(self, "_rs_checking", False):
            return
        self._rs_checking = True
        self._device_async(realsense_available, self._set_realsense)

    def _set_realsense(self, present: Any) -> None:
        self._rs_checking = False
        present = present is True
        if present == self.realsense_present:
            return
        self.realsense_present = present
        self._log("Đã cắm RealSense D455" if present else "Không còn thấy RealSense D455 (đã rút cáp?)")
        for key, label in self.cam_status.items():
            proc = self.procs.get(key)
            if not (proc and proc.running):
                label.configure(text=self._source_text(self.cameras[key]))

    def _stop_all(self) -> None:
        for proc in self.procs.values():
            proc.stop()

    def _on_exit(self, key: str, code: int) -> None:
        proc = self.procs.get(key)
        title = proc.title if proc else key
        self._log(f"{title} đã dừng" + (f" (mã {code})" if code not in (0, None) else ""))
        if key in self.cam_buttons:
            self.cam_buttons[key].configure(bg="#e8eef7", activebackground="#d0dcef")
            self.cam_status[key].configure(text=self._source_text(self.cameras[key]), foreground="")
        if key == "enroll":
            self._refresh_faces()

    # ------------------------------------------------------------------ khuôn mặt

    def _gallery(self):
        from .perception.face import service as face_service
        from .perception.face.local_face import LOCAL_GALLERY

        return face_service.build_gallery(self.settings, LOCAL_GALLERY)

    def _refresh_faces(self) -> None:
        gallery = self._gallery()
        self.people = sorted(((gallery.get(pid).name, pid) for pid in gallery.profile_ids()), key=lambda x: x[0])
        self.face_list.delete(0, "end")
        for name, _ in self.people:
            self.face_list.insert("end", name)
        if hasattr(self, "child_box"):
            names = [n for n, _ in self.people]
            current = self.child_box.get()
            self.child_box.configure(values=names)
            if current not in names:
                self.child_box.set(names[0] if names else "")
            self._refresh_kid()

    def _selected_person(self) -> tuple[str, str] | None:
        sel = self.face_list.curselection()
        return self.people[sel[0]] if sel else None

    def _enroll(self, selected: bool = False) -> None:
        if selected:
            person = self._selected_person()
            if not person:
                messagebox.showinfo("Đăng ký lại", "Chọn một người trong danh sách trước.")
                return
            name, overwrite = person[0], True
        else:
            name = (simpledialog.askstring("Đăng ký khuôn mặt", "Tên người cần đăng ký:", parent=self) or "").strip()
            if not name:
                return
            overwrite = False
            if any(n.casefold() == name.casefold() for n, _ in self.people):
                if not messagebox.askyesno("Đăng ký khuôn mặt", f"'{name}' đã đăng ký. Đăng ký lại (ghi đè)?"):
                    return
                overwrite = True
        cam_key = ("front_door", "kid_room")[max(0, self.enroll_cam.current())]
        cam = self.cameras[cam_key]
        self._start("enroll", f"Đăng ký khuôn mặt ({name})", enroll_command(cam, name, overwrite), cam)

    def _delete_face(self) -> None:
        person = self._selected_person()
        if not person or not messagebox.askyesno("Xoá", f"Xoá khuôn mặt của '{person[0]}'?"):
            return
        self._gallery().remove(person[1])
        self._log(f"Đã xoá khuôn mặt của {person[0]} (camera đang chạy cần bật lại)")
        self._refresh_faces()

    # ------------------------------------------------------------------ phòng con

    def _child(self) -> tuple[str, str] | None:
        name = self.child_box.get()
        return next(((n, pid) for n, pid in self.people if n == name), None)

    def _ask_pin(self, action: str) -> bool:
        pin = str(self.home.get("parent_pin") or "")
        if not pin:
            return True
        entered = simpledialog.askstring("Mã PIN phụ huynh", f"Nhập mã PIN để {action}:", show="*", parent=self)
        if entered is None:
            return False
        if entered != pin:
            messagebox.showerror("Mã PIN", "Sai mã PIN.")
            return False
        return True

    def _convert(self) -> None:
        from .study.rewards import RewardError
        from .study.tracker import fmt_duration

        child = self._child()
        if not child:
            messagebox.showinfo("Quy đổi", "Chọn con trước.")
            return
        try:
            study_min, play_min = float(self.ratio_study.get()), float(self.ratio_play.get())
            amount = self.convert_minutes.get().strip()
            study_seconds = float(amount) * 60 if amount else None
        except ValueError:
            messagebox.showerror("Quy đổi", "Tỉ lệ / số phút phải là số.")
            return
        if not self._ask_pin("quy đổi giờ học"):
            return
        self.study_log.reload()
        try:
            used, gained = self.rewards.convert(child[1], child[0], study_min, play_min, study_seconds)
        except RewardError as exc:
            messagebox.showwarning("Quy đổi", str(exc))
            return
        self._log(f"Quy đổi cho {child[0]}: {fmt_duration(used)} học → {fmt_duration(gained)} chơi "
                  f"(tỉ lệ {study_min:g}:{play_min:g})")
        self.convert_minutes.set("")
        self._refresh_kid()

    def _start_play(self) -> None:
        from .study.rewards import RewardError
        from .study.tracker import fmt_duration

        child = self._child()
        if not child:
            messagebox.showinfo("Giờ chơi", "Chọn con trước.")
            return
        if not self._ask_pin("bắt đầu giờ chơi"):
            return
        device = self.play_device.get()
        try:
            session = self.rewards.start(child[1], child[0], device)
        except RewardError as exc:
            messagebox.showwarning("Giờ chơi", str(exc))
            return
        dev_name = dict(DEVICE_CHOICES)[device]
        self._log(f"{child[0]} bắt đầu chơi {dev_name} trong {fmt_duration(session['seconds'])}")
        if self.power_on_start.get():
            self._device_async(lambda: self._make_actions().power_on(device))
        self._refresh_kid()

    def _stop_play(self) -> None:
        child = self._child()
        sessions = self.rewards.running(child[1]) if child else []
        if not sessions:
            messagebox.showinfo("Giờ chơi", "Không có giờ chơi nào đang chạy.")
            return
        if not self._ask_pin("dừng giờ chơi"):
            return
        for s in sessions:
            self.rewards.stop(s["id"])
            self._log(f"Dừng sớm giờ chơi của {s['name']} (thời gian còn lại được trả lại)")
            device = s["device"]
            self._device_async(lambda d=device: self._make_actions().power_off(d))
        self._refresh_kid()

    def _device_async(self, fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None) -> None:
        future = self.executor.submit(fn)

        def _done(f: concurrent.futures.Future) -> None:
            try:
                result = f.result()
            except Exception as exc:  # noqa: BLE001 - báo lên nhật ký
                result = exc
            self.out.put(("call", on_done, result))

        future.add_done_callback(_done)

    def _check_play_sessions(self) -> None:
        from .study.tracker import fmt_duration

        warn = float(self.study_cfg.get("warn_before_seconds", 60))
        for s in self.rewards.to_warn(warn):
            self.bell()
            self._log(f"⚠ {s['name']}: còn {fmt_duration(self.rewards.remaining(s))} giờ chơi "
                      f"{dict(DEVICE_CHOICES).get(s['device'], s['device'])}")
        for s in self.rewards.due():
            if s["id"] in self._busy_off:
                continue
            self._busy_off.add(s["id"])
            dev_name = dict(DEVICE_CHOICES).get(s["device"], s["device"])
            self._log(f"Hết giờ chơi của {s['name']} → gửi lệnh tắt {dev_name}")
            device, sid = s["device"], s["id"]

            def _finished(outcome, sid=sid, name=s["name"], dev_name=dev_name):
                self._busy_off.discard(sid)
                ok = getattr(outcome, "ok", False)
                msg = getattr(outcome, "message", str(outcome))
                self.rewards.finish(sid, ok, msg)
                self._log(f"Tắt {dev_name} cho {name}: {msg}")
                self._refresh_kid()

            self._device_async(lambda d=device: self._make_actions().power_off(d), _finished)

    def _refresh_kid(self) -> None:
        from .study.tracker import fmt_duration

        child = self._child() if hasattr(self, "child_box") else None
        if not child:
            for label in getattr(self, "kid_labels", {}).values():
                label.configure(text="--")
            return
        pid = child[1]
        self.kid_labels["today"].configure(text=fmt_duration(self.study_log.on_day(pid)))
        self.kid_labels["total"].configure(text=fmt_duration(self.study_log.total(pid)))
        self.kid_labels["available"].configure(text=fmt_duration(self.rewards.available_study_seconds(pid)))
        self.kid_labels["reward"].configure(text=fmt_duration(self.rewards.reward_seconds(pid)))
        running = self.rewards.running(pid)
        if running:
            s = running[0]
            left = self.rewards.remaining(s)
            dev_name = dict(DEVICE_CHOICES).get(s["device"], s["device"])
            self.countdown.configure(text=f"Đang chơi {dev_name}: còn {fmt_duration(left)}",
                                     foreground="#c00" if left <= float(self.study_cfg.get("warn_before_seconds", 60))
                                     else "#0a7d0a")
        else:
            self.countdown.configure(text="Không có giờ chơi nào đang chạy", foreground="")
        self.kid_history.delete(0, "end")
        for item in self.rewards.history(pid, 12):
            when = time.strftime("%d/%m %H:%M", time.localtime(item.get("at", 0)))
            if item["type"] == "convert":
                text = (f"{when}  Quy đổi {fmt_duration(item['study_seconds'])} học → "
                        f"{fmt_duration(item['reward_seconds'])} chơi ({item['study_minutes']:g}:{item['play_minutes']:g})")
            else:
                dev_name = dict(DEVICE_CHOICES).get(item["device"], item["device"])
                status = {"running": "đang chạy", "done": "đã hết giờ, " + ("đã tắt" if item.get("off_ok")
                                                                             else "CHƯA tắt được"),
                          "stopped": "dừng sớm"}.get(item.get("status"), item.get("status"))
                text = f"{when}  Chơi {dev_name} {fmt_duration(item['seconds'])} – {status}"
            self.kid_history.insert("end", text)

    # ------------------------------------------------------------------ garage

    def _refresh_plates(self) -> None:
        from .perception.plate import vn_plate

        self.whitelist.reload()
        self.plate_tree.delete(*self.plate_tree.get_children())
        for p in self.whitelist.all():
            self.plate_tree.insert("", "end", iid=p.plate, values=(vn_plate.display(p.plate), p.owner))

    def _add_plate(self) -> None:
        try:
            entry = self.whitelist.add(self.plate_var.get(), self.owner_var.get())
        except ValueError as exc:
            messagebox.showerror("Biển số", str(exc))
            return
        from .perception.plate import vn_plate

        self._log(f"Đã thêm biển số {vn_plate.display(entry.plate)} ({entry.owner})")
        self.plate_var.set("")
        self.owner_var.set("")
        self._refresh_plates()

    def _toggle_spoof(self) -> None:
        self.spoof_switch.set(self.spoof_var.get())
        self._log(f"Chống giả mạo biển số: {'BẬT' if self.spoof_switch.enabled else 'TẮT'}"
                  " (Camera Garage đang chạy sẽ áp dụng trong ~2 giây)")
        self._show_spoof_state()

    def _show_spoof_state(self) -> None:
        if self.spoof_switch.enabled:
            hint, color = "BẬT: dùng RealSense D455 – ảnh in / màn hình không mở được cửa", "#0a7d0a"
        else:
            hint, color = "TẮT (chế độ demo): dùng webcam – ảnh biển số vẫn mở được cửa", "#b35900"
        self.spoof_hint.configure(text=hint, foreground=color)
        proc = self.procs.get("garage")
        if "garage" in self.cam_status and not (proc and proc.running):
            self.cam_status["garage"].configure(text=self._source_text(self.cameras["garage"]))

    def _remove_plate(self) -> None:
        for iid in self.plate_tree.selection():
            self.whitelist.remove(iid)
            self._log(f"Đã xoá biển số {iid}")
        self._refresh_plates()

    def _refresh_plate_events(self) -> None:
        from .perception.plate import vn_plate

        try:
            with open(self.events_path, encoding="utf-8") as f:
                lines = deque(f, maxlen=15)
        except FileNotFoundError:
            return
        self.plate_events.delete(0, "end")
        for line in reversed(lines):
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            when = time.strftime("%d/%m %H:%M:%S", time.localtime(ev.get("time", 0)))
            verdict = "mở cửa" if ev.get("opened") else ("được phép" if ev.get("allowed") else
                                                         ("NGHI GIẢ MẠO" if ev.get("spoof") else "LẠ"))
            self.plate_events.insert("end", f"{when}  {vn_plate.display(ev.get('plate', ''))}  {ev.get('owner', '')}"
                                            f"  [{verdict}]")

    # ------------------------------------------------------------------ giám sát con chơi game, xem TV

    def _build_tv_tab(self, tabs: ttk.Notebook) -> None:
        from .tv.watch import MODE_NAME

        frame = ttk.Frame(tabs, padding=10)
        tabs.add(frame, text="Giám sát con (game, TV)")
        ttk.Label(frame, wraplength=980, text=(
            f"{MODE_NAME}: Camera giám sát nhận diện NGƯỜI (không cần khuôn mặt), TV đang bật và LAPTOP / PC. "
            "Con xem TV hoặc ngồi trước máy tính liên tục quá số phút bạn đặt -> báo cho bạn; "
            "bạn tắt máy tính / TV từ xa bằng nút bên dưới hoặc nút trên cửa sổ cảnh báo.")).pack(anchor="w")

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=8)
        self.tv_monitor_btn = tk.Button(row, font=("Segoe UI", 14, "bold"), width=18, height=2, relief="groove",
                                        command=self._toggle_monitor)
        self.tv_monitor_btn.pack(side="left")
        status = ttk.Frame(row, padding=(16, 0))
        status.pack(side="left", fill="x", expand=True)
        self.tv_monitor_label = ttk.Label(status, font=("Segoe UI", 12, "bold"), wraplength=560)
        self.tv_monitor_label.pack(anchor="w")
        self.tv_live_label = ttk.Label(status, font=("Segoe UI", 11), wraplength=560)
        self.tv_live_label.pack(anchor="w", pady=(4, 0))
        remote = ttk.LabelFrame(row, text="Tắt từ xa", padding=6)
        remote.pack(side="right")
        ttk.Button(remote, text="Tắt máy tính", command=lambda: self._remote_power_off("computer")
                   ).pack(fill="x", pady=1)
        ttk.Button(remote, text="Tắt TV", command=lambda: self._remote_power_off("tv")).pack(fill="x", pady=1)

        form = ttk.LabelFrame(frame, text="Thời gian cho phép (phụ huynh đặt)", padding=8)
        form.pack(fill="x", pady=4)
        self.tv_minutes = tk.StringVar()
        self.pc_minutes = tk.StringVar()
        self.tv_repeat = tk.StringVar()
        ttk.Label(form, text="Báo khi con xem TV liên tục quá").grid(row=0, column=0, sticky="e")
        ttk.Spinbox(form, from_=1, to=600, width=5, textvariable=self.tv_minutes).grid(row=0, column=1, padx=4)
        ttk.Label(form, text="phút").grid(row=0, column=2, sticky="w")
        ttk.Label(form, text="Báo khi con ngồi máy tính (laptop / PC) liên tục quá").grid(row=1, column=0, sticky="e")
        ttk.Spinbox(form, from_=1, to=600, width=5, textvariable=self.pc_minutes).grid(row=1, column=1, padx=4)
        ttk.Label(form, text="phút").grid(row=1, column=2, sticky="w")
        ttk.Label(form, text="Vẫn tiếp tục thì nhắc lại mỗi").grid(row=2, column=0, sticky="e")
        ttk.Spinbox(form, from_=0, to=240, width=5, textvariable=self.tv_repeat).grid(row=2, column=1, padx=4)
        ttk.Label(form, text="phút (0 = báo 1 lần)").grid(row=2, column=2, sticky="w")
        ttk.Button(form, text="Lưu cài đặt", command=self._save_tv_settings).grid(row=0, column=3, rowspan=3,
                                                                                  padx=(16, 0))
        self._load_tv_settings()

        ttk.Label(frame, text="Báo cáo đã gửi:").pack(anchor="w", pady=(6, 0))
        self.tv_alert_list = tk.Listbox(frame, height=6, font=("Segoe UI", 10))
        self.tv_alert_list.pack(fill="both", expand=True)
        ttk.Label(frame, foreground="#555", wraplength=980, text=(
            "Cũng bật / tắt được bằng nút trên cửa sổ Camera giám sát hoặc phím G (+ / - đổi số phút TV, ] / [ đổi "
            "số phút máy tính). Bật giám sát mà camera chưa chạy thì tự bật camera. Đặt camera nhìn thấy cả chỗ "
            "ngồi lẫn TV / máy tính (nhìn chéo từ bên cạnh tốt hơn nhìn thẳng sau lưng). Rời đi / TV tắt ngắn "
            "hơn home.tv.grace_seconds (15 giây) vẫn tính là liên tục. Nút 'Tắt máy tính / TV' gửi lệnh "
            "POWER_OFF tới thiết bị home.devices.computer / tv qua backend (máy tính cần cài agent nhận lệnh tắt)."
        )).pack(anchor="w")
        self._load_alert_history()
        self._refresh_tv()

    def _load_tv_settings(self) -> None:
        s = self.tv_monitor.settings
        self.tv_minutes.set(f"{s.alert_minutes:g}")
        self.pc_minutes.set(f"{s.computer_alert_minutes:g}")
        self.tv_repeat.set(f"{s.repeat_minutes:g}")

    def _save_tv_settings(self) -> bool:
        try:
            minutes, pc_minutes = float(self.tv_minutes.get()), float(self.pc_minutes.get())
            repeat = float(self.tv_repeat.get())
        except ValueError:
            messagebox.showerror("Giám sát", "Số phút phải là số.")
            return False
        if minutes <= 0 or pc_minutes <= 0 or repeat < 0:
            messagebox.showerror("Giám sát", "Số phút cho phép phải lớn hơn 0, số phút nhắc lại không được âm.")
            return False
        s = self.tv_monitor.settings
        if (minutes, pc_minutes, repeat) == (s.alert_minutes, s.computer_alert_minutes, s.repeat_minutes):
            return True
        if not self._ask_pin("đổi thời gian cho phép xem TV / chơi máy tính"):
            return False
        s = self.tv_monitor.set_minutes(minutes, repeat, pc_minutes)
        self._log(f"Giám sát: báo khi {s.describe()}")
        self._refresh_tv()
        return True

    def _toggle_monitor(self) -> None:
        from .tv.watch import MODE_NAME

        turning_on = not self.tv_monitor.active
        if turning_on and not self._save_tv_settings():  # dùng số phút đang nhập
            return
        if not turning_on and not self._ask_pin("tắt giám sát"):
            return
        s = self.tv_monitor.set_active(turning_on)
        self._log(f"{MODE_NAME}: {'BẬT' if s.active else 'TẮT'}" + (f" - báo khi {s.describe()}" if s.active else ""))
        proc = self.procs.get("tv_room")
        if s.active and not (proc and proc.running):
            self._log("Camera giám sát chưa chạy -> bật camera")
            self._toggle_camera("tv_room")
        self._refresh_tv()

    def _remote_power_off(self, device: str, ask: bool = True) -> None:
        """Phụ huynh tắt máy tính / TV từ xa: gửi POWER_OFF qua backend (home.devices.<device>)."""
        name = dict(DEVICE_CHOICES).get(device, device)
        if ask and not messagebox.askyesno("Tắt từ xa", f"Gửi lệnh TẮT {name.upper()} ngay bây giờ?"):
            return
        self._log(f"Phụ huynh tắt {name} từ xa -> gửi lệnh tắt")

        def _done(outcome: Any) -> None:
            ok = getattr(outcome, "ok", False)
            msg = getattr(outcome, "message", str(outcome))
            self._log(f"Tắt {name} từ xa: {msg}")
            if not ok:
                messagebox.showwarning("Tắt từ xa", f"Chưa tắt được {name}: {msg}")

        self._device_async(lambda: self._make_actions().power_off(device, source="SCREEN_MONITOR"), _done)

    def _refresh_tv(self) -> None:
        from .study.tracker import fmt_duration
        from .tv.scene import COMPUTER_NAMES_VI
        from .tv.watch import read_live

        if self.tv_monitor.reload():  # đổi bằng phím G / nút trên cửa sổ camera / API
            self._load_tv_settings()
        s = self.tv_monitor.settings
        if s.active:
            since = time.strftime("%H:%M", time.localtime(s.since)) if s.since else "?"
            self.tv_monitor_btn.configure(text="Tắt giám sát", bg="#f6d5d5", activebackground="#eebcbc")
            self.tv_monitor_label.configure(text=f"ĐANG GIÁM SÁT (từ {since}) - báo khi {s.describe()}",
                                            foreground="#b3261e")
        else:
            self.tv_monitor_btn.configure(text="Bật giám sát", bg="#e8eef7", activebackground="#d0dcef")
            self.tv_monitor_label.configure(text="Không giám sát - không đếm giờ xem TV / chơi máy tính",
                                            foreground="#1e7b34")
        live = read_live(self.tv_live_path)
        if not live:
            text = "Camera giám sát: chưa bật" + (" -> bấm nút Camera giám sát ở trên" if s.active else "")
        else:
            tv = {"ON": "đang bật", "OFF": "tắt", "NO_TV": "không thấy TV",
                  "CAMERA_ON_TV": "camera gắn ở TV"}.get(live.get("tv"), "?")
            pcs = live.get("computers") or []
            pc_text = ", ".join(COMPUTER_NAMES_VI.get(c.get("kind"), "?") + (" (có người ngồi)" if c.get("users") else "")
                                for c in pcs) or "không thấy"
            text = f"{int(live.get('people', 0))} người trong phòng | TV {tv} | máy tính: {pc_text}"
            if s.active:
                if live.get("counting"):
                    text += (f"\nĐang xem TV {fmt_duration(live.get('continuous_seconds', 0))}"
                             f" / {s.alert_minutes:g} phút")
                if live.get("computer_counting"):
                    text += (f"\nĐang ngồi máy tính {fmt_duration(live.get('computer_continuous_seconds', 0))}"
                             f" / {s.computer_alert_minutes:g} phút")
                text += (f"\nHôm nay: xem TV {fmt_duration(live.get('today_seconds', 0))}, "
                         f"máy tính {fmt_duration(live.get('computer_today_seconds', 0))}")
        self.tv_live_label.configure(text=text)

    def _alert_text(self, alert: dict[str, Any]) -> str:
        return f"{time.strftime('%d/%m %H:%M', time.localtime(alert.get('time', 0)))}  {alert.get('message', '')}"

    def _load_alert_history(self) -> None:
        from .tv.watch import read_alerts_since

        alerts, _ = read_alerts_since(self.tv_alerts_path, 0)
        for alert in alerts[-50:]:
            self.tv_alert_list.insert(0, self._alert_text(alert))

    def _poll_tv_alerts(self) -> None:
        from .tv.watch import COMPUTER, read_alerts_since

        alerts, self.tv_alert_offset = read_alerts_since(self.tv_alerts_path, self.tv_alert_offset)
        for alert in alerts:
            self.tv_alert_list.insert(0, self._alert_text(alert))
            self._log(f"THÔNG BÁO: {alert.get('message', '')}")
            device = alert.get("device") or "tv"
            title = "Con chơi máy tính quá giờ" if device == COMPUTER else "Con xem TV quá giờ"
            action = None
            if "POWER_OFF" in (alert.get("actions") or []) and device in dict(DEVICE_CHOICES):
                name = dict(DEVICE_CHOICES)[device]
                label = name if device == "tv" else name.lower()
                action = (f"Tắt {label} ngay", lambda d=device: self._remote_power_off(d, ask=False))
            self._popup(title, alert.get("message", ""), action)

    def _popup(self, title: str, message: str, action: tuple[str, Callable[[], None]] | None = None) -> None:
        """Cửa sổ cảnh báo nổi lên trên cùng (không chặn giao diện như messagebox); ``action`` = nút thêm
        (vd "Tắt máy tính ngay")."""
        self.bell()
        win = tk.Toplevel(self)
        win.title(title)
        win.attributes("-topmost", True)
        win.resizable(False, False)
        ttk.Label(win, text=title, style="Head.TLabel").pack(padx=20, pady=(16, 6), anchor="w")
        ttk.Label(win, text=message, wraplength=420, font=("Segoe UI", 12)).pack(padx=20, anchor="w")
        ttk.Label(win, text=time.strftime("%H:%M:%S"), foreground="#666").pack(padx=20, anchor="w")
        buttons = ttk.Frame(win)
        buttons.pack(pady=12)
        if action is not None:
            label, fn = action

            def _do() -> None:
                win.destroy()
                fn()

            tk.Button(buttons, text=label, command=_do, bg="#f6d5d5", activebackground="#eebcbc",
                      font=("Segoe UI", 11, "bold"), relief="groove", padx=10).pack(side="left", padx=6)
        ttk.Button(buttons, text="Đã biết", command=win.destroy).pack(side="left", padx=6)
        win.update_idletasks()
        x = self.winfo_rootx() + self.winfo_width() - win.winfo_width() - 30
        y = self.winfo_rooty() + 40
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

    # ------------------------------------------------------------------ vòng lặp giao diện

    def _log(self, text: str) -> None:
        self.out.put(("line", "launcher", f"{time.strftime('%H:%M:%S')} {text}"))

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        if int(self.log_text.index("end-1c").split(".")[0]) > 3000:
            self.log_text.delete("1.0", "500.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _drain(self) -> None:
        try:
            while True:
                kind, key, payload = self.out.get_nowait()
                if kind == "line":
                    prefix = "" if key == "launcher" else f"[{self.procs[key].title if key in self.procs else key}] "
                    self._append_log(prefix + str(payload))
                elif kind == "exit":
                    self._on_exit(key, payload)
                elif kind == "call":
                    if key is not None:
                        key(payload)
                    elif payload is not None:
                        self._log(str(getattr(payload, "message", payload)))
        except queue.Empty:
            pass
        self.after(100, self._drain)

    def _tick(self) -> None:
        try:
            self.study_log.reload()
            self._check_play_sessions()
            self._refresh_kid()
            self._poll_tv_alerts()
            self._refresh_tv()
            if int(time.time()) % 5 == 0:
                self._refresh_realsense_async()
            if int(time.time()) % 3 == 0:
                self._refresh_plate_events()
                if self.whitelist.reload():
                    self._refresh_plates()
                if self.spoof_switch.reload():  # đổi bằng phím A trên cửa sổ camera
                    self.spoof_var.set(self.spoof_switch.enabled)
                    self._show_spoof_state()
        except Exception:  # noqa: BLE001 - vòng lặp giao diện không được chết
            log.exception("Lỗi cập nhật giao diện")
        self.after(1000, self._tick)

    def _on_close(self) -> None:
        running = [p.title for p in self.procs.values() if p.running]
        if self.rewards.running() and not messagebox.askyesno(
                "Thoát", "Đang có giờ chơi chạy. Tắt cửa sổ thì sẽ KHÔNG tự tắt thiết bị đúng giờ "
                         "(mở lại sẽ tắt ngay nếu đã quá giờ). Vẫn thoát?"):
            return
        if running:
            self._log("Đang dừng camera: " + ", ".join(running))
        for p in self.procs.values():
            p.stop(timeout=3)
        deadline = time.monotonic() + 4
        while any(p.running for p in self.procs.values()) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.executor.shutdown(wait=False)
        self.destroy()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    try:  # chữ nét trên màn hình độ phân giải cao (Windows)
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    Launcher().mainloop()


if __name__ == "__main__":
    main()
