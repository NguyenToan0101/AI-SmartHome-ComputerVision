"""Camera cửa chính: nhận ra người nhà (gallery cục bộ, có chống giả mạo với D455) -> mở cửa chính.

    python -m app.main --mode door [--camera auto|realsense|webcam] [--dry-run]

Lệnh mở cửa gửi tới thiết bị home.devices.main_door (config.yaml / MAIN_DOOR_DEVICE_ID).
Người lạ được ghi log; BẬT "Thông báo người lạ" (nút trong app, lưu ở data/door/settings.json) thì mỗi lần thấy
người lạ còn ghi vào data/door/alerts.jsonl -> app hiện thông báo trên thanh thông báo của tablet.
Mỗi người tối đa 1 lần mở / home.door.cooldown_seconds.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import time
from pathlib import Path
from typing import Any

from ...config import PROJECT_ROOT, Settings
from ..plate.anti_spoof import AntiSpoofSwitch

log = logging.getLogger("perception.door")

SETTINGS_FILE = "data/door/settings.json"
ALERTS_FILE = "data/door/alerts.jsonl"
UNKNOWN_TITLE = "Người lạ trước cửa chính"


class NotifyUnknownSwitch(AntiSpoofSwitch):
    """Nút "Thông báo người lạ" (mặc định TẮT), lưu ở data/door/settings.json -> app và camera đang chạy luôn
    khớp nhau (camera đọc lại file mỗi lần thấy người lạ)."""

    KEY = "notify_unknown"

    def __init__(self, path: Path, default: bool = False):
        super().__init__(path, default)


def notify_unknown_switch(root: Path = PROJECT_ROOT) -> NotifyUnknownSwitch:
    return NotifyUnknownSwitch(Path(root) / SETTINGS_FILE)


def unknown_alert(score: float, now: float | None = None) -> dict[str, Any]:
    return {"time": time.time() if now is None else now, "type": "UNKNOWN_PERSON", "camera": "front_door",
            "title": UNKNOWN_TITLE, "score": round(float(score), 3),
            "message": f"Camera cửa chính phát hiện người lạ lúc {time.strftime('%H:%M:%S')}"}


def append_alert(path: Path, alert: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(alert, ensure_ascii=False) + "\n")


def run_door(settings: Settings, camera: str | None = None, camera_index: int | None = None,
             dry_run: bool = False) -> None:
    from ...command.home_actions import HomeActions
    from .local_face import run_local_face

    cooldown = float(((settings.home or {}).get("door") or {}).get("cooldown_seconds", 15))
    actions = HomeActions(settings, dry_run=dry_run)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    last_open: dict[str, float] = {}
    status = {"text": "Chưa mở cửa lần nào" + (" | CHẠY THỬ" if dry_run else "")}
    notify_switch = notify_unknown_switch()
    alerts_path = PROJECT_ROOT / ALERTS_FILE

    def _open(name: str) -> None:
        outcome = actions.open_main_door()
        status["text"] = f"{time.strftime('%H:%M:%S')} {name}: {outcome.message}"
        log.info("Mở cửa chính cho %s: %s", name, outcome.message)

    def on_recognized(profile_id: str, name: str, score: float) -> None:
        now = time.monotonic()
        if now - last_open.get(profile_id, -1e9) < cooldown:
            return
        last_open[profile_id] = now
        log.info("Nhận ra %s (điểm %.2f) -> mở cửa chính", name, score)
        status["text"] = f"Đang mở cửa cho {name}..."
        executor.submit(_open, name)

    def on_unknown(score: float) -> None:
        notify_switch.reload()  # bật / tắt từ app trong lúc camera đang chạy
        log.info("Người lạ trước cửa chính (điểm cao nhất %.2f)%s", score,
                 " -> gửi thông báo" if notify_switch.enabled else "")
        if notify_switch.enabled:
            append_alert(alerts_path, unknown_alert(score))

    try:
        run_local_face(settings, camera=camera, camera_index=camera_index, recognize_only=True,
                       interactive=False, on_recognized=on_recognized, on_unknown=on_unknown,
                       status_lines=lambda: [f"Cửa chính: {status['text']}"],
                       title="SYNA - Camera cua chinh (Q thoat)")
    finally:
        executor.shutdown(wait=True)
