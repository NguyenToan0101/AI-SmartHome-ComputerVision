"""Camera giám sát: chế độ "Giám sát con chơi game, xem TV" + logic quyết định khi nào gửi báo cáo.

Chỉ khi BẬT chế độ giám sát (nút trong cửa sổ trung tâm, tab "Giám sát con", hoặc phím G / nút trên cửa sổ
camera) thì mới đếm giờ, riêng cho từng hoạt động:
    tv        có người + TV đang bật liên tục quá ``alert_minutes`` phút          -> báo
    computer  có người NGỒI TRƯỚC laptop / PC liên tục quá ``computer_alert_minutes`` phút -> báo, kèm nút
              "Tắt máy tính" (phụ huynh tắt từ xa: cửa sổ trung tâm, sau này qua app - xem app/api.py; máy tính
              cần agent nhận lệnh tắt - xem KE_HOACH_AGENT_WINDOWS.md)
    repeat_minutes  vẫn tiếp tục thì nhắc lại mỗi K phút (0 = chỉ báo 1 lần mỗi lượt)

Các file:
    data/tv/monitor.json    cửa sổ trung tâm, camera (phím G / + - [ ]) và API cùng ghi, bên kia đọc lại khi file đổi
        {"active": true, "since": 1764000000.0, "alert_minutes": 30, "computer_alert_minutes": 30,
         "repeat_minutes": 0}
        (bản cũ: data/tv/away.json của chế độ "Ra khỏi nhà" -> tự đọc sang lần đầu)
    data/tv/watch_log.json  camera ghi: tổng giờ xem TV (khoá tv_room) / ngồi máy tính (khoá computer) khi đang
                            giám sát, theo ngày (định dạng StudyLog)
    data/tv/live.json       camera ghi mỗi giây: số người, TV bật không, ai đang ngồi máy tính, đã liên tục bao lâu
    data/tv/alerts.jsonl    camera ghi: mỗi dòng 1 báo cáo -> cửa sổ trung tâm hiện lên (kèm nút tắt thiết bị);
                            sau này gửi lên backend -> thông báo đẩy trong app
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from ..study.tracker import _read_json, _write_json, fmt_duration

log = logging.getLogger("perception.tv.watch")

MONITOR_FILE = "data/tv/monitor.json"
LEGACY_AWAY_FILE = "data/tv/away.json"  # chế độ "Ra khỏi nhà" cũ
WATCH_LOG = "data/tv/watch_log.json"
LIVE_FILE = "data/tv/live.json"
ALERTS_FILE = "data/tv/alerts.jsonl"
MODE_NAME = "Giám sát con chơi game, xem TV"

TV, COMPUTER = "tv", "computer"  # 2 hoạt động được đếm riêng (cũng là khoá thiết bị trong home.devices)
ACTIVITIES = (TV, COMPUTER)
WATCH_IDS = {TV: "tv_room", COMPUTER: "computer"}  # khoá trong watch_log.json
WATCH_NAMES = {TV: "Xem TV", COMPUTER: "Ngồi máy tính"}
DEVICE_NAMES = {TV: "TV", COMPUTER: "máy tính"}
# giữ tên cũ cho phần còn lại của dự án
WATCH_ID, WATCH_NAME = WATCH_IDS[TV], WATCH_NAMES[TV]


@dataclass(frozen=True)
class MonitorSettings:
    active: bool = False  # đang giám sát -> đếm giờ xem TV / ngồi máy tính
    since: float = 0.0  # lúc bật chế độ (time.time())
    alert_minutes: float = 30.0  # TV
    repeat_minutes: float = 0.0
    computer_alert_minutes: float = 30.0  # máy tính (laptop / PC)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "MonitorSettings":
        data = data or {}
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            value = data.get(f.name)
            if value is None:
                continue
            if f.type in ("bool", bool):
                kwargs[f.name] = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            else:
                try:
                    kwargs[f.name] = max(0.0, float(value))
                except (TypeError, ValueError):
                    continue
        return cls(**kwargs)

    def minutes_for(self, activity: str) -> float:
        return self.computer_alert_minutes if activity == COMPUTER else self.alert_minutes

    def describe(self) -> str:
        parts = []
        if self.alert_minutes > 0:
            parts.append(f"xem TV > {self.alert_minutes:g} phút")
        if self.computer_alert_minutes > 0:
            parts.append(f"ngồi máy tính > {self.computer_alert_minutes:g} phút")
        if not parts:
            return "chưa đặt số phút"
        text = "liên tục " + ", ".join(parts)
        if self.repeat_minutes > 0:
            text += f", nhắc lại mỗi {self.repeat_minutes:g} phút"
        return text


class MonitorMode:
    """Trạng thái giám sát lưu ở data/tv/monitor.json -> nút ở cửa sổ trung tâm, phím G trên cửa sổ camera và
    API luôn khớp nhau. Bên nào cũng gọi ``reload()`` định kỳ để thấy thay đổi của bên kia."""

    def __init__(self, path: Path, default_minutes: float = 30.0, default_computer_minutes: float | None = None,
                 legacy_path: Path | None = None):
        self.path = Path(path)
        self.settings = MonitorSettings(
            alert_minutes=default_minutes,
            computer_alert_minutes=default_minutes if default_computer_minutes is None else default_computer_minutes)
        self._stamp: tuple[int, int] | None = None
        if legacy_path is not None and not self.path.exists() and Path(legacy_path).exists():
            old = _read_json(Path(legacy_path))  # số phút đã đặt ở chế độ "Ra khỏi nhà" cũ
            if old:
                self.settings = MonitorSettings.from_dict({**asdict(self.settings), **old, "active": False,
                                                           "since": 0.0})
                self.save()
        self.reload()

    @property
    def active(self) -> bool:
        return self.settings.active

    def reload(self) -> bool:
        """Đọc lại file nếu đã đổi. True nếu cài đặt thay đổi."""
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return False
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self._stamp:
            return False
        self._stamp = stamp
        data = _read_json(self.path)
        if not data:
            return False
        new = MonitorSettings.from_dict({**asdict(self.settings), **data})
        changed, self.settings = new != self.settings, new
        return changed

    def set_active(self, active: bool, now: float | None = None) -> MonitorSettings:
        self.reload()  # không ghi đè số phút bên kia vừa đổi
        if active != self.settings.active:
            self.settings = replace(self.settings, active=active,
                                    since=(time.time() if now is None else now) if active else 0.0)
            self.save()
        return self.settings

    def set_minutes(self, alert_minutes: float | None = None, repeat_minutes: float | None = None,
                    computer_minutes: float | None = None) -> MonitorSettings:
        """Đổi số phút (None = giữ nguyên). ``alert_minutes`` là của TV."""
        self.reload()
        s = self.settings
        self.settings = replace(
            s,
            alert_minutes=max(0.0, float(s.alert_minutes if alert_minutes is None else alert_minutes)),
            repeat_minutes=max(0.0, float(s.repeat_minutes if repeat_minutes is None else repeat_minutes)),
            computer_alert_minutes=max(0.0, float(s.computer_alert_minutes if computer_minutes is None
                                                  else computer_minutes)))
        self.save()
        return self.settings

    def save(self) -> None:
        _write_json(self.path, asdict(self.settings))
        st = self.path.stat()
        self._stamp = (st.st_mtime_ns, st.st_size)


class WatchAlerter:
    """Quyết định gửi báo cáo cho 1 hoạt động (logic thuần, có test). Mỗi lượt liên tục báo 1 lần (hoặc nhắc
    lại theo ``repeat_minutes``). Lượt kết thúc / tắt giám sát -> ``reset()`` để lượt sau báo lại."""

    def __init__(self, activity: str = TV) -> None:
        self.activity = activity
        self._fired_at: float | None = None  # số giây liên tục lúc báo gần nhất

    def reset(self) -> None:
        self._fired_at = None

    def check(self, settings: MonitorSettings, continuous_seconds: float, people: int = 1) -> dict[str, Any] | None:
        minutes = settings.minutes_for(self.activity)
        if not settings.active or minutes <= 0 or continuous_seconds < minutes * 60:
            return None
        last = self._fired_at
        if last is not None and (settings.repeat_minutes <= 0
                                 or continuous_seconds < last + settings.repeat_minutes * 60):
            return None
        self._fired_at = continuous_seconds
        who = f"{people} người" if people > 1 else "Có người"
        doing = "đang xem TV" if self.activity == TV else "đang ngồi chơi máy tính"
        message = f"{who} {doing} liên tục {fmt_duration(continuous_seconds)} (giới hạn {minutes:g} phút)"
        if self.activity == COMPUTER:
            message += " - bạn có thể tắt máy tính từ xa"
        return make_alert(minutes, continuous_seconds, people, message, self.activity)


def make_alert(threshold_minutes: float, watched_seconds: float, people: int, message: str,
               activity: str = TV) -> dict[str, Any]:
    """Báo cáo: ``device`` + ``actions`` để cửa sổ trung tâm / app hiện nút tắt thiết bị đó."""
    return {"time": time.time(), "type": "TV_WATCH_TIME" if activity == TV else "COMPUTER_USE_TIME",
            "kind": "MONITOR_CONTINUOUS", "device": activity, "actions": ["POWER_OFF"], "people": people,
            "threshold_minutes": threshold_minutes, "watched_seconds": round(watched_seconds, 1),
            "message": message}


def append_alert(path: Path, alert: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(alert, ensure_ascii=False) + "\n")


def read_alerts_since(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Các báo cáo mới từ vị trí ``offset`` (byte) -> (báo cáo, offset mới). File bị xoá -> đọc lại từ đầu."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return [], 0
    if size < offset:
        offset = 0
    alerts = []
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1  # chỉ đọc các dòng đã ghi xong
    for line in data[:end].splitlines():
        try:
            alerts.append(json.loads(line.decode("utf-8")))
        except ValueError:
            continue
    return alerts, offset + end


def write_live(path: Path, status: dict[str, Any]) -> None:
    _write_json(path, {**status, "updated_at": time.time()})


def clear_live(path: Path) -> None:
    """Camera tắt -> cửa sổ trung tâm không hiện trạng thái cũ."""
    _write_json(path, {"updated_at": 0})


def read_live(path: Path, max_age_seconds: float = 10.0) -> dict[str, Any]:
    """Trạng thái camera giám sát; {} nếu camera đã tắt (file cũ)."""
    data = _read_json(path)
    if time.time() - float(data.get("updated_at", 0)) > max_age_seconds:
        return {}
    return data
