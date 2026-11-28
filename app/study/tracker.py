"""Đếm thời gian học = thời gian camera phòng con nhận ra khuôn mặt của con (đã qua chống giả mạo).

``StudyTracker`` (logic thuần, có test):
- Mặt khuất khỏi camera ngắn hơn ``grace_seconds`` (cúi xuống viết, quay sang lấy sách) vẫn tính là học.
- Một lượt ngồi học chỉ được cộng khi kéo dài >= ``min_session_seconds`` (đi ngang qua không tính).
  Khi đã đủ, thời gian được cộng dần theo thời gian thực.

``StudyLog``: data/study/study_log.json, CHỈ tiến trình camera phòng con ghi (tránh 2 nơi cùng ghi 1 file):
    {"children": {"<profile_id>": {"name": "Bin", "total_seconds": 1234.5,
                                    "days": {"2026-11-23": 600.0}, "updated_at": 1764000000.0}}}
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("perception.study")


@dataclass
class StudyTracker:
    grace_seconds: float = 8.0
    min_session_seconds: float = 20.0

    def __post_init__(self) -> None:
        self.session_start: float | None = None  # bắt đầu lượt ngồi học hiện tại
        self.last_seen: float | None = None
        self.counted_until: float | None = None  # đã cộng thời gian tới mốc này
        self.session_seconds = 0.0

    @property
    def studying(self) -> bool:
        return self.session_start is not None

    @property
    def counting(self) -> bool:
        """Lượt ngồi học hiện tại đã đủ dài và đang được cộng giờ."""
        return self.session_start is not None and self.counted_until is not None \
            and self.counted_until > self.session_start

    def update(self, present: bool, now: float) -> float:
        """Một khung hình. Trả về số giây học được cộng thêm.

        Lúc vắng mặt không cộng gì; quay lại trong ``grace_seconds`` thì khoảng vắng được cộng bù,
        vắng lâu hơn thì lượt học kết thúc ở lần cuối còn thấy mặt."""
        if not present:
            if self.last_seen is not None and now - self.last_seen > self.grace_seconds:
                self._close()
            return 0.0
        if self.session_start is None or self.last_seen is None or now - self.last_seen > self.grace_seconds:
            self._close()
            self.session_start = now
            self.counted_until = now
        self.last_seen = now
        return self._count(now)

    def _count(self, until: float) -> float:
        if self.session_start is None or self.counted_until is None or until <= self.counted_until:
            return 0.0
        if until - self.session_start < self.min_session_seconds:
            return 0.0  # chưa đủ dài: chưa cộng (khi đủ sẽ cộng bù từ đầu lượt)
        added = until - self.counted_until
        self.counted_until = until
        self.session_seconds += added
        return added

    def _close(self) -> None:
        self.session_start = None
        self.counted_until = None
        self.last_seen = None
        self.session_seconds = 0.0


def today(ts: float | None = None) -> str:
    return (datetime.fromtimestamp(ts) if ts else datetime.now()).date().isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8") or "{}")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("Không đọc được %s: %s", path, exc)
        return {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class StudyLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = _read_json(self.path)
        self.data.setdefault("children", {})
        self._dirty = False

    def reload(self) -> None:
        self.data = _read_json(self.path)
        self.data.setdefault("children", {})

    def child(self, profile_id: str) -> dict[str, Any]:
        return self.data["children"].get(profile_id) or {}

    def add(self, profile_id: str, name: str, seconds: float, ts: float | None = None) -> None:
        if seconds <= 0:
            return
        ts = time.time() if ts is None else ts
        entry = self.data["children"].setdefault(profile_id, {"name": name, "total_seconds": 0.0, "days": {}})
        entry["name"] = name
        entry["total_seconds"] = float(entry.get("total_seconds", 0.0)) + seconds
        day = today(ts)
        entry.setdefault("days", {})[day] = float(entry["days"].get(day, 0.0)) + seconds
        entry["updated_at"] = ts
        self._dirty = True

    def total(self, profile_id: str) -> float:
        return float(self.child(profile_id).get("total_seconds", 0.0))

    def on_day(self, profile_id: str, day: str | date | None = None) -> float:
        key = (day.isoformat() if isinstance(day, date) else day) or today()
        return float((self.child(profile_id).get("days") or {}).get(key, 0.0))

    def flush(self) -> None:
        if self._dirty:
            _write_json(self.path, self.data)
            self._dirty = False


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
