"""Quy đổi thời gian học -> thời gian chơi (xem TV / chơi máy tính) và hẹn giờ tắt thiết bị.

Ví dụ: con học 10 phút, phụ huynh đặt tỉ lệ 2 phút học = 1 phút chơi -> quy đổi được 5 phút chơi.
Bắt đầu chơi trên TV -> hết 5 phút gửi lệnh tắt TV.

data/study/rewards.json: cửa sổ trung tâm và API cho app (app/api.py) cùng ghi -> mỗi lần đọc / ghi đều đọc lại
file nếu tiến trình kia vừa đổi (camera phòng con ghi study_log.json riêng):
    {"children": {"<profile_id>": {"name": "Bin",
                                    "converted_study_seconds": 600,   # giờ học đã đem đi quy đổi
                                    "reward_seconds": 300,            # giờ chơi còn lại chưa dùng
                                    "conversions": [{"at", "study_seconds", "reward_seconds",
                                                     "study_minutes", "play_minutes"}]}},
     "sessions": [{"id", "profile_id", "name", "device", "seconds", "start", "end",
                   "status": "running|done|stopped", "warned", "off_ok", "off_message", "ended_at"}]}

Thời điểm kết thúc lưu theo giờ thật (time.time) -> tắt cửa sổ rồi mở lại vẫn tính tiếp; nếu đã quá giờ
thì lệnh tắt được gửi ngay khi mở lại.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from .tracker import StudyLog, _read_json, _write_json


class RewardError(ValueError):
    pass


class RewardStore:
    def __init__(self, path: Path, study_log: StudyLog):
        self.path = Path(path)
        self.study_log = study_log
        self._sig: tuple[int, int] | None = None
        self.reload()

    def _signature(self) -> tuple[int, int] | None:
        try:
            st = self.path.stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size

    def reload(self) -> None:
        self.data = _read_json(self.path)
        self.data.setdefault("children", {})
        self.data.setdefault("sessions", [])
        self._sig = self._signature()

    def _sync(self) -> None:
        """Đọc lại file nếu tiến trình khác (cửa sổ trung tâm / API của app) vừa ghi."""
        if self._signature() != self._sig:
            self.reload()

    # ------------------------------------------------------------------ số dư

    def child(self, profile_id: str, name: str = "") -> dict[str, Any]:
        entry = self.data["children"].setdefault(
            profile_id, {"name": name, "converted_study_seconds": 0.0, "reward_seconds": 0.0, "conversions": []})
        if name:
            entry["name"] = name
        return entry

    def available_study_seconds(self, profile_id: str) -> float:
        """Giờ học chưa quy đổi = tổng giờ học (camera đếm) - phần đã quy đổi."""
        self._sync()
        converted = float((self.data["children"].get(profile_id) or {}).get("converted_study_seconds", 0.0))
        return max(0.0, self.study_log.total(profile_id) - converted)

    def reward_seconds(self, profile_id: str) -> float:
        self._sync()
        return float((self.data["children"].get(profile_id) or {}).get("reward_seconds", 0.0))

    def convert(self, profile_id: str, name: str, study_minutes: float, play_minutes: float,
                study_seconds: float | None = None, now: float | None = None) -> tuple[float, float]:
        """Đổi giờ học (mặc định: toàn bộ phần chưa quy đổi) theo tỉ lệ study_minutes : play_minutes.
        Trả về (giây học đã dùng, giây chơi nhận được)."""
        self._sync()
        if study_minutes <= 0 or play_minutes <= 0:
            raise RewardError("Tỉ lệ quy đổi phải lớn hơn 0")
        available = self.available_study_seconds(profile_id)
        use = available if study_seconds is None else min(float(study_seconds), available)
        if use <= 0:
            raise RewardError("Chưa có thời gian học nào để quy đổi")
        gained = use * float(play_minutes) / float(study_minutes)
        entry = self.child(profile_id, name)
        entry["converted_study_seconds"] = float(entry.get("converted_study_seconds", 0.0)) + use
        entry["reward_seconds"] = float(entry.get("reward_seconds", 0.0)) + gained
        entry.setdefault("conversions", []).append({
            "at": time.time() if now is None else now, "study_seconds": round(use, 1),
            "reward_seconds": round(gained, 1), "study_minutes": study_minutes, "play_minutes": play_minutes})
        self.save()
        return use, gained

    # ------------------------------------------------------------------ giờ chơi

    def running(self, profile_id: str | None = None) -> list[dict[str, Any]]:
        self._sync()
        return [s for s in self.data["sessions"]
                if s.get("status") == "running" and (profile_id is None or s.get("profile_id") == profile_id)]

    def start(self, profile_id: str, name: str, device: str, now: float | None = None,
              seconds: float | None = None) -> dict[str, Any]:
        """Bắt đầu giờ chơi trên `device` (tv / computer), mặc định dùng hết số giờ chơi còn lại."""
        self._sync()
        now = time.time() if now is None else now
        if self.running(profile_id):
            raise RewardError(f"{name} đang có giờ chơi chạy, dừng trước khi bắt đầu lượt mới")
        if any(s.get("device") == device for s in self.running()):
            raise RewardError("Thiết bị này đang được dùng cho một giờ chơi khác")
        balance = self.reward_seconds(profile_id)
        use = balance if seconds is None else min(float(seconds), balance)
        if use < 1:
            raise RewardError("Chưa có giờ chơi. Hãy quy đổi thời gian học trước")
        entry = self.child(profile_id, name)
        entry["reward_seconds"] = balance - use
        session = {"id": uuid.uuid4().hex[:10], "profile_id": profile_id, "name": name, "device": device,
                   "seconds": round(use, 1), "start": now, "end": now + use, "status": "running", "warned": False}
        self.data["sessions"].append(session)
        self.save()
        return session

    @staticmethod
    def remaining(session: dict[str, Any], now: float | None = None) -> float:
        now = time.time() if now is None else now
        return max(0.0, float(session["end"]) - now)

    def stop(self, session_id: str, now: float | None = None) -> dict[str, Any] | None:
        """Dừng sớm: phần giờ chơi chưa dùng được trả lại số dư."""
        self._sync()
        now = time.time() if now is None else now
        for s in self.running():
            if s["id"] == session_id:
                left = self.remaining(s, now)
                entry = self.child(s["profile_id"])
                entry["reward_seconds"] = float(entry.get("reward_seconds", 0.0)) + left
                s.update(status="stopped", ended_at=now, returned_seconds=round(left, 1))
                self.save()
                return s
        return None

    def due(self, now: float | None = None) -> list[dict[str, Any]]:
        """Các giờ chơi đã hết -> cần gửi lệnh tắt thiết bị."""
        now = time.time() if now is None else now
        return [s for s in self.running() if float(s["end"]) <= now]

    def to_warn(self, warn_before_seconds: float, now: float | None = None) -> list[dict[str, Any]]:
        """Các giờ chơi sắp hết (mỗi lượt báo 1 lần)."""
        self._sync()
        now = time.time() if now is None else now
        out = []
        for s in self.running():
            if not s.get("warned") and 0 < self.remaining(s, now) <= warn_before_seconds:
                s["warned"] = True
                out.append(s)
        if out:
            self.save()
        return out

    def finish(self, session_id: str, off_ok: bool, off_message: str, now: float | None = None) -> None:
        self._sync()
        for s in self.data["sessions"]:
            if s["id"] == session_id and s.get("status") == "running":
                s.update(status="done", ended_at=time.time() if now is None else now,
                         off_ok=off_ok, off_message=off_message)
        self.save()

    def history(self, profile_id: str, limit: int = 20) -> list[dict[str, Any]]:
        self._sync()
        conv = [{"type": "convert", **c} for c in (self.data["children"].get(profile_id) or {}).get("conversions", [])]
        sess = [{"type": "session", "at": s["start"], **s} for s in self.data["sessions"]
                if s.get("profile_id") == profile_id]
        return sorted(conv + sess, key=lambda x: x.get("at", 0), reverse=True)[:limit]

    def save(self) -> None:
        _write_json(self.path, self.data)
        self._sig = self._signature()
