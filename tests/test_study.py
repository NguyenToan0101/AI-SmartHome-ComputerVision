"""Phòng con: đếm giờ học, quy đổi giờ chơi, hẹn giờ tắt thiết bị; lệnh thiết bị; launcher (phần thuần)."""

from __future__ import annotations

import pytest

from app.command.home_actions import HomeActions
from app.config import load_settings
from app.intent.models import CommandStatus, ExecutionResult
from app.study.rewards import RewardError, RewardStore
from app.study.tracker import StudyLog, StudyTracker, fmt_duration

# ---------------------------------------------------------------- đếm giờ học


def feed(tracker: StudyTracker, start: float, end: float, present: bool, step: float = 0.5) -> float:
    total, t = 0.0, start
    while t <= end + 1e-9:
        total += tracker.update(present, t)
        t += step
    return total


def test_short_visit_is_not_counted():
    tr = StudyTracker(grace_seconds=5, min_session_seconds=20)
    assert feed(tr, 0, 10, True) == 0  # đi ngang qua 10 giây
    assert feed(tr, 10.5, 30, False) == 0
    assert not tr.studying


def test_long_session_is_counted_with_backfill():
    tr = StudyTracker(grace_seconds=5, min_session_seconds=20)
    total = feed(tr, 0, 60, True)
    assert total == pytest.approx(60, abs=0.6)  # đủ 20 s thì cộng bù từ đầu
    assert tr.counting


def test_short_absence_counts_long_absence_ends_session():
    tr = StudyTracker(grace_seconds=8, min_session_seconds=10)
    total = feed(tr, 0, 30, True)
    total += feed(tr, 30.5, 35, False)  # cúi xuống viết 5 s
    total += feed(tr, 35.5, 50, True)
    assert total == pytest.approx(50, abs=0.6)  # khoảng vắng 5 s vẫn tính
    total += feed(tr, 50.5, 120, False)  # rời bàn 70 s
    assert total == pytest.approx(50, abs=0.6)  # không cộng lúc vắng
    assert not tr.studying
    total += feed(tr, 120.5, 125, True)  # quay lại: lượt mới, chưa đủ 10 s
    assert total == pytest.approx(50, abs=0.6)


def test_study_log_per_day_and_persist(tmp_path):
    log = StudyLog(tmp_path / "study_log.json")
    log.add("kid", "Bin", 300, ts=1_764_000_000)
    log.add("kid", "Bin", 120, ts=1_764_000_100)
    log.flush()
    again = StudyLog(tmp_path / "study_log.json")
    assert again.total("kid") == 420
    assert sum(again.child("kid")["days"].values()) == 420
    assert again.total("nobody") == 0


def test_fmt_duration():
    assert fmt_duration(65) == "01:05"
    assert fmt_duration(3725) == "1:02:05"


# ---------------------------------------------------------------- quy đổi + giờ chơi

@pytest.fixture
def store(tmp_path):
    log = StudyLog(tmp_path / "study_log.json")
    log.add("kid", "Bin", 600)  # học 10 phút
    return RewardStore(tmp_path / "rewards.json", log)


def test_example_10_minutes_at_2_to_1_gives_5_minutes(store):
    used, gained = store.convert("kid", "Bin", study_minutes=2, play_minutes=1)
    assert used == 600 and gained == 300
    assert store.available_study_seconds("kid") == 0
    assert store.reward_seconds("kid") == 300
    with pytest.raises(RewardError):
        store.convert("kid", "Bin", 2, 1)  # không còn giờ học để đổi


def test_partial_conversion_and_new_study_time(store):
    store.convert("kid", "Bin", 2, 1, study_seconds=240)
    assert store.available_study_seconds("kid") == 360
    store.study_log.add("kid", "Bin", 60)  # học thêm 1 phút
    assert store.available_study_seconds("kid") == 420


def test_play_session_expires_once_and_is_saved(store, tmp_path):
    store.convert("kid", "Bin", 2, 1)
    session = store.start("kid", "Bin", "tv", now=1000.0)
    assert session["seconds"] == 300 and session["end"] == 1300.0
    assert store.reward_seconds("kid") == 0
    with pytest.raises(RewardError):
        store.start("kid", "Bin", "computer", now=1001.0)  # đang có lượt chạy
    assert store.to_warn(60, now=1200.0) == []
    assert [s["id"] for s in store.to_warn(60, now=1250.0)] == [session["id"]]
    assert store.to_warn(60, now=1260.0) == []  # chỉ báo 1 lần
    assert store.due(now=1299.0) == []
    assert [s["id"] for s in store.due(now=1300.0)] == [session["id"]]
    reopened = RewardStore(tmp_path / "rewards.json", store.study_log)  # tắt cửa sổ rồi mở lại
    assert [s["id"] for s in reopened.due(now=5000.0)] == [session["id"]]
    store.finish(session["id"], True, "TV: POWER_OFF thành công", now=1300.5)
    assert store.due(now=2000.0) == [] and store.running() == []


def test_stop_early_returns_remaining_time(store):
    store.convert("kid", "Bin", 2, 1)
    session = store.start("kid", "Bin", "computer", now=0.0)
    store.stop(session["id"], now=100.0)
    assert store.reward_seconds("kid") == pytest.approx(200)
    assert store.running() == []
    sessions = [h for h in store.history("kid") if h["type"] == "session"]
    assert sessions[0]["status"] == "stopped" and sessions[0]["returned_seconds"] == 200


def test_cannot_play_without_reward(store):
    with pytest.raises(RewardError):
        store.start("kid", "Bin", "tv")
    with pytest.raises(RewardError):
        store.convert("kid", "Bin", 0, 1)


# ---------------------------------------------------------------- lệnh thiết bị

class FakeDispatcher:
    def __init__(self, success=True):
        self.sent = []
        self.success = success

    def dispatch(self, intent):
        self.sent.append((intent.device_id, intent.action, intent.source))
        return ExecutionResult(intent.device_id, intent.action,
                               CommandStatus.SUCCEEDED if self.success else CommandStatus.FAILED,
                               success=self.success, message="", error_code=None if self.success else "X")


def settings_with(devices):
    s = load_settings()
    object.__setattr__(s, "home", {"devices": devices})
    return s


def test_home_actions_send_configured_commands():
    fake = FakeDispatcher()
    actions = HomeActions(settings_with({"tv": {"id": "tv-1"}, "main_door": {"id": "door-1", "action": "UNLOCK"},
                                         "garage_door": {"id": "g-1"}}), dispatcher_factory=lambda: fake)
    assert actions.power_off("tv").ok
    assert actions.open_main_door().ok
    assert actions.open_garage().ok
    assert fake.sent == [("tv-1", "POWER_OFF", "STUDY_REWARD"), ("door-1", "UNLOCK", "FACE_DOOR"),
                         ("g-1", "OPEN", "PLATE_GARAGE")]


def test_home_actions_never_send_without_id_or_in_dry_run():
    fake = FakeDispatcher()
    no_id = HomeActions(settings_with({"tv": {"id": ""}}), dispatcher_factory=lambda: fake)
    out = no_id.power_off("tv")
    assert not out.ok and not out.sent and "chưa cấu hình" in out.message
    dry = HomeActions(settings_with({"tv": {"id": "tv-1"}}), dry_run=True, dispatcher_factory=lambda: fake)
    out = dry.power_off("tv")
    assert out.ok and not out.sent
    assert fake.sent == []
    failing = HomeActions(settings_with({"tv": {"id": "tv-1"}}), dispatcher_factory=lambda: FakeDispatcher(False))
    assert not failing.power_off("tv").ok


# ---------------------------------------------------------------- launcher (phần thuần)

def test_launcher_commands_and_camera_conflicts():
    from app.launcher import build_command, camera_configs, enroll_command, source_key

    cams = camera_configs(load_settings())
    assert list(cams) == ["living_room", "garage", "kid_room", "front_door", "tv_room"]
    assert build_command(cams["living_room"], dry_run=True, python="py")[:5] == \
        ["py", "-m", "app.main", "--mode", "gesture"]
    cmd = build_command(cams["kid_room"], child="Bin", python="py")
    assert cmd[cmd.index("--mode") + 1] == "study" and cmd[-2:] == ["--child", "Bin"]
    assert "--dry-run" not in build_command(cams["kid_room"], dry_run=True, python="py")
    assert "--dry-run" in build_command(cams["garage"], dry_run=True, python="py")
    enroll = enroll_command(cams["front_door"], "Toàn", overwrite=True, python="py")
    assert "--enroll-only" in enroll and enroll[-1] == "--yes"
    door = {"mode": "door", "camera": "auto", "index": 0}
    gesture = {"mode": "gesture", "camera": "webcam", "index": 0}
    assert source_key(door, realsense_present=True) == "realsense"
    assert source_key(door, realsense_present=False) == source_key(gesture, False) == "webcam:0"
    assert source_key({"mode": "garage", "camera": "webcam", "index": 1}, True) == "webcam:1"


def test_gesture_can_run_on_realsense():
    from app.launcher import build_command, source_key

    gesture = {"mode": "gesture", "camera": "realsense", "index": 0}
    cmd = build_command(gesture, python="py")
    assert cmd[cmd.index("--camera") + 1] == "realsense"
    assert source_key(gesture, realsense_present=True) == "realsense"  # dùng chung D455 với các nút khác
