"""Camera giám sát: chế độ "Giám sát con chơi game, xem TV", đếm giờ xem TV / ngồi máy tính, khi nào báo cáo,
đọc báo cáo mới, thông báo Windows."""

from __future__ import annotations

import json

from app.notify import toast_script
from app.tv.mode import ActivityCounter, is_using_computer, is_watching, step_minutes
from app.tv.scene import LAPTOP, Computer, SceneState, ScreenState, TvBox
from app.tv.watch import (
    COMPUTER,
    MonitorMode,
    MonitorSettings,
    WatchAlerter,
    append_alert,
    clear_live,
    make_alert,
    read_alerts_since,
    read_live,
    write_live,
)

ON_30 = MonitorSettings(active=True, alert_minutes=30)
OFF_30 = MonitorSettings(active=False, alert_minutes=30)
PERSON = TvBox(50, 150, 200, 470, 0.9)
TV = TvBox(250, 150, 600, 330, 0.9)
ON, OFF = ScreenState(True, 150, 2, 5), ScreenState(False, 10, 0.1, 0)


# ---------------------------------------------------------------- chế độ giám sát

def test_away_settings_from_dict_and_describe():
    s = MonitorSettings.from_dict({"active": "true", "alert_minutes": "45", "repeat_minutes": None, "since": "x"})
    assert s == MonitorSettings(True, 0.0, 45.0, 0.0)
    assert s.describe() == "liên tục xem TV > 45 phút, ngồi máy tính > 30 phút"
    assert "nhắc lại mỗi 10 phút" in MonitorSettings(alert_minutes=30, repeat_minutes=10).describe()
    assert MonitorSettings.from_dict({"alert_minutes": -5}).alert_minutes == 0


def test_away_mode_shared_between_launcher_and_camera(tmp_path):
    path = tmp_path / "away.json"
    launcher_side = MonitorMode(path, default_minutes=30)
    camera_side = MonitorMode(path, default_minutes=30)
    assert not launcher_side.active and launcher_side.settings.alert_minutes == 30  # chưa có file: ở nhà

    launcher_side.set_active(True, now=1000.0)  # bấm nút "Bật giám sát"
    assert camera_side.reload() and camera_side.active and camera_side.settings.since == 1000.0
    assert not camera_side.reload()  # file không đổi -> không đọc lại

    camera_side.set_minutes(20)  # phím - trên cửa sổ camera
    camera_side.set_active(False)  # phím G: tắt giám sát
    assert launcher_side.reload() and not launcher_side.active
    assert launcher_side.settings.alert_minutes == 20 and launcher_side.settings.since == 0
    assert json.loads(path.read_text(encoding="utf-8"))["alert_minutes"] == 20


def test_set_active_keeps_minutes_changed_by_other_side(tmp_path):
    path = tmp_path / "away.json"
    a, b = MonitorMode(path), MonitorMode(path)
    a.set_minutes(45, 5)
    b.set_active(True)  # b chưa reload: không được ghi đè 45 phút bằng 30
    assert MonitorMode(path).settings == MonitorSettings(True, b.settings.since, 45.0, 5.0)


def test_step_minutes():
    assert step_minutes(30, True) == 35 and step_minutes(30, False) == 25
    assert step_minutes(3, True) == 4 and step_minutes(5, False) == 4
    assert step_minutes(1, False) == 1


# ---------------------------------------------------------------- có người + TV bật

def test_is_watching_needs_person_and_tv_on():
    assert is_watching(SceneState(TV, ON, [PERSON]), "tv_in_view")
    assert not is_watching(SceneState(TV, OFF, [PERSON]), "tv_in_view")  # TV tắt
    assert not is_watching(SceneState(None, None, [PERSON]), "tv_in_view")  # không thấy TV
    assert not is_watching(SceneState(TV, ON, []), "tv_in_view")  # TV bật nhưng không có ai
    assert is_watching(SceneState(None, None, [PERSON]), "camera_on_tv")


# ---------------------------------------------------------------- khi nào báo cáo

def test_alert_fires_once_per_session():
    alerter = WatchAlerter()
    assert alerter.check(ON_30, 29 * 60) is None
    alert = alerter.check(ON_30, 30 * 60)
    assert alert["kind"] == "MONITOR_CONTINUOUS" and alert["threshold_minutes"] == 30 and alert["device"] == "tv"
    assert alert["message"] == "Có người đang xem TV liên tục 30:00 (giới hạn 30 phút)"
    assert alerter.check(ON_30, 50 * 60) is None  # không nhắc lại
    alerter.reset()
    assert alerter.check(ON_30, 31 * 60, people=2)["message"].startswith("2 người")


def test_repeat_reminder_and_inactive():
    s = MonitorSettings(active=True, alert_minutes=30, repeat_minutes=10)
    alerter = WatchAlerter()
    assert [m for m in range(0, 61) if alerter.check(s, m * 60)] == [30, 40, 50, 60]
    assert WatchAlerter().check(OFF_30, 999 * 60) is None  # không giám sát: không báo
    assert WatchAlerter().check(MonitorSettings(active=True, alert_minutes=0), 999 * 60) is None


def run_counter(counter: AwayWatchCounter, settings_at, watching_at, until: float, step: float = 1.0):
    alerts, t = [], 0.0
    while t <= until:
        _, alert = counter.update(settings_at(t), watching_at(t), 1, t)
        if alert:
            alerts.append((t, alert))
        t += step
    return alerts


def test_counter_reports_after_30_minutes_when_monitoring():
    """Đang giám sát, có người xem TV 35 phút (2 lần đi lấy nước 10 s) -> báo đúng 1 lần ở phút 30."""
    counter = ActivityCounter("tv", grace_seconds=15, min_session_seconds=30)
    alerts = run_counter(counter, lambda t: ON_30, lambda t: not (600 <= t < 610 or 1200 <= t < 1210), 35 * 60)
    assert len(alerts) == 1 and 30 * 60 <= alerts[0][0] < 30 * 60 + 2


def test_counter_does_nothing_when_off_and_starts_from_zero_when_turned_on():
    counter = ActivityCounter("tv", grace_seconds=15, min_session_seconds=30)
    # chưa giám sát 20 phút (có người xem TV) rồi mới bật giám sát: chỉ tính từ lúc bật
    alerts = run_counter(counter, lambda t: ON_30 if t >= 20 * 60 else OFF_30, lambda t: True, 55 * 60)
    assert len(alerts) == 1 and 50 * 60 <= alerts[0][0] < 50 * 60 + 2


def test_counter_long_break_starts_new_session_and_turning_off_resets():
    counter = ActivityCounter("tv", grace_seconds=15, min_session_seconds=30)
    # xem 20 phút, nghỉ 5 phút (TV tắt), xem tiếp 20 phút -> không lượt nào đủ 30 phút liên tục
    assert run_counter(counter, lambda t: ON_30, lambda t: not (20 * 60 <= t < 25 * 60), 45 * 60) == []
    counter = ActivityCounter("tv", grace_seconds=15, min_session_seconds=30)
    run_counter(counter, lambda t: ON_30, lambda t: True, 10 * 60)
    assert counter.continuous > 9 * 60
    counter.update(OFF_30, True, 1, 10 * 60 + 1)  # tắt giám sát
    assert counter.continuous == 0 and not counter.tracker.studying


# ---------------------------------------------------------------- file báo cáo / trạng thái

def test_alerts_are_read_incrementally(tmp_path):
    path = tmp_path / "alerts.jsonl"
    assert read_alerts_since(path, 0) == ([], 0)
    append_alert(path, make_alert(30, 1800, 1, "Có người xem TV 30 phút"))
    alerts, offset = read_alerts_since(path, 0)
    assert [a["message"] for a in alerts] == ["Có người xem TV 30 phút"]
    with open(path, "ab") as f:
        f.write('{"message": "đang ghi dở'.encode("utf-8"))  # dòng chưa ghi xong: chưa đọc
    assert read_alerts_since(path, offset) == ([], offset)
    with open(path, "ab") as f:
        f.write(' xong"}\n'.encode("utf-8"))
    alerts, _ = read_alerts_since(path, offset)
    assert alerts[0]["message"] == "đang ghi dở xong"
    path.write_text("", encoding="utf-8")  # file bị xoá / làm mới -> đọc lại từ đầu
    assert read_alerts_since(path, offset)[1] == 0


def test_live_status_expires_and_clears(tmp_path):
    path = tmp_path / "live.json"
    write_live(path, {"active": True, "people": 1, "counting": True, "continuous_seconds": 60})
    assert read_live(path)["people"] == 1
    assert read_live(path, max_age_seconds=-1) == {}  # file cũ -> camera đã tắt
    clear_live(path)
    assert read_live(path) == {}


def test_toast_script_escapes_user_text():
    script = toast_script("SYNA", "Bin's TV <30 phút> & $HOME \"x\"")
    assert "Bin''s" in script  # ' nhân đôi trong chuỗi ngoặc đơn PowerShell
    assert "&lt;30 phút&gt; &amp;" in script  # ký tự đặc biệt của XML
    assert "$HOME" in script and "$x.LoadXml('" in script  # nằm trong chuỗi ngoặc đơn: không bị diễn giải


def test_launcher_has_monitor_button():
    from app.config import load_settings
    from app.launcher import build_command, camera_configs

    cams = camera_configs(load_settings())
    assert cams["tv_room"]["mode"] == "tv"
    cmd = build_command(cams["tv_room"], dry_run=True, python="py")
    assert cmd[cmd.index("--mode") + 1] == "tv" and "--dry-run" not in cmd




def test_legacy_away_file_is_migrated_but_not_activated(tmp_path):
    legacy = tmp_path / "away.json"
    legacy.write_text(json.dumps({"active": True, "since": 5.0, "alert_minutes": 12, "repeat_minutes": 3}),
                      encoding="utf-8")
    mode = MonitorMode(tmp_path / "monitor.json", 30, 25, legacy_path=legacy)
    assert mode.settings == MonitorSettings(False, 0.0, 12.0, 3.0, 25.0)  # giữ số phút, không tự bật giám sát
    assert (tmp_path / "monitor.json").exists()


def test_tv_alert_offers_remote_power_off():
    alert = WatchAlerter().check(ON_30, 30 * 60)
    assert alert["device"] == "tv" and alert["type"] == "TV_WATCH_TIME" and alert["actions"] == ["POWER_OFF"]


# ---------------------------------------------------------------- máy tính (laptop / PC)

def test_monitor_settings_computer_minutes():
    s = MonitorSettings(active=True, alert_minutes=60, computer_alert_minutes=20, repeat_minutes=5)
    assert s.minutes_for("tv") == 60 and s.minutes_for(COMPUTER) == 20
    assert s.describe() == "liên tục xem TV > 60 phút, ngồi máy tính > 20 phút, nhắc lại mỗi 5 phút"


def test_set_minutes_changes_only_given_fields(tmp_path):
    mode = MonitorMode(tmp_path / "monitor.json", 30, 45)
    assert mode.settings.computer_alert_minutes == 45
    mode.set_minutes(computer_minutes=20)
    assert (mode.settings.alert_minutes, mode.settings.computer_alert_minutes) == (30, 20)
    mode.set_minutes(40)
    assert (mode.settings.alert_minutes, mode.settings.computer_alert_minutes) == (40, 20)


def test_is_using_computer_needs_someone_at_the_computer():
    laptop = TvBox(300, 300, 400, 360, 0.9)
    assert is_using_computer(SceneState(None, None, [PERSON], [Computer(laptop, LAPTOP, 1)]))
    assert not is_using_computer(SceneState(None, None, [PERSON], [Computer(laptop, LAPTOP, 0)]))
    assert not is_using_computer(SceneState(TV, ON, [PERSON]))  # xem TV không phải chơi máy tính


def test_computer_alert_offers_remote_power_off():
    s = MonitorSettings(active=True, alert_minutes=60, computer_alert_minutes=20)
    alerter = WatchAlerter(COMPUTER)
    assert alerter.check(s, 19 * 60) is None  # ngưỡng máy tính là 20 phút, không phải 60
    alert = alerter.check(s, 20 * 60)
    assert alert["device"] == COMPUTER and alert["type"] == "COMPUTER_USE_TIME"
    assert alert["actions"] == ["POWER_OFF"] and alert["threshold_minutes"] == 20
    assert alert["message"].startswith("Có người đang ngồi chơi máy tính liên tục 20:00 (giới hạn 20 phút)")
    assert "tắt máy tính từ xa" in alert["message"]


def test_tv_and_computer_are_counted_separately():
    """Xem TV 15 phút rồi chơi máy tính 25 phút: TV (giới hạn 30) không báo, máy tính (giới hạn 20) báo ở phút 35."""
    s = MonitorSettings(active=True, alert_minutes=30, computer_alert_minutes=20)
    tv, pc = ActivityCounter("tv", 15, 30), ActivityCounter(COMPUTER, 15, 30)
    alerts, t = [], 0.0
    while t <= 40 * 60:
        for counter, doing in ((tv, t < 15 * 60), (pc, t >= 15 * 60)):
            _, alert = counter.update(s, doing, 1, t)
            if alert:
                alerts.append((t, alert["device"]))
        t += 1.0
    assert len(alerts) == 1 and alerts[0][1] == COMPUTER and 35 * 60 <= alerts[0][0] < 35 * 60 + 2
