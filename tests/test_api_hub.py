"""API cho app Hesta: garage, phòng con (giờ học -> giờ chơi, hẹn giờ tắt), camera hub."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

import app.api as api
from app.api import app
from app.command.home_actions import ActionOutcome


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_data_root", lambda: tmp_path)
    monkeypatch.setattr(api, "_people", lambda: [("Bin", "bin")])
    monkeypatch.setattr(api, "_parent_pin", lambda: "")
    return TestClient(app)


class FakeActions:
    def __init__(self):
        self.calls = []

    def power_on(self, device, source="STUDY_REWARD"):
        self.calls.append(("on", device))
        return ActionOutcome(True, True, f"{device}: POWER_ON thành công")

    def power_off(self, device, source="STUDY_REWARD"):
        self.calls.append(("off", device))
        return ActionOutcome(True, True, f"{device}: POWER_OFF thành công")


def test_garage_plates_and_settings(client):
    resp = client.post("/garage/plates", json={"plate": "30a-123.45", "owner": "Bố"})
    assert resp.status_code == 200
    assert resp.json()["plate"] == {"plate": "30A12345", "display": "30A-123.45", "owner": "Bố", "note": ""}
    assert client.post("/garage/plates", json={"plate": "XYZ"}).status_code == 422

    data = client.get("/garage").json()
    assert [p["plate"] for p in data["plates"]] == ["30A12345"] and data["events"] == []
    assert data["camera"]["key"] == "garage"

    assert client.put("/garage/settings", json={"antiSpoof": False}).json() == {"antiSpoof": False}
    assert client.get("/garage").json()["antiSpoof"] is False
    assert client.delete("/garage/plates/30A12345").status_code == 200
    assert client.delete("/garage/plates/30A12345").status_code == 404


def test_garage_events_newest_first(client, tmp_path):
    path = tmp_path / "data/garage/events.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"time": 1, "plate": "30A12345", "allowed": true, "opened": true}\n'
                    '{"time": 2, "plate": "51G67890", "allowed": false}\n', encoding="utf-8")
    events = client.get("/garage/events").json()["events"]
    assert [e["verdict"] for e in events] == ["UNKNOWN", "OPENED"]
    assert events[1]["display"] == "30A-123.45"


def _study(tmp_path, seconds: float):
    from app.study.mode import STUDY_LOG
    from app.study.tracker import StudyLog

    log = StudyLog(tmp_path / STUDY_LOG)
    log.add("bin", "Bin", seconds)
    log.flush()


def test_study_convert_play_and_stop(client, tmp_path, monkeypatch):
    actions = FakeActions()
    monkeypatch.setattr(api, "_home_actions", lambda: actions)
    _study(tmp_path, 600)

    child = client.get("/study").json()["children"][0]
    assert child["id"] == "bin" and child["todaySeconds"] == 600 and child["availableSeconds"] == 600
    assert len(child["week"]) == 7 and child["week"][-1]["seconds"] == 600

    resp = client.post("/study/children/bin/convert", json={"studyMinutes": 2, "playMinutes": 1})
    assert resp.status_code == 200
    assert resp.json()["gainedSeconds"] == 300 and resp.json()["child"]["rewardSeconds"] == 300
    assert client.post("/study/children/bin/convert", json={"studyMinutes": 2, "playMinutes": 1}).status_code == 409
    assert client.post("/study/children/nobody/convert", json={"studyMinutes": 2, "playMinutes": 1}
                       ).status_code == 404

    resp = client.post("/study/children/bin/play", json={"device": "tv", "minutes": 2, "powerOn": True})
    assert resp.status_code == 200
    session = resp.json()["session"]
    assert session["seconds"] == 120 and session["status"] == "running" and actions.calls == [("on", "tv")]
    assert client.post("/study/children/bin/play", json={"device": "computer"}).status_code == 409
    assert client.post("/study/children/bin/play", json={"device": "fridge"}).status_code == 422

    resp = client.post(f"/study/sessions/{session['id']}/stop")
    assert resp.status_code == 200 and actions.calls[-1] == ("off", "tv")
    child = client.get("/study").json()["children"][0]
    assert child["running"] is None and child["rewardSeconds"] == pytest.approx(300, abs=2)
    assert {h["type"] for h in child["history"]} == {"convert", "session"}


def test_parent_pin_required(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_parent_pin", lambda: "1234")
    _study(tmp_path, 600)
    body = {"studyMinutes": 2, "playMinutes": 1}
    assert client.post("/study/children/bin/convert", json=body).status_code == 403
    assert client.post("/study/children/bin/convert", json=body, headers={"X-Parent-Pin": "0000"}).status_code == 403
    assert client.post("/study/children/bin/convert", json=body, headers={"X-Parent-Pin": "1234"}).status_code == 200
    assert client.get("/study").json()["pinRequired"] is True


def test_play_scheduler_warns_then_powers_off(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_data_root", lambda: tmp_path)
    _study(tmp_path, 600)
    _, rewards = api._study_stores()
    rewards.convert("bin", "Bin", 2, 1)
    session = rewards.start("bin", "Bin", "computer", seconds=30)

    actions, notes = FakeActions(), []
    assert api._play_scheduler_tick(rewards, lambda: actions, lambda t, m: notes.append(t)) == []
    assert notes == ["Sắp hết giờ chơi"]  # còn 30 giây <= 60 giây báo trước

    session_file = api._study_stores()[1]  # tiến trình khác (app) cũng đọc đúng file
    assert session_file.running("bin")[0]["warned"] is True
    monkeypatch.setattr(time, "time", lambda: session["end"] + 1)
    assert api._play_scheduler_tick(rewards, lambda: actions, lambda t, m: notes.append(t)) == [session["id"]]
    assert actions.calls == [("off", "computer")] and notes[-1] == "Hết giờ chơi"
    assert api._study_stores()[1].running() == []


def test_reward_store_sees_changes_from_other_process(tmp_path):
    from app.study.rewards import RewardStore
    from app.study.tracker import StudyLog

    _study(tmp_path, 600)
    log = StudyLog(tmp_path / "data/study/study_log.json")
    launcher_view = RewardStore(tmp_path / "rewards.json", log)
    app_view = RewardStore(tmp_path / "rewards.json", log)
    app_view.convert("bin", "Bin", 2, 1)
    assert launcher_view.reward_seconds("bin") == 300  # đọc lại file thay vì ghi đè bằng dữ liệu cũ
    launcher_view.start("bin", "Bin", "tv")
    assert app_view.running("bin") and app_view.reward_seconds("bin") == 0


def test_camera_endpoints(client, monkeypatch):
    from app import hub as hub_mod

    hub = hub_mod.CameraHub.__new__(hub_mod.CameraHub)
    monkeypatch.setattr(api, "_hub", lambda: hub)

    def boom(*_a, **_k):
        raise hub_mod.HubError("Không có camera 'x'", 404)

    hub.status = boom
    hub.start = boom
    assert client.get("/cameras/x").status_code == 404
    assert client.post("/cameras/x/start", json={}).status_code == 404


def _wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_camera_hub_status_and_conflicts(monkeypatch, tmp_path):
    from app import hub as hub_mod
    from app.config import load_settings

    started = []

    class FakeProc:
        def __init__(self, key, title, cmd, env, out, cam):
            self.key, self.cmd, self.cam, self.alive = key, cmd, cam, False

        @property
        def running(self):
            return self.alive

        def start(self):
            self.alive = True
            started.append(self.key)

        def stop(self, timeout=5.0):
            self.alive = False

    monkeypatch.setattr("app.launcher.CameraProcess", FakeProc)
    monkeypatch.setattr(hub_mod, "PROJECT_ROOT", tmp_path)  # không đụng data/live thật
    hub = hub_mod.CameraHub(load_settings(), python="python")
    monkeypatch.setattr(hub, "realsense_present", lambda max_age=5.0: True)
    monkeypatch.setattr(hub, "_garage_spoof_on", lambda: True)
    monkeypatch.setattr(hub, "_has_faces", lambda: True)
    for key in hub.cameras:  # cấu hình thật có thể đổi: cố định cho test
        hub.cameras[key] = {**hub.cameras[key], "camera": "webcam" if key == "living_room" else "realsense",
                            "index": 0}

    keys = [c["key"] for c in hub.all_status()]
    assert keys == ["living_room", "garage", "kid_room", "front_door", "tv_room"]
    assert hub.status("living_room")["sourceLabel"] == "Webcam số 0"

    hub.start("living_room")
    status = hub.start("front_door", dry_run=True)
    assert status["running"] and status["source"] == "realsense" and status["options"] == {"dryRun": True}
    assert hub.running("living_room")  # khác camera -> chạy song song
    hub.start("kid_room", child="Bin")
    assert not hub.running("front_door") and hub.running("kid_room")  # cùng D455 -> tự dừng nút kia
    assert hub.procs["kid_room"].cmd[-2:] == ["--child", "Bin"]
    hub.stop("kid_room")
    assert not hub.running("kid_room")

    with pytest.raises(hub_mod.HubError):
        hub.enroll("", "front_door")
    hub.start("front_door")
    hub.enroll("Bin", "kid_room")
    assert hub.status("enroll")["options"] == {"name": "Bin", "camera": "kid_room"}
    assert not hub.running("front_door")  # nhường D455 cho việc đăng ký
    assert started == ["living_room", "front_door", "kid_room", "front_door", "enroll"]
    hub.procs["enroll"].alive = False
    hub._out.put(("exit", "enroll", 0))  # đăng ký xong -> camera cửa chính tự bật lại
    assert _wait_for(lambda: hub.running("front_door"))


def test_camera_status_has_actions_and_key_endpoint(client, monkeypatch):
    from app import hub as hub_mod

    sent = []

    class FakeHub:
        def send_key(self, key, ch):
            if ch != "a":
                raise hub_mod.HubError("Chế độ này không có nút", 422)
            sent.append((key, ch))
            return {"ok": True}

    monkeypatch.setattr(api, "_hub", lambda: FakeHub())
    assert client.post("/cameras/garage/key", json={"key": "a"}).json() == {"ok": True}
    assert client.post("/cameras/garage/key", json={"key": "x"}).status_code == 422
    assert sent == [("garage", "a")]
    assert {a["key"] for a in hub_mod.MODE_ACTIONS["tv"]} == {"g"}
    assert {a["key"] for a in hub_mod.MODE_ACTIONS["door"]} == {"d", "u"}


def test_toggle_actions_report_on_state(tmp_path, monkeypatch):
    from app import hub as hub_mod
    from app.config import load_settings

    monkeypatch.setattr(hub_mod, "PROJECT_ROOT", tmp_path)
    hub = hub_mod.CameraHub(load_settings())
    monkeypatch.setattr(hub, "realsense_present", lambda max_age=5.0: False)

    def actions(key):
        return {a["key"]: a.get("on") for a in hub.status(key)["actions"]}

    # Thông báo người lạ: mặc định TẮT, bấm được khi camera chưa chạy, lưu vào data/door/settings.json
    assert actions("front_door") == {"d": False, "u": False}
    assert hub.send_key("front_door", "u") == {"ok": True, "on": True}
    assert actions("front_door")["u"] is True
    assert (tmp_path / "data/door/settings.json").exists()
    hub.send_key("front_door", "u")
    assert actions("front_door")["u"] is False

    # Nút chỉ tiến trình AI biết (D) vẫn cần camera đang chạy
    with pytest.raises(hub_mod.HubError):
        hub.send_key("front_door", "d")
    assert actions("tv_room") == {"g": False}
    assert set(actions("garage")) == {"a"}


def test_notifications_endpoint(client, tmp_path):
    from app.perception.face.door import ALERTS_FILE as DOOR_ALERTS
    from app.perception.face.door import append_alert, unknown_alert
    from app.tv.watch import ALERTS_FILE as TV_ALERTS
    from app.tv.watch import append_alert as append_tv_alert

    first = client.get("/notifications").json()
    assert first["items"] == [] and first["now"] > 0  # lần đầu: chỉ lấy mốc thời gian

    since = time.time() - 1
    append_tv_alert(tmp_path / TV_ALERTS, {"time": since - 10, "device": "tv", "message": "cũ"})
    append_tv_alert(tmp_path / TV_ALERTS, {"time": since + 0.2, "device": "computer", "message": "quá giờ"})
    append_alert(tmp_path / DOOR_ALERTS, unknown_alert(0.31, now=since + 0.5))

    items = client.get("/notifications", params={"since": since}).json()["items"]
    assert [i["kind"] for i in items] == ["SCREEN_TIME", "UNKNOWN_PERSON"]
    assert items[0]["title"] == "Con chơi máy tính quá giờ" and items[0]["message"] == "quá giờ"
    assert items[1]["title"] == "Người lạ trước cửa chính" and items[1]["camera"] == "front_door"
