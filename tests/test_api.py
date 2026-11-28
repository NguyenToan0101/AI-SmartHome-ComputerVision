"""Tests for FastAPI Health & Status Endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import app


def test_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "syna-perception-service"
    assert "models" in data
    assert "supported_gestures" in data
    assert "gesture_mappings" in data
    assert "static" in data["supported_gestures"]
    assert "dynamic" in data["supported_gestures"]
    assert "pose" in data["supported_gestures"]


# ---------------------------------------------------------------- Giám sát con chơi game, xem TV (cầu nối cho app)

def test_monitor_settings_status_and_alerts(tmp_path, monkeypatch):
    import app.api as api
    from app.tv.watch import ALERTS_FILE, COMPUTER, MonitorSettings, WatchAlerter, append_alert

    monkeypatch.setattr(api, "_data_root", lambda: tmp_path)
    client = TestClient(app)
    status = client.get("/monitor/status").json()
    assert status["mode"] == "Giám sát con chơi game, xem TV"
    assert status["settings"]["active"] is False and status["live"] == {}

    resp = client.put("/monitor/settings", json={"active": True, "computer_alert_minutes": 20})
    assert resp.status_code == 200
    s = resp.json()["settings"]
    assert s["active"] is True and s["computer_alert_minutes"] == 20 and s["since"] > 0
    assert client.put("/monitor/settings", json={"alert_minutes": 0}).status_code == 422
    assert client.put("/monitor/settings", json={"repeat_minutes": "x"}).status_code == 422

    alert = WatchAlerter(COMPUTER).check(MonitorSettings(active=True, computer_alert_minutes=20), 20 * 60)
    append_alert(tmp_path / ALERTS_FILE, alert)
    alerts = client.get("/monitor/alerts").json()["alerts"]
    assert alerts[0]["device"] == COMPUTER and alerts[0]["actions"] == ["POWER_OFF"]


def test_monitor_remote_power_off(monkeypatch):
    import app.api as api
    from app.command.home_actions import ActionOutcome

    calls = []

    class FakeActions:
        def power_off(self, device, source):
            calls.append((device, source))
            return ActionOutcome(True, True, "Máy tính: POWER_OFF thành công")

    monkeypatch.setattr(api, "_home_actions", lambda: FakeActions())
    client = TestClient(app)
    resp = client.post("/monitor/devices/computer/power-off")
    assert resp.status_code == 200 and resp.json()["ok"] is True
    assert calls == [("computer", "SCREEN_MONITOR_APP")]
    assert client.post("/monitor/devices/fridge/power-off").status_code == 404

    class NoId:
        def power_off(self, device, source):
            return ActionOutcome(False, False, "Máy tính chưa cấu hình id thiết bị")

    monkeypatch.setattr(api, "_home_actions", lambda: NoId())
    resp = client.post("/monitor/devices/computer/power-off")
    assert resp.status_code == 409 and resp.json()["detail"]["sent"] is False
