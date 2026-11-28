"""Tests for pulling gesture shortcuts and targets from backend_hesta."""

from __future__ import annotations

from unittest.mock import MagicMock

import requests

from app.command.binding_sync import BackendBindingSync
from app.intent.bindings import BindingStore
from app.intent.catalog import Binding
from app.intent.devices import DeviceRegistry


def _response(status: int, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload or {}
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status}")
    return resp


def _payload(*items: dict) -> dict:
    return {"code": 1000, "result": {"homeId": "h1", "canEdit": True, "shortcuts": list(items)}}


def _item(gesture: str, action: str, hand: str = "RIGHT", target: str | None = "t1") -> dict:
    return {"gesture": gesture, "hand": hand, "action": action, "target": target, "targetName": None}


def _sync(store, http, auth=None, devices=None) -> BackendBindingSync:
    auth = auth or MagicMock(get_access_token=MagicMock(return_value="tok"))
    return BackendBindingSync("http://backend", auth, "h1", store, devices=devices, session=http)


def test_shortcuts_are_applied_and_persisted(tmp_path):
    store = BindingStore(tmp_path / "b.yaml")
    http = MagicMock()
    http.get.return_value = _response(200, _payload(
        _item("ROCK", "SELECT_DEVICE", target="fan-2"),
        _item("FIST", "RUN_SCENE", "LEFT", "scene-1"),
        _item("HAND_HEART", "GROUP_ON", "BOTH", "group-1"),
        _item("THUMBS_UP+PINKY_UP", "GROUP_OFF", "COMBO", "group-1"),
    ))

    assert _sync(store, http).sync_once() is True

    assert store.shortcuts() == {
        "RIGHT:ROCK": Binding("SELECT_DEVICE", "fan-2"),
        "LEFT:FIST": Binding("RUN_SCENE", "scene-1"),
        "BOTH:HAND_HEART": Binding("GROUP_ON", "group-1"),
        "COMBO:THUMBS_UP+PINKY_UP": Binding("GROUP_OFF", "group-1"),
    }
    url = http.get.call_args.args[0]
    assert url == "http://backend/api/v1/homes/h1/gesture-shortcuts"
    assert http.get.call_args.kwargs["headers"]["Authorization"] == "Bearer tok"
    # Persisted as offline cache / for other processes
    assert BindingStore(tmp_path / "b.yaml").shortcuts()["LEFT:FIST"] == Binding("RUN_SCENE", "scene-1")


def test_targets_are_loaded_into_registry(tmp_path):
    store = BindingStore(tmp_path / "b.yaml")
    registry = DeviceRegistry()
    targets = {"code": 1000, "result": {
        "devices": [
            {"id": "d1", "name": "Đèn trần", "deviceType": "LIGHT", "gestureType": "LIGHT", "nodeId": "n1",
             "defaultDevice": True},
            {"id": "f2", "name": "Quạt 2", "deviceType": "FAN", "gestureType": "FAN", "defaultDevice": False},
            {"id": "f1", "name": "Quạt 1", "deviceType": "FAN", "gestureType": "FAN", "defaultDevice": True},
        ],
        "scenes": [{"id": "s1", "name": "Xem phim"}],
        "groups": [],
    }}
    http = MagicMock()
    http.get.side_effect = lambda url, **_: _response(200, targets if url.endswith("gesture-targets") else _payload())

    _sync(store, http, devices=registry).sync_once()

    assert registry.candidates("LIGHT")[0].name == "Đèn trần"
    assert registry.default_device("FAN").id == "f1"
    assert registry.scene_name("s1") == "Xem phim"


def test_removed_on_backend_removes_local_shortcut(tmp_path):
    store = BindingStore(tmp_path / "b.yaml")
    store.set_shortcuts({"RIGHT:ROCK": {"action": "RUN_SCENE", "target": "s"}})
    http = MagicMock()
    http.get.return_value = _response(200, _payload())

    _sync(store, http).sync_once()

    assert store.shortcuts() == {}


def test_backend_down_keeps_last_synced_shortcuts_and_devices(tmp_path):
    store = BindingStore(tmp_path / "b.yaml")
    store.set_shortcuts({"RIGHT:PINKY_UP": {"action": "RUN_SCENE", "target": "s"}})
    registry = DeviceRegistry()
    registry.update_from_backend({"devices": [{"id": "f1", "name": "Quạt", "deviceType": "FAN"}]})
    http = MagicMock()
    http.get.side_effect = requests.ConnectionError("down")

    assert _sync(store, http, devices=registry).sync_once() is False
    assert store.shortcuts() == {"RIGHT:PINKY_UP": Binding("RUN_SCENE", "s")}
    assert registry.get("f1") is not None


def test_expired_token_is_refreshed_once(tmp_path):
    store = BindingStore(tmp_path / "b.yaml")
    auth = MagicMock(get_access_token=MagicMock(side_effect=["old", "new"]))
    http = MagicMock()
    http.get.side_effect = [_response(401), _response(200, _payload(_item("ROCK", "RUN_SCENE")))]

    assert _sync(store, http, auth).sync_once() is True

    auth.invalidate.assert_called_once()
    assert http.get.call_args.kwargs["headers"]["Authorization"] == "Bearer new"
    assert store.shortcuts() == {"RIGHT:ROCK": Binding("RUN_SCENE", "t1")}


def test_unknown_or_default_gesture_from_backend_is_skipped(tmp_path):
    store = BindingStore(tmp_path / "b.yaml")
    http = MagicMock()
    http.get.return_value = _response(200, _payload(
        _item("MOONWALK", "RUN_SCENE"),
        _item("FIST", "RUN_SCENE"),  # default gesture (tắt thiết bị)
        _item("PINKY_UP", "RUN_SCENE"),
    ))

    _sync(store, http).sync_once()

    assert store.shortcuts() == {"RIGHT:PINKY_UP": Binding("RUN_SCENE", "t1")}
