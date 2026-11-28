"""FastAPI Service for Hesta Perception: Health, Gesture Catalog, Gesture Shortcut management and the
"Giám sát con chơi game, xem TV" bridge for the app (status, settings, alerts, remote power-off)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException

from .config import PROJECT_ROOT, load_settings
from .intent.bindings import BindingStore, BindingValidationError, table_to_plain
from .intent.catalog import (
    ACTION_BY_ID,
    DEFAULT_BINDINGS,
    DEFAULT_GESTURE_KEYS,
    DEVICE_TYPE_NAMES_VI,
    GESTURES,
    SHORTCUT_ACTIONS,
)



@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _start_background()
    yield
    _stop_cameras()


app = FastAPI(title="Hesta SmartHome OS - Perception Service", lifespan=_lifespan)
log_api = logging.getLogger("perception.api")


@lru_cache(maxsize=1)
def _store() -> BindingStore:
    return BindingStore(load_settings().bindings_path)


@app.get("/health")
def health() -> dict:
    settings = load_settings()
    group_of = {
        "STATIC_ONE_HAND": "static",
        "DYNAMIC_ONE_HAND": "dynamic",
        "STATIC_TWO_HAND": "two_hand",
        "DYNAMIC_TWO_HAND": "two_hand",
        "BODY_POSE": "pose",
    }
    by_category: dict[str, list[str]] = {"static": [], "dynamic": [], "two_hand": [], "pose": []}
    for g in GESTURES:
        by_category[group_of[g.category]].append(g.id)
    return {
        "status": "ok",
        "service": "syna-perception-service",
        "backend_base_url": settings.backend_base_url,
        "default_device_id": settings.default_device_id,
        "confidence_threshold": settings.min_confidence,
        "models": {
            "gesture_model": str(settings.gesture_model_path.name),
            "gesture_model_present": settings.gesture_model_path.exists(),
            "pose_model": str(settings.pose_model_path.name),
            "pose_model_present": settings.pose_model_path.exists(),
        },
        "supported_gestures": by_category,
        "gesture_mappings": {
            g: {"device_id": m.device_id, "action": m.action, "parameters": m.parameters}
            for g, m in settings.gesture_map.items()
        },
    }


@app.get("/gestures/catalog")
def gesture_catalog() -> dict:
    """Recognizable gestures, the fixed default gestures and the actions usable in shortcuts."""
    return {
        "gestures": [g.to_dict() for g in GESTURES],
        "deviceTypes": [{"code": c, "nameVi": n} for c, n in DEVICE_TYPE_NAMES_VI.items()],
        "defaults": {ctx: table_to_plain(table) for ctx, table in DEFAULT_BINDINGS.items()},
        "defaultGestureKeys": sorted(DEFAULT_GESTURE_KEYS),
        "shortcutActions": [ACTION_BY_ID[a].to_dict() for a in SHORTCUT_ACTIONS],
    }


@app.get("/gestures/shortcuts")
def get_shortcuts() -> dict:
    return {"shortcuts": table_to_plain(_store().shortcuts())}


@app.put("/gestures/shortcuts")
def put_shortcuts(shortcuts: dict[str, Any] = Body(...)) -> dict:
    """Replace all shortcuts.

    Body: {"LEFT:ROCK": {"action": "SELECT_DEVICE", "target": "<device id>"},
           "BOTH:HAND_HEART": {"action": "RUN_SCENE", "target": "<scene id>"},
           "COMBO:FIST+PINKY_UP": {"action": "GROUP_OFF", "target": "<group id>"}}
    """
    try:
        saved = _store().set_shortcuts(shortcuts)
    except BindingValidationError as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors}) from exc
    return {"shortcuts": table_to_plain(saved)}


@app.delete("/gestures/shortcuts")
def reset_shortcuts() -> dict:
    _store().reset()
    return {"shortcuts": {}}


# ====================================================================== Giám sát con chơi game, xem TV
# Cầu nối cho app: cùng file dữ liệu với cửa sổ trung tâm và Camera giám sát (data/tv/*), nên bật / tắt giám sát,
# đổi số phút ở app thì camera đang chạy áp dụng ngay (~1 giây).

def _data_root() -> Path:
    return PROJECT_ROOT


def _monitor_mode():
    from .tv.watch import LEGACY_AWAY_FILE, MONITOR_FILE, MonitorMode

    cfg = (load_settings().home or {}).get("tv") or {}
    default_min = float(cfg.get("default_alert_minutes", 30))
    root = _data_root()
    return MonitorMode(root / MONITOR_FILE, default_min, float(cfg.get("default_computer_alert_minutes", default_min)),
                       legacy_path=root / LEGACY_AWAY_FILE)


@app.get("/monitor/status")
def monitor_status() -> dict:
    """Cài đặt giám sát + trạng thái trực tiếp của camera (``live`` = {} khi camera chưa bật)."""
    from dataclasses import asdict

    from .tv.watch import LIVE_FILE, MODE_NAME, read_live

    return {"mode": MODE_NAME, "settings": asdict(_monitor_mode().settings),
            "live": read_live(_data_root() / LIVE_FILE)}


@app.put("/monitor/settings")
def put_monitor_settings(body: dict[str, Any] = Body(...)) -> dict:
    """Body (trường nào cũng tuỳ chọn): {"active": true, "alert_minutes": 30, "computer_alert_minutes": 45,
    "repeat_minutes": 10}. ``alert_minutes`` là của TV."""
    from dataclasses import asdict

    mode = _monitor_mode()
    minutes = {k: body.get(k) for k in ("alert_minutes", "computer_alert_minutes", "repeat_minutes")}
    try:
        values = {k: None if v is None else float(v) for k, v in minutes.items()}
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Số phút phải là số") from exc
    if any(v is not None and v < 0 for v in values.values()) or any(
            values[k] == 0 for k in ("alert_minutes", "computer_alert_minutes")):
        raise HTTPException(status_code=422, detail="Số phút cho phép phải > 0, nhắc lại phải >= 0")
    if any(v is not None for v in values.values()):
        mode.set_minutes(values["alert_minutes"], values["repeat_minutes"], values["computer_alert_minutes"])
    if body.get("active") is not None:
        mode.set_active(bool(body["active"]))
    return {"settings": asdict(mode.settings)}


@app.get("/monitor/alerts")
def monitor_alerts(limit: int = 50) -> dict:
    """Báo cáo gần nhất trước (mỗi báo cáo có ``device`` + ``actions`` để app hiện nút tắt thiết bị)."""
    from .tv.watch import ALERTS_FILE, read_alerts_since

    alerts, _ = read_alerts_since(_data_root() / ALERTS_FILE, 0)
    return {"alerts": list(reversed(alerts))[:max(1, min(int(limit), 500))]}


@app.post("/monitor/devices/{device}/power-off")
def monitor_power_off(device: str) -> dict:
    """Phụ huynh tắt TV / máy tính từ xa (gửi POWER_OFF tới home.devices.<device> qua backend; máy tính cần
    agent trên máy tính nhận lệnh)."""
    from .tv.watch import ACTIVITIES

    if device not in ACTIVITIES:
        raise HTTPException(status_code=404, detail=f"Thiết bị phải là một trong {list(ACTIVITIES)}")
    outcome = _home_actions().power_off(device, source="SCREEN_MONITOR_APP")
    if not outcome.ok:
        raise HTTPException(status_code=502 if outcome.sent else 409,
                            detail={"sent": outcome.sent, "message": outcome.message})
    return {"ok": True, "sent": outcome.sent, "message": outcome.message}


def _home_actions():
    from .command.home_actions import HomeActions

    return HomeActions(load_settings())


# ====================================================================== Thông báo cho tablet
# App hỏi định kỳ (vài giây / lần) và hiện các thông báo mới lên thanh thông báo của tablet:
# con xem TV / chơi máy tính quá giờ (Camera giám sát) và người lạ trước cửa (Camera cửa chính, khi bật nút
# "Thông báo người lạ").

MONITOR_TITLES = {"tv": "Con xem TV quá giờ", "computer": "Con chơi máy tính quá giờ"}


def _notification_items(since: float) -> list[dict[str, Any]]:
    from .perception.face.door import ALERTS_FILE as DOOR_ALERTS
    from .perception.face.door import UNKNOWN_TITLE
    from .tv.watch import ALERTS_FILE as TV_ALERTS
    from .tv.watch import read_alerts_since

    root = _data_root()
    items: list[dict[str, Any]] = []
    for a in read_alerts_since(root / TV_ALERTS, 0)[0]:
        t = float(a.get("time") or 0)
        if t > since:
            device = str(a.get("device") or "tv")
            items.append({"id": f"monitor-{device}-{t}", "time": t, "kind": "SCREEN_TIME", "camera": "tv_room",
                          "device": device, "title": MONITOR_TITLES.get(device, "Giám sát con"),
                          "message": a.get("message", "")})
    for a in read_alerts_since(root / DOOR_ALERTS, 0)[0]:
        t = float(a.get("time") or 0)
        if t > since:
            items.append({"id": f"door-{t}", "time": t, "kind": "UNKNOWN_PERSON", "camera": "front_door",
                          "title": a.get("title") or UNKNOWN_TITLE, "message": a.get("message", "")})
    return sorted(items, key=lambda x: x["time"])


@app.get("/notifications")
def recent_notifications(since: float | None = None, limit: int = 20) -> dict:
    """Thông báo mới hơn ``since`` (giây epoch của máy chạy service), cũ trước. Không có ``since`` -> chỉ trả
    ``now`` để app làm mốc (không hiện lại thông báo cũ khi mở app). Lần sau gửi ``since`` = ``now`` vừa nhận."""
    now = time.time()
    items = [] if since is None else _notification_items(float(since))
    return {"now": now, "items": items[-max(1, min(int(limit), 100)):]}


# ====================================================================== Trung tâm camera cho app Hesta
# App (tablet / điện thoại) gọi thẳng các API dưới đây: bật / tắt 5 camera, đăng ký khuôn mặt, phòng con
# (giờ học -> giờ chơi, hẹn giờ tắt TV / máy tính), garage (biển số được phép + lịch sử xe).
# Dùng chung file dữ liệu với cửa sổ trung tâm (data/*).

PLAY_DEVICES = {"tv": "TV", "computer": "Máy tính"}


@lru_cache(maxsize=1)
def _preview():
    from .live_frames import PreviewHub

    return PreviewHub()


@lru_cache(maxsize=1)
def _hub():
    from .hub import CameraHub

    return CameraHub(load_settings(), preview=_preview())


def _hub_call(fn, *args, **kwargs):
    from .hub import HubError

    try:
        return fn(*args, **kwargs)
    except HubError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


def _home_cfg() -> dict[str, Any]:
    return load_settings().home or {}


def _parent_pin() -> str:
    return str(os.getenv("PARENT_PIN") or _home_cfg().get("parent_pin") or "")


def _check_pin(pin: str | None) -> None:
    """Có đặt home.parent_pin (hoặc PARENT_PIN) thì các thao tác của phụ huynh phải gửi header X-Parent-Pin."""
    expected = _parent_pin()
    if expected and (pin or "") != expected:
        raise HTTPException(status_code=403, detail="Sai mã PIN phụ huynh")


# ---------------------------------------------------------------------- camera

@app.get("/cameras")
def list_cameras() -> dict:
    hub = _hub()
    return {"realsense": hub.realsense_present(), "cameras": hub.all_status(), "enroll": hub.status("enroll")}


@app.get("/cameras/{key}")
def camera_status(key: str, log: int = 60) -> dict:
    return _hub_call(_hub().status, key, max(0, min(int(log), 200)))


@app.post("/cameras/stop-all")
def stop_all_cameras() -> dict:
    _hub().stop_all()
    return {"ok": True}


@app.post("/cameras/{key}/start")
def start_camera(key: str, body: dict[str, Any] | None = Body(default=None)) -> dict:
    """Body tuỳ chọn: {"child": "<tên con>" (camera phòng con), "dryRun": true (không gửi lệnh tới thiết bị)}."""
    body = body or {}
    child = str(body.get("child") or "").strip() or None
    return _hub_call(_hub().start, key, child=child, dry_run=bool(body.get("dryRun")))


@app.post("/cameras/{key}/stop")
def stop_camera(key: str) -> dict:
    return _hub_call(_hub().stop, key)


@app.post("/cameras/{key}/key")
def camera_key(key: str, body: dict[str, Any] = Body(...)) -> dict:
    """Nút trong app thay phím trên cửa sổ camera. Body: {"key": "a"}; các nút có sẵn ở ``actions`` của camera."""
    return _hub_call(_hub().send_key, key, str(body.get("key") or ""))


# ---------------------------------------------------------------------- hình camera trong app

STREAM_BOUNDARY = "frame"
CRLF = chr(13) + chr(10)


def _live_root() -> Path:
    return PROJECT_ROOT


@lru_cache(maxsize=4)
def _placeholder(text: str) -> bytes:
    import numpy as np

    from .live_frames import encode_jpeg
    from .perception.overlay import put_text

    img = np.full((360, 640, 3), 24, np.uint8)
    put_text(img, text, (40, 170), (230, 230, 230), 0.85)
    put_text(img, "Hesta", (40, 215), (140, 140, 140), 0.6)
    return encode_jpeg(img) or b""


def _camera_frames(key: str, max_seconds: float | None = None):
    """Khung hình JPEG mới nhất của camera ``key``: đang chạy AI (của nút này hoặc nút khác dùng chung camera
    vật lý) -> hình đã vẽ nhận diện; chưa chạy AI -> API tự mở camera để xem trực tiếp."""
    from .live_frames import frame_path

    hub = _hub()
    source = _hub_call(hub.source_of, key)
    last_sig: Any = None
    last_data: bytes | None = None
    last_yield = 0.0
    started = time.monotonic()
    while max_seconds is None or time.monotonic() - started < max_seconds:
        data = None
        owner = hub.running_on(source)
        if owner:
            path = frame_path(_live_root(), owner)
            try:
                st = path.stat()
                sig = ("ai", owner, st.st_mtime_ns, st.st_size)
                if sig != last_sig:
                    data, last_sig = path.read_bytes(), sig
            except OSError:
                if time.monotonic() - started > 1 and last_data is None:
                    data, last_sig = _placeholder("Đang khởi động AI..."), ("wait", owner)
        else:
            preview = _preview().get(source)
            if preview.jpeg is not None and ("pv", preview.seq) != last_sig:
                data, last_sig = preview.jpeg, ("pv", preview.seq)
            elif preview.error and not preview.alive and last_sig != ("err", preview.error):
                data, last_sig = _placeholder("Camera đang bận hoặc chưa cắm"), ("err", preview.error)
        now = time.monotonic()
        if data is None and last_data is not None and now - last_yield > 2:
            data = last_data  # nhịp giữ kết nối khi hình đứng yên
        if data:
            last_data, last_yield = data, now
            yield data
        else:
            time.sleep(0.04)


@app.get("/cameras/{key}/stream")
def camera_stream(key: str):
    """MJPEG (multipart/x-mixed-replace): hình camera chạy trong app."""
    from fastapi.responses import StreamingResponse

    frames = _camera_frames(key)

    def parts():
        for jpeg in frames:
            head = f"--{STREAM_BOUNDARY}{CRLF}Content-Type: image/jpeg{CRLF}Content-Length: {len(jpeg)}{CRLF}{CRLF}"
            yield head.encode() + jpeg + CRLF.encode()

    return StreamingResponse(parts(), media_type=f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}",
                             headers={"Cache-Control": "no-store"})


@app.get("/cameras/{key}/snapshot")
def camera_snapshot(key: str):
    from fastapi.responses import Response

    for jpeg in _camera_frames(key, max_seconds=6):
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    raise HTTPException(status_code=504, detail="Không lấy được hình từ camera")


# ---------------------------------------------------------------------- khuôn mặt

def _gallery():
    from .perception.face import service as face_service
    from .perception.face.local_face import LOCAL_GALLERY

    return face_service.build_gallery(load_settings(), LOCAL_GALLERY)


def _people() -> list[tuple[str, str]]:
    gallery = _gallery()
    return sorted(((gallery.get(pid).name, pid) for pid in gallery.profile_ids()), key=lambda x: x[0].casefold())


@app.get("/faces")
def list_faces() -> dict:
    gallery = _gallery()
    faces = []
    for pid in gallery.profile_ids():
        ident = gallery.get(pid)
        faces.append({"id": pid, "name": ident.name, "samples": int(len(ident.embeddings)),
                      "learnedSamples": int(len(ident.adaptive)), "quality": round(float(ident.quality), 3),
                      "trainedAt": ident.trained_at})
    faces.sort(key=lambda f: f["name"].casefold())
    return {"faces": faces, "enroll": _hub().status("enroll", 30)}


@app.post("/faces/enroll")
def enroll_face(body: dict[str, Any] = Body(...)) -> dict:
    """Body: {"name": "Bin", "camera": "front_door" | "kid_room", "overwrite": false}. Mở cửa sổ camera trên máy
    tính và hướng dẫn nhìn thẳng / quay trái / quay phải; xong thì GET /faces có người mới."""
    name = str(body.get("name") or "").strip()
    overwrite = bool(body.get("overwrite"))
    if name and not overwrite and any(n.casefold() == name.casefold() for n, _ in _people()):
        raise HTTPException(status_code=409, detail=f"'{name}' đã đăng ký. Chọn đăng ký lại để ghi đè")
    return _hub_call(_hub().enroll, name, str(body.get("camera") or "front_door"), overwrite)


@app.delete("/faces/{profile_id}")
def delete_face(profile_id: str) -> dict:
    gallery = _gallery()
    if gallery.get(profile_id) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy khuôn mặt")
    gallery.remove(profile_id)
    return {"ok": True, "message": "Đã xoá. Camera đang chạy cần bật lại để áp dụng"}


# ---------------------------------------------------------------------- phòng con: giờ học -> giờ chơi

def _study_stores():
    from .study.mode import REWARDS, STUDY_LOG
    from .study.rewards import RewardStore
    from .study.tracker import StudyLog

    root = _data_root()
    study_log = StudyLog(root / STUDY_LOG)
    return study_log, RewardStore(root / REWARDS, study_log)


def _study_cfg() -> dict[str, Any]:
    return _home_cfg().get("study") or {}


def _session_json(s: dict[str, Any], rewards) -> dict[str, Any]:
    return {"id": s["id"], "profileId": s.get("profile_id"), "name": s.get("name"), "device": s.get("device"),
            "deviceName": PLAY_DEVICES.get(s.get("device"), s.get("device")), "seconds": s.get("seconds"),
            "start": s.get("start"), "end": s.get("end"), "status": s.get("status"),
            "remainingSeconds": round(rewards.remaining(s), 1) if s.get("status") == "running" else 0,
            "offOk": s.get("off_ok"), "offMessage": s.get("off_message"), "endedAt": s.get("ended_at"),
            "returnedSeconds": s.get("returned_seconds")}


def _child_json(pid: str, name: str, study_log, rewards, history: int = 20) -> dict[str, Any]:
    from datetime import date, timedelta

    today = date.today()
    week = [{"day": (today - timedelta(days=i)).isoformat(),
             "seconds": round(study_log.on_day(pid, today - timedelta(days=i)), 1)} for i in range(6, -1, -1)]
    running = rewards.running(pid)
    items = []
    for item in rewards.history(pid, history):
        if item["type"] == "convert":
            items.append({"type": "convert", "at": item.get("at"), "studySeconds": item.get("study_seconds"),
                          "rewardSeconds": item.get("reward_seconds"), "studyMinutes": item.get("study_minutes"),
                          "playMinutes": item.get("play_minutes")})
        else:
            items.append({"type": "session", "at": item.get("at"), **_session_json(item, rewards)})
    return {"id": pid, "name": name, "todaySeconds": round(study_log.on_day(pid), 1),
            "totalSeconds": round(study_log.total(pid), 1),
            "availableSeconds": round(rewards.available_study_seconds(pid), 1),
            "rewardSeconds": round(rewards.reward_seconds(pid), 1),
            "running": _session_json(running[0], rewards) if running else None,
            "week": week, "history": items,
            "lastStudyAt": study_log.child(pid).get("updated_at")}


def _children(study_log, rewards) -> list[tuple[str, str]]:
    people = {pid: name for name, pid in _people()}
    for pid, entry in (study_log.data.get("children") or {}).items():
        people.setdefault(pid, str(entry.get("name") or pid))
    for pid, entry in (rewards.data.get("children") or {}).items():
        people.setdefault(pid, str(entry.get("name") or pid))
    return sorted(((name, pid) for pid, name in people.items()), key=lambda x: x[0].casefold())


def _find_child(pid: str, study_log, rewards) -> str:
    for name, child_id in _children(study_log, rewards):
        if child_id == pid:
            return name
    raise HTTPException(status_code=404, detail="Không tìm thấy con này (đăng ký khuôn mặt trước)")


@app.get("/study")
def study_overview() -> dict:
    """Giờ học, giờ chơi của từng người đã đăng ký khuôn mặt + tỉ lệ quy đổi mặc định."""
    cfg = _study_cfg()
    study_log, rewards = _study_stores()
    return {"ratio": {"studyMinutes": float(cfg.get("default_study_minutes", 2)),
                      "playMinutes": float(cfg.get("default_play_minutes", 1))},
            "warnBeforeSeconds": float(cfg.get("warn_before_seconds", 60)),
            "requireBook": bool(cfg.get("require_book", True)),
            "pinRequired": bool(_parent_pin()),
            "camera": _hub().status("kid_room"),
            "children": [_child_json(pid, name, study_log, rewards) for name, pid in _children(study_log, rewards)]}


@app.post("/study/children/{pid}/convert")
def study_convert(pid: str, body: dict[str, Any] = Body(...),
                  x_parent_pin: str | None = Header(default=None)) -> dict:
    """Body: {"studyMinutes": 2, "playMinutes": 1, "minutes": 10 (tuỳ chọn, trống = đổi hết)}."""
    from .study.rewards import RewardError

    _check_pin(x_parent_pin)
    study_log, rewards = _study_stores()
    name = _find_child(pid, study_log, rewards)
    try:
        study_min, play_min = float(body.get("studyMinutes")), float(body.get("playMinutes"))
        minutes = body.get("minutes")
        study_seconds = None if minutes in (None, "") else float(minutes) * 60
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Tỉ lệ / số phút phải là số") from exc
    try:
        used, gained = rewards.convert(pid, name, study_min, play_min, study_seconds)
    except RewardError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    log_api.info("Quy đổi cho %s: %.0fs học -> %.0fs chơi (%g:%g)", name, used, gained, study_min, play_min)
    return {"usedSeconds": round(used, 1), "gainedSeconds": round(gained, 1),
            "child": _child_json(pid, name, study_log, rewards)}


@app.post("/study/children/{pid}/play")
def study_start_play(pid: str, body: dict[str, Any] = Body(...),
                     x_parent_pin: str | None = Header(default=None)) -> dict:
    """Body: {"device": "tv" | "computer", "minutes": 5 (tuỳ chọn, trống = dùng hết), "powerOn": true}.
    Hết giờ thì perception service tự gửi POWER_OFF (luồng nền của API)."""
    from .study.rewards import RewardError

    _check_pin(x_parent_pin)
    device = str(body.get("device") or "")
    if device not in PLAY_DEVICES:
        raise HTTPException(status_code=422, detail=f"Thiết bị phải là một trong {list(PLAY_DEVICES)}")
    study_log, rewards = _study_stores()
    name = _find_child(pid, study_log, rewards)
    minutes = body.get("minutes")
    try:
        seconds = None if minutes in (None, "") else float(minutes) * 60
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Số phút phải là số") from exc
    try:
        session = rewards.start(pid, name, device, seconds=seconds)
    except RewardError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    power = None
    if body.get("powerOn"):
        outcome = _home_actions().power_on(device)
        power = {"ok": outcome.ok, "sent": outcome.sent, "message": outcome.message}
    log_api.info("%s bắt đầu chơi %s trong %.0fs", name, PLAY_DEVICES[device], session["seconds"])
    return {"session": _session_json(session, rewards), "power": power,
            "child": _child_json(pid, name, study_log, rewards)}


@app.post("/study/sessions/{session_id}/stop")
def study_stop_play(session_id: str, body: dict[str, Any] | None = Body(default=None),
                    x_parent_pin: str | None = Header(default=None)) -> dict:
    """Dừng sớm: trả lại phần giờ chơi chưa dùng. Body tuỳ chọn {"powerOff": true} (mặc định true)."""
    _check_pin(x_parent_pin)
    _, rewards = _study_stores()
    session = rewards.stop(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Không có giờ chơi này đang chạy")
    power = None
    if (body or {}).get("powerOff", True):
        outcome = _home_actions().power_off(session["device"])
        power = {"ok": outcome.ok, "sent": outcome.sent, "message": outcome.message}
    return {"session": _session_json(session, rewards), "power": power}


def _play_scheduler_tick(rewards, actions_factory, notify) -> list[str]:
    """Một vòng hẹn giờ: báo sắp hết giờ chơi, hết giờ thì gửi POWER_OFF. Trả về id các lượt đã tắt."""
    from .study.tracker import fmt_duration

    warn = float(_study_cfg().get("warn_before_seconds", 60))
    for s in rewards.to_warn(warn):
        notify("Sắp hết giờ chơi", f"{s['name']}: còn {fmt_duration(rewards.remaining(s))} giờ chơi "
                                   f"{PLAY_DEVICES.get(s['device'], s['device'])}")
    done = []
    for s in rewards.due():
        outcome = actions_factory().power_off(s["device"])
        rewards.finish(s["id"], outcome.ok, outcome.message)
        notify("Hết giờ chơi", f"{s['name']}: đã hết giờ chơi {PLAY_DEVICES.get(s['device'], s['device'])}. "
                               f"{outcome.message}")
        done.append(s["id"])
    return done


def _play_scheduler_loop() -> None:
    from .notify import notify_parent

    _, rewards = _study_stores()
    while True:
        try:
            _play_scheduler_tick(rewards, _home_actions, notify_parent)
        except Exception:  # noqa: BLE001 - luồng nền không được chết
            log_api.exception("Lỗi hẹn giờ tắt thiết bị")
        time.sleep(2)


def _start_background() -> None:
    if os.getenv("PERCEPTION_PLAY_SCHEDULER", "1").lower() not in ("0", "false", "no"):
        threading.Thread(target=_play_scheduler_loop, name="play-scheduler", daemon=True).start()


def _stop_cameras() -> None:
    if _hub.cache_info().currsize:
        _hub().stop_all(wait=True)
    if _preview.cache_info().currsize:
        _preview().release_all()


# ---------------------------------------------------------------------- garage

def _garage():
    from .perception.plate.anti_spoof import AntiSpoofSwitch
    from .perception.plate.garage import GarageConfig, PlateWhitelist

    cfg = GarageConfig.from_dict(_home_cfg().get("garage"))
    root = _data_root()
    return (PlateWhitelist(root / cfg.plates_file), root / cfg.events_file,
            AntiSpoofSwitch(root / cfg.settings_file, cfg.anti_spoof))


def _plate_json(p) -> dict[str, Any]:
    from .perception.plate import vn_plate

    return {"plate": p.plate, "display": vn_plate.display(p.plate), "owner": p.owner, "note": p.note}


def _garage_events(path: Path, limit: int) -> list[dict[str, Any]]:
    from .perception.plate import vn_plate

    try:
        with open(path, encoding="utf-8") as f:
            lines = deque(f, maxlen=max(1, min(int(limit), 500)))
    except FileNotFoundError:
        return []
    events = []
    for line in reversed(lines):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        ev["display"] = vn_plate.display(ev.get("plate", ""))
        ev["verdict"] = ("OPENED" if ev.get("opened") else "ALLOWED" if ev.get("allowed")
                         else "SPOOF" if ev.get("spoof") else "UNKNOWN")
        events.append(ev)
    return events


@app.get("/garage")
def garage_overview(events: int = 30) -> dict:
    whitelist, events_path, spoof = _garage()
    return {"antiSpoof": spoof.enabled, "plates": [_plate_json(p) for p in whitelist.all()],
            "events": _garage_events(events_path, events), "camera": _hub().status("garage")}


@app.get("/garage/events")
def garage_events(limit: int = 50) -> dict:
    _, events_path, _ = _garage()
    return {"events": _garage_events(events_path, limit)}


@app.post("/garage/plates")
def add_plate(body: dict[str, Any] = Body(...)) -> dict:
    """Body: {"plate": "30A-123.45", "owner": "Bố", "note": ""}. Biển 2 dòng nhập liền: 29B1-123.45."""
    whitelist, _, _ = _garage()
    try:
        entry = whitelist.add(str(body.get("plate") or ""), str(body.get("owner") or ""), str(body.get("note") or ""))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"plate": _plate_json(entry)}


@app.delete("/garage/plates/{plate}")
def remove_plate(plate: str) -> dict:
    whitelist, _, _ = _garage()
    if not whitelist.remove(plate):
        raise HTTPException(status_code=404, detail="Không có biển số này trong danh sách")
    return {"ok": True}


@app.put("/garage/settings")
def garage_settings(body: dict[str, Any] = Body(...)) -> dict:
    """Body: {"antiSpoof": true}. BẬT = dùng RealSense D455 (ảnh in / màn hình không mở được cửa)."""
    _, _, spoof = _garage()
    if body.get("antiSpoof") is not None:
        spoof.set(bool(body["antiSpoof"]))
    return {"antiSpoof": spoof.enabled}
