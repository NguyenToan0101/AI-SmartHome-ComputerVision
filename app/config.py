"""Central config: .env (secrets/urls) + YAML (behavior + DEVICE_MAP)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class GestureMapping:
    device_id: str
    action: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Settings:
    backend_base_url: str
    backend_token: str
    backend_email: str
    backend_password: str
    default_device_id: str
    camera_index: int
    api_host: str
    api_port: int
    gesture: dict[str, Any]
    gesture_map: dict[str, GestureMapping]
    devices: dict[str, str] = field(default_factory=dict)
    node_ids: dict[str, str] = field(default_factory=dict)
    bindings_path: Path | None = None  # User gesture→action overrides (None = defaults only)
    gesture_home_id: str = ""  # Home whose bindings are synced from backend_hesta ("" = no sync)
    devices_cache_path: Path | None = None
    bindings_sync_seconds: float = 10.0
    face: dict[str, Any] = field(default_factory=dict)  # Face AI section of config.yaml (+ FACE_* env overrides)
    home: dict[str, Any] = field(default_factory=dict)  # Trung tâm camera: camera, thiết bị, phòng con, garage

    @property
    def gesture_model_path(self) -> Path:
        rel = self.gesture.get("model_path", "models/gesture_recognizer.task")
        return PROJECT_ROOT / rel

    @property
    def pose_model_path(self) -> Path:
        rel = self.gesture.get("pose_model_path", "models/pose_landmarker.task")
        return PROJECT_ROOT / rel

    @property
    def min_confidence(self) -> float:
        env_val = os.getenv("SYNA_GESTURE_CONFIDENCE_THRESHOLD")
        if env_val:
            try:
                return float(env_val)
            except ValueError:
                pass
        return float(self.gesture.get("min_confidence", 0.6))

    def get_device_id_for_type(self, device_type: str) -> str:
        """Resolve device UUID for a given device type (LIGHT, AC, FAN, ROLLING_DOOR, CURTAIN, WATER_PUMP)."""
        dt = device_type.upper().strip()
        return self.devices.get(dt) or self.default_device_id

    def get_node_id_for_type(self, device_type: str) -> str | None:
        """Resolve node UUID/code for a given device type (FAN, ROLLING_DOOR, CURTAIN, WATER_PUMP, etc.)."""
        dt = device_type.upper().strip()
        return self.node_ids.get(dt)


def normalize_gesture_name(name: str) -> str:
    """Normalize any casing or MediaPipe canned name to standardized uppercase name."""
    cleaned = name.strip()
    upper = cleaned.upper()
    mapping = {
        "OPEN_PALM": "OPEN_PALM",
        "OPENPALM": "OPEN_PALM",
        "CLOSED_FIST": "FIST",
        "FIST": "FIST",
        "THUMB_UP": "THUMBS_UP",
        "THUMBS_UP": "THUMBS_UP",
        "THUMB_DOWN": "THUMBS_DOWN",
        "THUMBS_DOWN": "THUMBS_DOWN",
        "POINTING_UP": "POINTING",
        "POINTING": "POINTING",
        "VICTORY": "VICTORY",
        "VICTORY_SIGN": "VICTORY",
        "ILOVEYOU": "ILOVEYOU",
        "I_LOVE_YOU": "ILOVEYOU",
        "WAVE": "WAVE",
        "DOUBLE_WAVE": "DOUBLE_WAVE",
        "SWIPE_LEFT": "SWIPE_LEFT",
        "SWIPE_RIGHT": "SWIPE_RIGHT",
        "MOVE_UP": "MOVE_UP",
        "MOVE_DOWN": "MOVE_DOWN",
        "PUSH_FORWARD": "PUSH_FORWARD",
        "PULL_BACK": "PULL_BACK",
        "CIRCLE_CW": "CIRCLE_CW",
        "CIRCLE_CCW": "CIRCLE_CCW",
        "PINCH": "PINCH",
        "OK_SIGN": "OK_SIGN",
        "OK": "OK_SIGN",
        "ONE_FINGER": "ONE_FINGER",
        "ONE_FINGERS": "ONE_FINGER",
        "TWO_FINGERS": "TWO_FINGERS",
        "TWO__FINGERS": "TWO_FINGERS",
        "THREE_FINGERS": "THREE_FINGERS",
        "THREE__FINGERS": "THREE_FINGERS",
        "FOUR_FINGERS": "FOUR_FINGERS",
        "FIVE_FINGERS": "OPEN_PALM",
        "DRAW_LINE_LEFT_RIGHT": "DRAW_LINE_LEFT_RIGHT",
        "DRAW_LINE_UP_DOWN": "DRAW_LINE_UP_DOWN",
        "SHAKA": "SHAKA",
        "HANG_LOOSE": "SHAKA",
        "CALL_ME": "SHAKA",
        "CALL": "SHAKA",
        "ROCK": "ROCK",
        "LIKE": "THUMBS_UP",
        "DISLIKE": "THUMBS_DOWN",
        "PALM": "OPEN_PALM",
        "PEACE": "VICTORY",
        "LITTLE_FINGER": "PINKY_UP",
        "PINKY_UP": "PINKY_UP",
        "THUMB_INDEX": "FINGER_GUN",
        "FINGER_GUN": "FINGER_GUN",
        "THUMB_LEFT": "THUMB_LEFT",
        "THUMB_RIGHT": "THUMB_RIGHT",
        "HAND_HEART": "HAND_HEART",
        "HANDS_APART": "HANDS_APART",
        "HANDS_TOGETHER": "HANDS_TOGETHER",
    }
    return mapping.get(upper, upper)


def load_settings(env_file: str | os.PathLike | None = None) -> Settings:
    load_dotenv(env_file or PROJECT_ROOT / ".env")

    config_file = PROJECT_ROOT / os.getenv("CONFIG_FILE", "config/config.yaml")
    cfg: dict[str, Any] = {}
    if config_file.exists():
        with open(config_file, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    default_device_id = (
        os.getenv("SYNA_DEFAULT_DEVICE_ID")
        or os.getenv("DEFAULT_DEVICE_ID", "")
    )

    devices_cfg = cfg.get("devices") or {}
    devices: dict[str, str] = {
        "LIGHT": os.getenv("DEVICE_ID_LIGHT") or devices_cfg.get("LIGHT") or "f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4",
        "AC": os.getenv("DEVICE_ID_AC") or devices_cfg.get("AC") or "f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4",
        "FAN": os.getenv("DEVICE_ID_FAN") or devices_cfg.get("FAN") or "6643cf42-bb8e-434e-a440-743afe06c457",
        "ROLLING_DOOR": os.getenv("DEVICE_ID_ROLLING_DOOR") or devices_cfg.get("ROLLING_DOOR")
        or "2d566d0a-f7d6-4fac-a0bf-18912da4ab28",
        # Curtain replaced the gate: the old GATE ids are still accepted as a fallback.
        "CURTAIN": os.getenv("DEVICE_ID_CURTAIN") or os.getenv("DEVICE_ID_GATE")
        or devices_cfg.get("CURTAIN") or devices_cfg.get("GATE") or "2d566d0a-f7d6-4fac-a0bf-18912da4ab28",
        "WATER_PUMP": os.getenv("DEVICE_ID_WATER_PUMP") or devices_cfg.get("WATER_PUMP") or "664017ce-c045-4b0e-9a26-f9f95f996803",
    }

    nodes_cfg = cfg.get("nodes") or {}
    node_ids: dict[str, str] = {
        "LIGHT": os.getenv("NODE_ID_LIGHT") or nodes_cfg.get("LIGHT") or "f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4",
        "AC": os.getenv("NODE_ID_AC") or nodes_cfg.get("AC") or "f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4",
        "FAN": os.getenv("NODE_ID_FAN") or nodes_cfg.get("FAN") or "664017ce-c045-4b0e-9a26-f9f95f996803",
        "ROLLING_DOOR": os.getenv("NODE_ID_ROLLING_DOOR") or nodes_cfg.get("ROLLING_DOOR")
        or "8d1cdd82-b339-469e-be13-7e91070f7ae5",
        "CURTAIN": os.getenv("NODE_ID_CURTAIN") or os.getenv("NODE_ID_GATE")
        or nodes_cfg.get("CURTAIN") or nodes_cfg.get("GATE") or "8d1cdd82-b339-469e-be13-7e91070f7ae5",
        "WATER_PUMP": os.getenv("NODE_ID_WATER_PUMP") or nodes_cfg.get("WATER_PUMP") or "664017ce-c045-4b0e-9a26-f9f95f996803",
    }

    device_map = cfg.get("device_map", {})
    raw_gestures = device_map.get("gestures") or {}

    gesture_map: dict[str, GestureMapping] = {}
    for raw_name, m in raw_gestures.items():
        dev_id = m.get("device_id") or default_device_id
        action = m.get("action", "POWER_ON")
        params = m.get("parameters", {})
        mapping = GestureMapping(device_id=dev_id, action=action, parameters=params)
        
        # Store both raw name and normalized name
        gesture_map[raw_name] = mapping
        normalized = normalize_gesture_name(raw_name)
        gesture_map[normalized] = mapping

    backend_base_url = (
        os.getenv("SYNA_BACKEND_BASE_URL")
        or os.getenv("BACKEND_BASE_URL", "http://localhost:8080")
    ).rstrip("/")

    backend_token = (
        os.getenv("SYNA_BACKEND_TOKEN")
        or os.getenv("BACKEND_TOKEN", "")
    )

    backend_email = (
        os.getenv("SYNA_BACKEND_EMAIL")
        or os.getenv("BACKEND_EMAIL", "")
    )

    backend_password = (
        os.getenv("SYNA_BACKEND_PASSWORD")
        or os.getenv("BACKEND_PASSWORD", "")
    )

    return Settings(
        backend_base_url=backend_base_url,
        backend_token=backend_token,
        backend_email=backend_email,
        backend_password=backend_password,
        default_device_id=default_device_id,
        camera_index=int(os.getenv("CAMERA_INDEX", "0")),
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8090")),
        gesture=cfg.get("gesture", {}),
        gesture_map=gesture_map,
        devices=devices,
        node_ids=node_ids,
        gesture_home_id=os.getenv("GESTURE_HOME_ID", "").strip(),
        devices_cache_path=PROJECT_ROOT / "config" / "gesture_devices.cache.json",
        bindings_sync_seconds=float(os.getenv("GESTURE_BINDINGS_SYNC_SECONDS", "10")),
        face=_load_face_section(cfg),
        home=_load_home_section(cfg),
        bindings_path=PROJECT_ROOT
        / os.getenv(
            "GESTURE_BINDINGS_FILE",
            (cfg.get("gesture") or {}).get("bindings_file", "config/gesture_bindings.user.yaml"),
        ),
    )


def _load_face_section(cfg: dict[str, Any]) -> dict[str, Any]:
    """Face AI config: config.yaml `face:` + env overrides (FACE_HOME_ID falls back to GESTURE_HOME_ID)."""
    face = dict(cfg.get("face") or {})
    env_overrides = {
        "home_id": os.getenv("FACE_HOME_ID") or os.getenv("GESTURE_HOME_ID"),
        "camera_index": os.getenv("FACE_CAMERA_INDEX") or os.getenv("CAMERA_INDEX"),
        "camera_id": os.getenv("FACE_CAMERA_ID"),
        "sync_seconds": os.getenv("FACE_SYNC_SECONDS"),
        "unlock_threshold": os.getenv("FACE_UNLOCK_THRESHOLD"),
    }
    for key, value in env_overrides.items():
        if value not in (None, ""):
            face[key] = value.strip()
    return face


def _load_home_section(cfg: dict[str, Any]) -> dict[str, Any]:
    """Trung tâm camera: config.yaml `home:` + biến môi trường cho id thiết bị và mã PIN phụ huynh."""
    home = dict(cfg.get("home") or {})
    devices = {k: dict(v or {}) for k, v in (home.get("devices") or {}).items()}
    for key, env in (("main_door", "MAIN_DOOR_DEVICE_ID"), ("garage_door", "GARAGE_DEVICE_ID"),
                     ("tv", "TV_DEVICE_ID"), ("computer", "COMPUTER_DEVICE_ID")):
        value = os.getenv(env)
        if value not in (None, ""):
            devices.setdefault(key, {})["id"] = value.strip()
    home["devices"] = devices
    pin = os.getenv("PARENT_PIN")
    if pin not in (None, ""):
        home["parent_pin"] = pin.strip()
    return home
