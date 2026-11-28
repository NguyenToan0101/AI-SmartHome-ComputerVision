"""Gửi lệnh tới các thiết bị của trung tâm camera qua backend_hesta.

    main_door   -> mở cửa chính (nhận diện khuôn mặt ở Camera cửa chính)
    garage_door -> mở cửa garage (nhận diện biển số ở Camera Garage)
    tv, computer -> bật / tắt (hết giờ chơi ở Camera phòng con; phụ huynh tắt từ xa khi Camera giám sát báo
                    con xem TV / chơi máy tính quá giờ)

Id thiết bị + lệnh lấy từ config.yaml ``home.devices`` (hoặc biến môi trường *_DEVICE_ID).
Chưa cấu hình id hoặc chạy ``dry_run`` -> chỉ ghi log, không gửi lệnh nào.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from ..config import Settings
from ..intent.models import ExecutionResult, Intent

log = logging.getLogger("perception.home")

DEVICE_NAMES_VI = {
    "main_door": "Cửa chính",
    "garage_door": "Cửa garage",
    "tv": "TV",
    "computer": "Máy tính",
}
DEFAULT_ACTIONS = {
    "main_door": {"action": "OPEN"},
    "garage_door": {"action": "OPEN"},
    "tv": {"turn_on": "POWER_ON", "turn_off": "POWER_OFF"},
    "computer": {"turn_on": "POWER_ON", "turn_off": "POWER_OFF"},
}


@dataclass(frozen=True)
class ActionOutcome:
    ok: bool
    sent: bool  # False = chỉ ghi log (chạy thử / chưa cấu hình id)
    message: str


def _build_dispatcher(settings: Settings):
    from .auth_client import AuthClient
    from .device_client import DeviceClient
    from .dispatcher import Dispatcher

    auth = AuthClient(base_url=settings.backend_base_url, token=settings.backend_token,
                      email=settings.backend_email, password=settings.backend_password)
    return Dispatcher(DeviceClient(base_url=settings.backend_base_url, auth=auth),
                      home_id=settings.gesture_home_id)


class HomeActions:
    def __init__(self, settings: Settings, dry_run: bool = False,
                 dispatcher_factory: Callable[[], Any] | None = None):
        self._settings = settings
        self._devices: dict[str, dict[str, Any]] = (settings.home or {}).get("devices") or {}
        self.dry_run = dry_run
        self._factory = dispatcher_factory or (lambda: _build_dispatcher(settings))
        self._dispatcher = None

    def device_id(self, key: str) -> str:
        return str((self._devices.get(key) or {}).get("id") or "").strip()

    def action_of(self, key: str, kind: str = "action") -> str:
        cfg = {**DEFAULT_ACTIONS.get(key, {}), **{k: v for k, v in (self._devices.get(key) or {}).items() if v}}
        return str(cfg.get(kind) or "")

    def send(self, key: str, kind: str = "action", source: str = "HOME_CAMERA") -> ActionOutcome:
        name = DEVICE_NAMES_VI.get(key, key)
        action = self.action_of(key, kind)
        device_id = self.device_id(key)
        if not action:
            return ActionOutcome(False, False, f"{name}: không có lệnh '{kind}'")
        if self.dry_run:
            log.info("[CHẠY THỬ] %s -> %s (không gửi lệnh)", name, action)
            return ActionOutcome(True, False, f"[CHẠY THỬ] {name}: {action}")
        if not device_id:
            log.warning("%s chưa có id thiết bị (config.yaml home.devices.%s.id) -> chỉ ghi log lệnh %s",
                        name, key, action)
            return ActionOutcome(False, False, f"{name} chưa cấu hình id thiết bị (lệnh {action} chưa gửi)")
        if self._dispatcher is None:
            self._dispatcher = self._factory()
        result: ExecutionResult = self._dispatcher.dispatch(
            Intent(device_id=device_id, action=action, source=source, raw=key))
        if result.success:
            return ActionOutcome(True, True, f"{name}: {action} thành công")
        return ActionOutcome(False, True, f"{name}: {action} thất bại ({result.error_code or result.status}: "
                                          f"{result.message})")

    def open_main_door(self) -> ActionOutcome:
        return self.send("main_door", "action", source="FACE_DOOR")

    def open_garage(self) -> ActionOutcome:
        return self.send("garage_door", "action", source="PLATE_GARAGE")

    def power_on(self, key: str, source: str = "STUDY_REWARD") -> ActionOutcome:
        return self.send(key, "turn_on", source=source)

    def power_off(self, key: str, source: str = "STUDY_REWARD") -> ActionOutcome:
        return self.send(key, "turn_off", source=source)
