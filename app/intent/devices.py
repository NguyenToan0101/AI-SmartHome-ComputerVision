"""Device registry for gesture control.

Devices come from backend_hesta (`/api/v1/homes/{homeId}/gesture-targets`, kept fresh by the
binding sync) or, when no backend sync is configured, from the static .env / config.yaml IDs
(one device per type, the original behavior).

Each type has a *default* device: the one the left hand selects (1 ngón Đèn, 2 Điều hòa, ...).
Backend marks it with `defaultDevice` (every light is a default device: right-hand
FINGER_GUN switches between them); the other devices are reached through user shortcuts.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .catalog import BACKEND_TYPE_MAP, DEVICE_TYPE_NAMES_VI, DEVICE_TYPES

log = logging.getLogger("perception.devices")


@dataclass(frozen=True)
class GestureDevice:
    id: str
    name: str
    type: str  # one of catalog.DEVICE_TYPES
    room_id: str | None = None
    room_name: str | None = None
    node_id: str | None = None
    is_default: bool = False


@dataclass(frozen=True)
class NamedTarget:
    id: str
    name: str


def normalize_backend_type(raw: str | None) -> str | None:
    if not raw:
        return None
    return BACKEND_TYPE_MAP.get(raw.strip().upper())


class DeviceRegistry:
    def __init__(self, cache_path: Path | None = None):
        self._lock = threading.RLock()
        self._cache_path = cache_path
        self._devices: list[GestureDevice] = []
        self._scenes: dict[str, NamedTarget] = {}
        self._groups: dict[str, NamedTarget] = {}
        self._from_backend = False
        self._load_cache()

    # ---------- population ----------
    @classmethod
    def from_settings(cls, settings: Any) -> DeviceRegistry:
        """Static fallback: one device per type from .env / config.yaml (no names, no rooms)."""
        synced = bool(getattr(settings, "gesture_home_id", ""))
        # The cache only holds backend data, so it is only meaningful when backend sync is on.
        reg = cls(cache_path=getattr(settings, "devices_cache_path", None) if synced else None)
        if not reg._from_backend:
            reg._set_static(settings)
        return reg

    def _set_static(self, settings: Any) -> None:
        devices = []
        for dtype in DEVICE_TYPES:
            dev_id = settings.get_device_id_for_type(dtype)
            if dev_id:
                devices.append(
                    GestureDevice(
                        id=dev_id,
                        name=DEVICE_TYPE_NAMES_VI.get(dtype, dtype),
                        type=dtype,
                        node_id=settings.get_node_id_for_type(dtype),
                        is_default=True,
                    )
                )
        with self._lock:
            self._devices = devices
            self._from_backend = False

    def update_from_backend(self, payload: dict[str, Any]) -> bool:
        """Apply a `gesture-targets` result (backend order is kept). Returns True if anything changed."""
        devices: list[GestureDevice] = []
        for d in payload.get("devices") or []:
            dtype = d.get("gestureType") or normalize_backend_type(d.get("deviceType"))
            if dtype not in DEVICE_TYPES or not d.get("id"):
                continue
            devices.append(
                GestureDevice(
                    id=str(d["id"]),
                    name=str(d.get("name") or dtype),
                    type=dtype,
                    room_id=str(d["roomId"]) if d.get("roomId") else None,
                    room_name=d.get("roomName"),
                    node_id=str(d["nodeId"]) if d.get("nodeId") else None,
                    is_default=bool(d.get("defaultDevice")),
                )
            )
        scenes = {str(s["id"]): NamedTarget(str(s["id"]), str(s.get("name") or "")) for s in payload.get("scenes") or []}
        groups = {str(g["id"]): NamedTarget(str(g["id"]), str(g.get("name") or "")) for g in payload.get("groups") or []}

        with self._lock:
            changed = (devices, scenes, groups) != (self._devices, self._scenes, self._groups) or not self._from_backend
            self._devices, self._scenes, self._groups = devices, scenes, groups
            self._from_backend = True
        if changed:
            self._save_cache()
            log.info("Device registry updated: %d devices, %d scenes, %d groups", len(devices), len(scenes), len(groups))
        return changed

    # ---------- queries ----------
    def get(self, device_id: str | None) -> GestureDevice | None:
        if not device_id:
            return None
        with self._lock:
            return next((d for d in self._devices if d.id == device_id), None)

    def candidates(self, dtype: str) -> list[GestureDevice]:
        """All devices of a type, in backend order."""
        with self._lock:
            return [d for d in self._devices if d.type == dtype]

    def default_device(self, dtype: str) -> GestureDevice | None:
        """The device the left hand selects for a type (first one marked default, else the first)."""
        of_type = self.candidates(dtype)
        return next((d for d in of_type if d.is_default), of_type[0] if of_type else None)

    def available_types(self) -> list[str]:
        return [t for t in DEVICE_TYPES if self.candidates(t)]

    def scene_name(self, scene_id: str) -> str | None:
        target = self._scenes.get(scene_id)
        return target.name if target else None

    def group_name(self, group_id: str) -> str | None:
        target = self._groups.get(group_id)
        return target.name if target else None

    # ---------- cache (offline start) ----------
    def _save_cache(self) -> None:
        if not self._cache_path:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                data = {
                    "devices": [asdict(d) for d in self._devices],
                    "scenes": [asdict(s) for s in self._scenes.values()],
                    "groups": [asdict(g) for g in self._groups.values()],
                }
            self._cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            log.warning("Cannot write device cache %s: %s", self._cache_path, exc)

    def _load_cache(self) -> None:
        if not self._cache_path or not self._cache_path.exists():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            self._devices = [GestureDevice(**d) for d in data.get("devices") or [] if d.get("type") in DEVICE_TYPES]
            self._scenes = {s["id"]: NamedTarget(**s) for s in data.get("scenes") or []}
            self._groups = {g["id"]: NamedTarget(**g) for g in data.get("groups") or []}
            self._from_backend = True
            log.info("Loaded %d devices from cache %s", len(self._devices), self._cache_path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            log.warning("Ignoring unreadable device cache %s: %s", self._cache_path, exc)
