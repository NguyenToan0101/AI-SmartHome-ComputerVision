"""Pull the home's gesture configuration from backend_hesta.

- Shortcuts (`GET /api/v1/homes/{homeId}/gesture-shortcuts`): the owner's own gestures for a specific
  device / scene / device group, edited in the SYNA app; written to the BindingStore (and its YAML file,
  which is also an offline cache). The default gestures are fixed and never synced.
- Targets (`GET /api/v1/homes/{homeId}/gesture-targets`): the home's controllable devices (with the
  default device of each type, room and node), scenes and device groups, loaded into the DeviceRegistry.

If the backend is unreachable, the last synced data stays in effect.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import requests

from ..intent.bindings import BindingStore
from ..intent.catalog import binding_key
from ..intent.devices import DeviceRegistry
from .auth_client import AuthClient

log = logging.getLogger("perception.binding_sync")


class BackendBindingSync:
    def __init__(
        self,
        base_url: str,
        auth: AuthClient,
        home_id: str,
        store: BindingStore,
        devices: DeviceRegistry | None = None,
        interval_seconds: float = 10.0,
        timeout: float = 5.0,
        session: requests.Session | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._auth = auth
        self._home_id = home_id
        self._store = store
        self._devices = devices
        self._interval = interval_seconds
        self._timeout = timeout
        self._http = session or requests.Session()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sync_once(self) -> bool:
        """Fetch and apply shortcuts (and targets). Returns True if the shortcuts fetch succeeded."""
        ok = self._sync_bindings()
        if self._devices is not None:
            self._sync_targets()
        return ok

    def _sync_bindings(self) -> bool:
        try:
            payload = self._get(f"/api/v1/homes/{self._home_id}/gesture-shortcuts")
        except Exception as exc:  # network, auth or parse errors must not kill the gesture loop
            log.warning("Gesture shortcut sync failed, keeping local shortcuts: %s", exc)
            return False

        result = payload.get("result") if isinstance(payload, dict) else None
        shortcuts: dict[str, Any] = {}
        for item in (result or {}).get("shortcuts") or []:
            if not item.get("gesture") or not item.get("action"):
                continue
            key = binding_key(item.get("hand") or "RIGHT", item["gesture"])
            shortcuts[key] = {"action": item["action"], "target": item.get("target")}
        if self._store.replace_shortcuts(shortcuts):
            log.info("Gesture shortcuts updated from backend (%d)", len(shortcuts))
        return True

    def _sync_targets(self) -> bool:
        try:
            payload = self._get(f"/api/v1/homes/{self._home_id}/gesture-targets")
        except Exception as exc:
            log.warning("Gesture targets sync failed, keeping cached devices: %s", exc)
            return False
        result = payload.get("result") if isinstance(payload, dict) else None
        if isinstance(result, dict):
            self._devices.update_from_backend(result)
            return True
        return False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gesture-binding-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(self._interval)
            if not self._stop.is_set():
                self.sync_once()

    def _get(self, path: str, _retry: bool = True) -> Any:
        headers = {}
        token = self._auth.get_access_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        resp = self._http.get(self._base_url + path, headers=headers, timeout=self._timeout)
        if resp.status_code == 401 and _retry:
            self._auth.invalidate()
            return self._get(path, _retry=False)
        resp.raise_for_status()
        return resp.json()
