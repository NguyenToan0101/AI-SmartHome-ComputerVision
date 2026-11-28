"""Device command client integrating with SYNA SmartHome OS backend_hesta.

Backend contract:
  POST /api/v1/devices/{deviceId}/command
       body: {"action": "POWER_ON" | "POWER_OFF" | "SET_RGB" | "SET_BRIGHTNESS", "parameters": {...}}
       response: ApiResponse<CommandResult> where
                 result: { commandId, success, status, errorCode, message, acknowledgedState, latencyMs }
  GET  /api/v1/devices/{deviceId}
       response: ApiResponse<DeviceResponse> where
                 result: { id, name, status, currentState, deviceType, ... }
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from ..intent.models import CommandStatus, ExecutionResult
from .auth_client import AuthClient

log = logging.getLogger("perception.device")


class CommandError(RuntimeError):
    def __init__(self, message: str, status: CommandStatus = CommandStatus.FAILED, error_code: str | None = None):
        super().__init__(message)
        self.status = status
        self.error_code = error_code


class AuthFailedError(CommandError):
    def __init__(self, message: str):
        super().__init__(message, status=CommandStatus.FAILED, error_code="UNAUTHENTICATED")


class DeviceNotFoundError(CommandError):
    def __init__(self, message: str):
        super().__init__(message, status=CommandStatus.FAILED, error_code="DEVICE_NOT_FOUND")


class DeviceOfflineError(CommandError):
    def __init__(self, message: str):
        super().__init__(message, status=CommandStatus.DEVICE_OFFLINE, error_code="DEVICE_OFFLINE")


class CommandTimeoutError(CommandError):
    def __init__(self, message: str):
        super().__init__(message, status=CommandStatus.TIMEOUT, error_code="TIMEOUT_NO_ACK")


class BackendUnavailableError(CommandError):
    def __init__(self, message: str):
        super().__init__(message, status=CommandStatus.FAILED, error_code="BACKEND_UNAVAILABLE")


class DeviceClient:
    def __init__(self, base_url: str, auth: AuthClient, session: requests.Session | None = None, timeout: float = 8.0):
        self._base = base_url.rstrip("/")
        self._auth = auth
        self._http = session or requests.Session()
        self._timeout = timeout

    def send_command(self, device_id: str, action: str, parameters: dict[str, Any] | None = None) -> ExecutionResult:
        """Send a device control command to backend_hesta and track physical state synchronization."""
        if not device_id or not device_id.strip():
            raise DeviceNotFoundError("No device ID provided for command dispatch")

        params = dict(parameters) if parameters else {}
        
        # Build payload matching backend_hesta DeviceController and MqttDeviceCommandServiceImpl
        body: dict[str, Any] = {
            "action": action,
            "parameters": params,
        }
        # Flatten parameters to root level as well for flexible backend/node extraction
        for k, v in params.items():
            if k not in body:
                body[k] = v

        log.info("Sending command to device %s: action=%s, params=%s", device_id, action, params)
        start_time = time.monotonic()

        is_realtime = action in ("SET_RGB", "SET_BRIGHTNESS") or (params.get("realtime") is True) or (params.get("waitForAck") is False)
        req_timeout = 2.5 if is_realtime else self._timeout

        data = self._request("POST", f"/api/v1/devices/{device_id}/command", json=body, timeout=req_timeout)
        latency_ms = (time.monotonic() - start_time) * 1000

        # Parse CommandResult from response envelope
        command_id = data.get("commandId")
        success = bool(data.get("success", False))
        backend_status = str(data.get("status", "")).upper()
        message = str(data.get("message", ""))
        error_code = data.get("errorCode")
        ack_state = data.get("acknowledgedState")

        if backend_status == "TIMEOUT" or error_code == "TIMEOUT_NO_ACK":
            log.warning("Device %s command timed out waiting for physical ACK/state: %s", device_id, message)
            return ExecutionResult(
                device_id=device_id,
                action=action,
                status=CommandStatus.TIMEOUT,
                success=False,
                command_id=command_id,
                message=message or "Device did not acknowledge command in time",
                error_code="TIMEOUT_NO_ACK",
                latency_ms=latency_ms,
            )

        if not success or backend_status == "FAILED":
            log.error("Device %s command failed: %s (code=%s)", device_id, message, error_code)
            return ExecutionResult(
                device_id=device_id,
                action=action,
                status=CommandStatus.FAILED,
                success=False,
                command_id=command_id,
                message=message or "Command execution rejected by device/backend",
                error_code=error_code or "EXECUTION_FAILED",
                latency_ms=latency_ms,
            )

        # Physical confirmation check
        if ack_state is not None:
            # Physical device confirmed state via telemetry or state ACK
            status = CommandStatus.SUCCEEDED
            log.info("Physical state CONFIRMED for device %s: %s (in %.1f ms)", device_id, ack_state, latency_ms)
        elif backend_status in ("SUCCESS", "ACKNOWLEDGED"):
            status = CommandStatus.ACKNOWLEDGED
            log.info("Command ACKNOWLEDGED for device %s: %s", device_id, message)
        else:
            status = CommandStatus.ACKNOWLEDGED

        return ExecutionResult(
            device_id=device_id,
            action=action,
            status=status,
            success=True,
            command_id=command_id,
            message=message,
            error_code=None,
            acknowledged_state=ack_state,
            latency_ms=latency_ms,
        )

    def run_scene(self, home_id: str, scene_id: str) -> ExecutionResult:
        """Execute a scene: POST /api/v1/homes/{homeId}/scenes/{sceneId}/execute (async, returns quickly)."""
        if not home_id or not scene_id:
            raise CommandError("Scene execution needs both home id (GESTURE_HOME_ID) and scene id")
        start = time.monotonic()
        data = self._request("POST", f"/api/v1/homes/{home_id}/scenes/{scene_id}/execute?async=true")
        return ExecutionResult(
            device_id=scene_id,
            action="RUN_SCENE",
            status=CommandStatus.ACKNOWLEDGED,
            success=True,
            command_id=str(data.get("id") or data.get("executionId") or "") or None,
            message=str(data.get("status") or ""),
            latency_ms=(time.monotonic() - start) * 1000,
        )

    def group_command(self, group_id: str, action: str, parameters: dict[str, Any] | None = None) -> ExecutionResult:
        """Send TURN_ON / TURN_OFF to a device group: POST /api/v1/device-groups/{groupId}/command."""
        if not group_id:
            raise CommandError("No device group id provided")
        start = time.monotonic()
        data = self._request(
            "POST", f"/api/v1/device-groups/{group_id}/command",
            json={"action": action, "parameters": dict(parameters or {})},
        )
        failures = int(data.get("failureCount") or 0)
        return ExecutionResult(
            device_id=group_id,
            action=action,
            status=CommandStatus.SUCCEEDED if failures == 0 else CommandStatus.FAILED,
            success=failures == 0,
            message=f"{data.get('successCount', '?')}/{data.get('totalDevices', '?')} thiết bị",
            error_code=None if failures == 0 else "GROUP_PARTIAL_FAILURE",
            latency_ms=(time.monotonic() - start) * 1000,
        )

    def get_device_detail(self, device_id: str) -> dict[str, Any]:
        """Fetch device information and current state from GET /api/v1/devices/{deviceId}."""
        data = self._request("GET", f"/api/v1/devices/{device_id}")
        if not isinstance(data, dict):
            raise CommandError(f"Malformed device detail response: {data!r}")
        return data

    def get_json(self, path: str) -> Any:
        """GET a backend_hesta endpoint and return its `result` (lists come back as {"data": [...]})."""
        return self._request("GET", path)

    def _request(self, method: str, path: str, *, json: dict | None = None, timeout: float | None = None, _retry: bool = True) -> dict[str, Any]:
        url = f"{self._base}{path}"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        token = self._auth.get_access_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        req_timeout = timeout or self._timeout
        try:
            resp = self._http.request(method, url, json=json, headers=headers, timeout=req_timeout)
        except requests.Timeout as exc:
            raise CommandTimeoutError(f"HTTP request to {url} timed out after {req_timeout}s") from exc
        except requests.RequestException as exc:
            raise BackendUnavailableError(f"Cannot reach backend_hesta at {url}: {exc}") from exc

        # Handle 401 Unauthorized with single token refresh retry
        if resp.status_code == 401 and _retry:
            log.info("HTTP 401 from %s — invalidating auth token and retrying once", path)
            self._auth.invalidate()
            return self._request(method, path, json=json, timeout=timeout, _retry=False)

        if resp.status_code == 401:
            raise AuthFailedError(f"Authentication failed: HTTP 401 Unauthorized for {path}")
        if resp.status_code == 403:
            raise AuthFailedError(f"Access forbidden: HTTP 403 Forbidden for {path}")
        if resp.status_code == 404:
            raise DeviceNotFoundError(f"Device or resource not found: HTTP 404 for {path}")
        if resp.status_code >= 500:
            raise BackendUnavailableError(f"Backend internal error: HTTP {resp.status_code} for {path}")
        if resp.status_code >= 400:
            raise CommandError(f"HTTP error {resp.status_code} for {path}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise CommandError(f"Non-JSON response received from {url}") from exc

        # backend_hesta envelope: { code: 1000, message: "...", result: { ... } }
        code = payload.get("code")
        if code is not None and code != 1000:
            msg = payload.get("message", "Unknown error")
            if "NOT_FOUND" in str(msg).upper():
                raise DeviceNotFoundError(f"Backend reported device not found: {msg}")
            raise CommandError(f"Backend rejected command (code={code}): {msg}")

        result = payload.get("result")
        if result is None:
            # Fallback to data if present
            result = payload.get("data")

        if isinstance(result, dict):
            return result
        elif result is None:
            return {}
        else:
            return {"data": result}
