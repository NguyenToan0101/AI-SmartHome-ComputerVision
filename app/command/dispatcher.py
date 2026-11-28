"""Dispatcher — Central bridge connecting Gesture Intent to Device Execution."""

from __future__ import annotations

import logging

from ..intent.models import CommandStatus, ExecutionResult, Intent
from .device_client import (
    AuthFailedError,
    BackendUnavailableError,
    CommandError,
    CommandTimeoutError,
    DeviceClient,
    DeviceNotFoundError,
    DeviceOfflineError,
)

log = logging.getLogger("perception.dispatch")


class Dispatcher:
    def __init__(self, device_client: DeviceClient, home_id: str = ""):
        self._client = device_client
        self._home_id = home_id

    def dispatch(self, intent: Intent) -> ExecutionResult:
        """Dispatch a resolved Intent to the backend device controller."""
        log.info(
            "[%s] Dispatching %s -> device %s (raw=%r, params=%s)",
            intent.source,
            intent.action,
            intent.device_id,
            intent.raw,
            intent.parameters,
        )
        try:
            if intent.kind == "SCENE":
                result = self._client.run_scene(self._home_id, intent.device_id)
            elif intent.kind == "GROUP":
                result = self._client.group_command(intent.device_id, intent.action, intent.parameters)
            else:
                result = self._client.send_command(intent.device_id, intent.action, intent.parameters)
            log.info(
                "[%s] Command completed: status=%s, success=%s, state=%s",
                intent.source,
                result.status,
                result.success,
                result.acknowledged_state,
            )
            return result
        except CommandTimeoutError as exc:
            log.warning("[%s] Command TIMEOUT for device %s: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=CommandStatus.TIMEOUT,
                success=False,
                message=str(exc),
                error_code="TIMEOUT_NO_ACK",
            )
        except DeviceOfflineError as exc:
            log.warning("[%s] Device %s is OFFLINE: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=CommandStatus.DEVICE_OFFLINE,
                success=False,
                message=str(exc),
                error_code="DEVICE_OFFLINE",
            )
        except DeviceNotFoundError as exc:
            log.error("[%s] Device %s NOT FOUND: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=CommandStatus.FAILED,
                success=False,
                message=str(exc),
                error_code="DEVICE_NOT_FOUND",
            )
        except AuthFailedError as exc:
            log.error("[%s] Authentication/Authorization failed for %s: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=CommandStatus.FAILED,
                success=False,
                message=str(exc),
                error_code="UNAUTHENTICATED",
            )
        except BackendUnavailableError as exc:
            log.error("[%s] Backend unreachable for %s: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=CommandStatus.FAILED,
                success=False,
                message=str(exc),
                error_code="BACKEND_UNAVAILABLE",
            )
        except CommandError as exc:
            log.error("[%s] Command failed for %s: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=exc.status,
                success=False,
                message=str(exc),
                error_code=exc.error_code or "FAILED",
            )
        except Exception as exc:
            log.exception("[%s] Unexpected error dispatching to %s: %s", intent.source, intent.device_id, exc)
            return ExecutionResult(
                device_id=intent.device_id,
                action=intent.action,
                status=CommandStatus.FAILED,
                success=False,
                message=f"Internal error: {exc}",
                error_code="INTERNAL_ERROR",
            )
