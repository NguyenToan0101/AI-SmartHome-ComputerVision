"""Tests for Device State Synchronization Lifecycle and Verification."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.command.device_client import DeviceClient
from app.intent.models import CommandStatus


class TestStateSynchronization:
    def test_succeeded_when_physical_state_confirmed(self):
        """When ESP32 returns state telemetry/ACK containing confirmed physical state."""
        mock_auth = MagicMock()
        mock_auth.get_access_token.return_value = "token"
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-ack-01",
                "success": True,
                "status": "SUCCESS",
                "message": "Device acknowledged via state telemetry",
                "acknowledgedState": {"power": "ON", "brightness": 100},
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-led-01", "POWER_ON")

        assert result.status == CommandStatus.SUCCEEDED
        assert result.acknowledged_state == {"power": "ON", "brightness": 100}

    def test_acknowledged_when_backend_accepts_without_instant_telemetry(self):
        """When backend MQTT publisher dispatched the command but telemetry is asynchronous."""
        mock_auth = MagicMock()
        mock_auth.get_access_token.return_value = "token"
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-sent-01",
                "success": True,
                "status": "ACKNOWLEDGED",
                "message": "Command dispatched to MQTT broker",
                "acknowledgedState": None,
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-led-01", "POWER_ON")

        assert result.status == CommandStatus.ACKNOWLEDGED
        assert result.acknowledged_state is None

    def test_timeout_when_esp32_silent(self):
        """When ESP32 fails to respond within timeoutMs."""
        mock_auth = MagicMock()
        mock_auth.get_access_token.return_value = "token"
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-timeout-01",
                "success": False,
                "status": "TIMEOUT",
                "errorCode": "TIMEOUT_NO_ACK",
                "message": "Device did not acknowledge within 5000 ms",
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-led-01", "POWER_ON")

        assert result.status == CommandStatus.TIMEOUT
        assert result.success is False
        assert result.error_code == "TIMEOUT_NO_ACK"

    def test_failed_when_backend_rejects_command(self):
        """When command execution is rejected."""
        mock_auth = MagicMock()
        mock_auth.get_access_token.return_value = "token"
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-failed-01",
                "success": False,
                "status": "FAILED",
                "errorCode": "DEVICE_BUSY",
                "message": "Device rejected the command",
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-led-01", "POWER_ON")

        assert result.status == CommandStatus.FAILED
        assert result.success is False
        assert result.error_code == "DEVICE_BUSY"
