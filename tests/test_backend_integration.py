"""Tests for backend_hesta API Integration: Command Dispatch, Auth, and HTTP Error Handling."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from app.command.auth_client import AuthClient, AuthError
from app.command.device_client import (
    AuthFailedError,
    BackendUnavailableError,
    CommandError,
    CommandTimeoutError,
    DeviceClient,
    DeviceNotFoundError,
)
from app.command.dispatcher import Dispatcher
from app.intent.models import CommandStatus, Intent


@pytest.fixture
def mock_auth():
    auth = MagicMock(spec=AuthClient)
    auth.get_access_token.return_value = "mocked-jwt-token"
    return auth


class TestAuthClient:
    def test_static_bearer_token_usage(self):
        auth = AuthClient(base_url="http://localhost:8080", token="custom-static-token")
        assert auth.get_access_token() == "custom-static-token"

    def test_successful_login_with_credentials(self):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "message": "Success",
            "result": {
                "accessToken": "new-login-token-xyz",
                "refreshToken": "refresh-token-123",
                "expiresIn": 3600,
                "user": {"email": "user@hesta.com", "id": "u-01"},
            },
        }
        mock_session.post.return_value = mock_response

        auth = AuthClient(
            base_url="http://localhost:8080",
            email="user@hesta.com",
            password="secretPassword",
            session=mock_session,
        )
        token = auth.get_access_token()
        assert token == "new-login-token-xyz"
        mock_session.post.assert_called_once()

    def test_login_401_raises_auth_error(self):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Bad credentials"
        mock_session.post.return_value = mock_response

        auth = AuthClient(
            base_url="http://localhost:8080",
            email="bad@hesta.com",
            password="wrong",
            session=mock_session,
        )
        with pytest.raises(AuthError):
            auth.login()


class TestDeviceClientCommands:
    def test_send_command_success_with_ack_state(self, mock_auth):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "message": None,
            "result": {
                "commandId": "cmd-12345",
                "success": True,
                "status": "SUCCESS",
                "message": "Device acknowledged via state telemetry",
                "errorCode": None,
                "acknowledgedState": {"power": "ON"},
                "latencyMs": 85,
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-01", "POWER_ON")

        assert result.success is True
        assert result.status == CommandStatus.SUCCEEDED
        assert result.command_id == "cmd-12345"
        assert result.acknowledged_state == {"power": "ON"}

        # Verify call payload format matches backend_hesta
        mock_session.request.assert_called_once()
        args, kwargs = mock_session.request.call_args
        assert kwargs["json"]["action"] == "POWER_ON"
        assert kwargs["headers"]["Authorization"] == "Bearer mocked-jwt-token"

    def test_send_command_rgb_parameters(self, mock_auth):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-rgb",
                "success": True,
                "status": "SUCCESS",
                "acknowledgedState": {"r": 255, "g": 0, "b": 0},
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-01", "SET_RGB", {"r": 255, "g": 0, "b": 0})

        assert result.success is True
        kwargs = mock_session.request.call_args[1]
        assert kwargs["json"]["action"] == "SET_RGB"
        assert kwargs["json"]["parameters"] == {"r": 255, "g": 0, "b": 0}
        assert kwargs["json"]["r"] == 255

    def test_device_not_found_raises_error(self, mock_auth):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "Device not found"
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        with pytest.raises(DeviceNotFoundError):
            client.send_command("non-existent-device", "POWER_ON")

    def test_timeout_from_backend(self, mock_auth):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-timeout",
                "success": False,
                "status": "TIMEOUT",
                "errorCode": "TIMEOUT_NO_ACK",
                "message": "Device did not acknowledge within 5000 ms",
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        result = client.send_command("dev-01", "POWER_ON")
        assert result.success is False
        assert result.status == CommandStatus.TIMEOUT
        assert result.error_code == "TIMEOUT_NO_ACK"

    def test_network_connection_failure(self, mock_auth):
        mock_session = MagicMock()
        mock_session.request.side_effect = requests.ConnectionError("Connection refused")

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        with pytest.raises(BackendUnavailableError):
            client.send_command("dev-01", "POWER_ON")

    def test_get_device_detail(self, mock_auth):
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "id": "dev-01",
                "name": "LED Strip",
                "status": "ONLINE",
                "currentState": {"power": "ON", "brightness": 100},
                "deviceType": "LED",
            },
        }
        mock_session.request.return_value = mock_response

        client = DeviceClient("http://localhost:8080", auth=mock_auth, session=mock_session)
        detail = client.get_device_detail("dev-01")
        assert detail["id"] == "dev-01"
        assert detail["status"] == "ONLINE"
        assert detail["currentState"]["power"] == "ON"


class TestDispatcher:
    def test_dispatch_intent_success(self, mock_auth):
        client = MagicMock(spec=DeviceClient)
        from app.intent.models import ExecutionResult
        client.send_command.return_value = ExecutionResult(
            device_id="dev-01",
            action="POWER_ON",
            status=CommandStatus.SUCCEEDED,
            success=True,
            acknowledged_state={"power": "ON"},
        )

        dispatcher = Dispatcher(client)
        intent = Intent(device_id="dev-01", action="POWER_ON", source="GESTURE_AI")
        result = dispatcher.dispatch(intent)

        assert result.success is True
        assert result.status == CommandStatus.SUCCEEDED

    def test_dispatch_handles_backend_unavailable_without_crash(self, mock_auth):
        client = MagicMock(spec=DeviceClient)
        client.send_command.side_effect = BackendUnavailableError("Backend down")

        dispatcher = Dispatcher(client)
        intent = Intent(device_id="dev-01", action="POWER_ON")
        result = dispatcher.dispatch(intent)

        assert result.success is False
        assert result.status == CommandStatus.FAILED
        assert result.error_code == "BACKEND_UNAVAILABLE"
