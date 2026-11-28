"""End-to-End Pipeline Tests: Gesture -> Intent -> Dispatcher -> DeviceClient -> State Synchronization."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.command.auth_client import AuthClient
from app.command.device_client import DeviceClient
from app.command.dispatcher import Dispatcher
from app.config import GestureMapping, Settings
from app.intent.gesture_intent import gesture_to_intent
from app.intent.models import CommandStatus, GestureResult


@pytest.fixture
def e2e_settings() -> Settings:
    mappings = {
        "OPEN_PALM": GestureMapping(device_id="f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4", action="POWER_ON"),
        "FIST": GestureMapping(device_id="f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4", action="POWER_OFF"),
        "SWIPE_LEFT": GestureMapping(
            device_id="f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4",
            action="SET_RGB",
            parameters={"r": 255, "g": 0, "b": 0},
        ),
    }
    return Settings(
        backend_base_url="http://localhost:8080",
        backend_token="mock-jwt-token",
        backend_email="",
        backend_password="",
        default_device_id="f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4",
        camera_index=0,
        api_host="127.0.0.1",
        api_port=8090,
        gesture={"min_confidence": 0.60, "stable_frames": 5, "cooldown_seconds": 2.0},
        gesture_map=mappings,
    )


class TestEndToEndPipeline:
    def test_open_palm_turn_on_led_flow(self, e2e_settings: Settings):
        # 1. User shows OPEN_PALM gesture to camera
        gesture_result = GestureResult(gesture="OPEN_PALM", confidence=0.91, source="GESTURE_AI")

        # 2. Intent Resolution
        intent = gesture_to_intent(gesture_result, e2e_settings)
        assert intent is not None
        assert intent.action == "POWER_ON"
        assert intent.device_id == "f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4"

        # 3. Backend Client & Dispatcher Execution
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-e2e-01",
                "success": True,
                "status": "SUCCESS",
                "message": "Device acknowledged via state telemetry",
                "acknowledgedState": {"power": "ON"},
            },
        }
        mock_session.request.return_value = mock_response

        auth = AuthClient(base_url=e2e_settings.backend_base_url, token=e2e_settings.backend_token)
        device_client = DeviceClient(base_url=e2e_settings.backend_base_url, auth=auth, session=mock_session)
        dispatcher = Dispatcher(device_client)

        # 4. Dispatch Intent
        exec_result = dispatcher.dispatch(intent)

        # 5. Verify physical state synchronization
        assert exec_result.success is True
        assert exec_result.status == CommandStatus.SUCCEEDED
        assert exec_result.acknowledged_state == {"power": "ON"}
        assert exec_result.command_id == "cmd-e2e-01"

    def test_swipe_left_set_rgb_flow(self, e2e_settings: Settings):
        # 1. Dynamic Gesture Detected: SWIPE_LEFT
        gesture_result = GestureResult(gesture="SWIPE_LEFT", confidence=0.85, source="GESTURE_AI")

        # 2. Intent Resolution
        intent = gesture_to_intent(gesture_result, e2e_settings)
        assert intent is not None
        assert intent.action == "SET_RGB"
        assert intent.parameters == {"r": 255, "g": 0, "b": 0}

        # 3. Backend Dispatch
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 1000,
            "result": {
                "commandId": "cmd-rgb-e2e",
                "success": True,
                "status": "SUCCESS",
                "acknowledgedState": {"r": 255, "g": 0, "b": 0},
            },
        }
        mock_session.request.return_value = mock_response

        auth = AuthClient(base_url=e2e_settings.backend_base_url, token=e2e_settings.backend_token)
        device_client = DeviceClient(base_url=e2e_settings.backend_base_url, auth=auth, session=mock_session)
        dispatcher = Dispatcher(device_client)

        exec_result = dispatcher.dispatch(intent)
        assert exec_result.success is True
        assert exec_result.status == CommandStatus.SUCCEEDED
        assert exec_result.acknowledged_state == {"r": 255, "g": 0, "b": 0}
