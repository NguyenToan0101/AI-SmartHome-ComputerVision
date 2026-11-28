"""Shared Models for Gesture AI, Intents, and Device Execution Lifecycle."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DeviceType(str, Enum):
    LIGHT = "LIGHT"
    AC = "AC"
    FAN = "FAN"
    ROLLING_DOOR = "ROLLING_DOOR"
    CURTAIN = "CURTAIN"
    WATER_PUMP = "WATER_PUMP"


class CommandStatus(str, Enum):
    IDLE = "IDLE"
    PENDING = "PENDING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    DEVICE_OFFLINE = "DEVICE_OFFLINE"


@dataclass(frozen=True)
class GestureResult:
    """Standardized representation of a recognized gesture."""
    gesture: str
    confidence: float
    timestamp: float = field(default_factory=time.time)
    source: str = "GESTURE_AI"
    tracking_id: str | None = None
    keypoints: dict[str, Any] | None = None
    target_device_type: str | None = None
    hand: str = "RIGHT"  # Which hand performed the gesture (two-hand gestures count as RIGHT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gesture": self.gesture,
            "confidence": round(self.confidence, 4),
            "timestamp": self.timestamp,
            "source": self.source,
            "trackingId": self.tracking_id,
            "targetDeviceType": self.target_device_type,
            "hand": self.hand,
        }


@dataclass(frozen=True)
class TwoHandFrame:
    """State of both hands in a single frame."""
    left_hand_gesture: str | None = None
    left_hand_fingers: int = 0
    right_hand_gesture: str | None = None
    right_hand_fingers: int = 0
    right_index_x: float | None = None
    right_index_y: float | None = None
    pose_gesture: str | None = None
    two_hand_gesture: str | None = None  # HAND_HEART / HANDS_APART / HANDS_TOGETHER
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class Intent:
    """A resolved device control intention mapped from a gesture."""
    device_id: str
    action: str
    parameters: dict[str, Any] = field(default_factory=dict)
    source: str = "GESTURE_AI"
    raw: str = ""
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)
    target_device_type: str | None = None
    # DEVICE: device_id is a device; SCENE: device_id is a scene id; GROUP: device_id is a group id
    kind: str = "DEVICE"
    target_name: str | None = None


@dataclass
class ExecutionResult:
    """Tracks the end-to-end execution lifecycle and state synchronization."""
    device_id: str
    action: str
    status: CommandStatus = CommandStatus.IDLE
    success: bool = False
    command_id: str | None = None
    message: str = ""
    error_code: str | None = None
    acknowledged_state: dict[str, Any] | None = None
    latency_ms: float | None = None
    timestamp: float = field(default_factory=time.time)
