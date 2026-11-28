"""Guard: the gesture catalog in this service and in backend_hesta must agree.

Skipped when backend_hesta is not checked out next to this service.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.intent.catalog import (
    ACTIONS,
    BACKEND_TYPE_MAP,
    CONTEXTS,
    DEFAULT_BINDINGS,
    DEFAULT_GESTURE_KEYS,
    DEVICE_TYPES,
    GESTURES,
    SHORTCUT_ACTIONS,
)

JAVA_CATALOG = (
    Path(__file__).resolve().parents[2]
    / "backend_hesta/src/main/java/com/hesta/backend/service/GestureCatalog.java"
)


@pytest.mark.skipif(not JAVA_CATALOG.exists(), reason="backend_hesta not available")
def test_backend_catalog_matches_perception_catalog():
    java = JAVA_CATALOG.read_text(encoding="utf-8")
    java_gestures = set(re.findall(r'\b(?:g|reserved)\("([A-Z_]+)"', java))
    java_reserved = set(re.findall(r'\breserved\("([A-Z_]+)"', java))
    java_contexts = set(re.findall(r'new Context\("([A-Z_]+)"', java)) | {"GLOBAL"}
    java_types = set(re.findall(r'new Context\("([A-Z_]+)"', java))
    # new Action("CODE", "name", CONTEXTS, TARGET_KIND)
    java_actions = dict(re.findall(r'new Action\("([A-Z_]+)",\s*"[^"]*",\s*[^,]+,\s*TARGET_([A-Z_]+)\)', java))
    java_type_map = dict(re.findall(r'Map\.entry\("([A-Z_]+)",\s*"([A-Z_]+)"\)', java))
    java_types_ordered = re.findall(r'new Context\("([A-Z_]+)"', java)
    java_shortcuts = re.search(r'SHORTCUT_ACTIONS = List\.of\(([^)]*)\)', java).group(1)
    java_left = dict(re.findall(r'key\(LEFT, "([A-Z_]+)"\), new Binding\("SELECT_TYPE", "([A-Z_]+)"\)', java))

    assert java_gestures == {g.id for g in GESTURES}
    assert java_reserved == {g.id for g in GESTURES if g.reserved}
    assert java_contexts == set(CONTEXTS)
    assert java_types == set(DEVICE_TYPES)
    assert java_actions == {a.id: a.target_kind for a in ACTIONS}
    assert java_type_map == BACKEND_TYPE_MAP
    assert java_types_ordered == list(DEVICE_TYPES)  # left-hand finger order
    assert re.findall(r'"([A-Z_]+)"', java_shortcuts) == list(SHORTCUT_ACTIONS)
    assert java_left == {k.split(":")[1]: b.target for k, b in DEFAULT_BINDINGS["GLOBAL"].items() if k.startswith("LEFT:")}
    # Same explicit list as GestureShortcutServiceTest.catalog_defaultsMatchFingerOrderAndAreValid
    assert DEFAULT_GESTURE_KEYS == {
        "LEFT:POINTING", "LEFT:TWO_FINGERS", "LEFT:THREE_FINGERS", "LEFT:FOUR_FINGERS", "LEFT:OPEN_PALM",
        "RIGHT:OPEN_PALM", "RIGHT:FOUR_FINGERS", "RIGHT:FIST", "RIGHT:THUMBS_UP", "RIGHT:PINCH",
        "RIGHT:TWO_FINGERS", "RIGHT:POINTING", "RIGHT:FINGER_GUN", "RIGHT:SWIPE_RIGHT", "RIGHT:SWIPE_LEFT",
        "RIGHT:CIRCLE_CW", "RIGHT:CIRCLE_CCW", "RIGHT:SHAKA", "RIGHT:THREE_FINGERS", "RIGHT:THUMBS_DOWN",
        "RIGHT:MOVE_UP", "RIGHT:MOVE_DOWN",
    }
