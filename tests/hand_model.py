"""Anatomical synthetic hand (21 MediaPipe-style landmarks) for classifier tests.

The hand is built in a canonical frame (palm facing the camera, fingers up, image y down) from typical
proportions, then scaled (hand far from / close to the camera), rotated in the image plane, optionally
mirrored (left hand) and placed at (cx, cy). Finger flexion bends each joint towards the camera (-z).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0


# (MCP x, MCP y, spread angle deg from "up", segment lengths) - units of palm length (wrist -> middle MCP)
_FINGERS = {
    "index": ((-0.30, -0.92), -9.0, (0.45, 0.27, 0.22)),
    "middle": ((-0.08, -1.00), -2.0, (0.50, 0.30, 0.23)),
    "ring": ((0.13, -0.95), 6.0, (0.47, 0.28, 0.22)),
    "pinky": ((0.32, -0.82), 15.0, (0.36, 0.21, 0.19)),
}
_INDICES = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}

# Thumb poses: (CMC, MCP, IP, TIP) in the canonical frame
_THUMBS = {
    "open": ((-0.22, -0.18), (-0.45, -0.38), (-0.66, -0.60), (-0.82, -0.80)),  # spread out (5 fingers)
    "adducted": ((-0.22, -0.18), (-0.42, -0.40), (-0.50, -0.64), (-0.55, -0.86)),  # along the index
    "folded": ((-0.22, -0.18), (-0.42, -0.40), (-0.20, -0.56), (0.05, -0.64)),  # across the palm (4 fingers)
    "tucked": ((-0.22, -0.18), (-0.40, -0.42), (-0.25, -0.62), (-0.05, -0.72)),  # wrapped over a fist
}


def make_hand(
    fingers: str = "11111",  # thumb, index, middle, ring, pinky: 1 = extended, 0 = curled
    thumb: str | None = None,  # override thumb pose (default: open if extended else folded)
    scale: float = 0.15,  # palm length in normalized image units (0.06 = far, 0.2 = close)
    roll_deg: float = 0.0,  # in-plane rotation
    pitch_deg: float = 0.0,  # hand tilted towards (+) / away from (-) the camera
    left: bool = False,
    cx: float = 0.5,
    cy: float = 0.7,
    curl_deg: float = 85.0,  # flexion per joint of a curled finger
    relax_deg: float = 8.0,  # small natural flexion of an extended finger
) -> list[Landmark]:
    pts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0, 0.0)

    for i, name in enumerate(("index", "middle", "ring", "pinky"), start=1):
        (mx, my), spread, lengths = _FINGERS[name]
        bend = relax_deg if fingers[i] == "1" else curl_deg
        idx = _INDICES[name]
        pts[idx[0]] = (mx, my, 0.0)
        dx, dy = math.sin(math.radians(spread)), -math.cos(math.radians(spread))
        x, y, z = mx, my, 0.0
        theta = 0.0
        for seg, j in zip(lengths, idx[1:]):
            theta += bend
            # rotate the "up" direction towards the camera (-z) by theta
            c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
            x, y, z = x + seg * c * dx, y + seg * c * dy, z - seg * s
            pts[j] = (x, y, z)

    pose = thumb or ("open" if fingers[0] == "1" else "folded")
    for j, (tx, ty) in zip((1, 2, 3, 4), _THUMBS[pose]):
        pts[j] = (tx, ty, -0.05 if pose in ("folded", "tucked") and j >= 3 else 0.0)

    r = math.radians(roll_deg)
    pc, ps = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    out = []
    for x, y, z in pts:
        y, z = y * pc - z * ps, y * ps + z * pc
        if left:
            x = -x
        rx, ry = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
        out.append(Landmark(cx + rx * scale, cy + ry * scale, z * scale))
    return out
