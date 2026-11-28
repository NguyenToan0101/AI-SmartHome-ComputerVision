"""Chống giả mạo khuôn mặt (liveness) bằng camera độ sâu + hồng ngoại (Intel RealSense D455).

Một khuôn mặt chỉ được coi là NGƯỜI THẬT khi qua tất cả các kiểm tra sau:

1. Độ sâu đo được (>= ``min_valid_ratio`` điểm hợp lệ) và khoảng cách nằm trong
   [``min_distance``, ``max_distance``].
2. Kích thước thật: bề ngang khuôn mặt = w_px * khoảng cách / fx phải nằm trong
   [``min_face_width_m``, ``max_face_width_m``] -> loại ảnh trên điện thoại / ảnh thu nhỏ.
3. Không phẳng: khớp một mặt phẳng vào vùng mặt, độ lệch chuẩn phần dư (``relief``) phải
   >= ``min_relief_mm`` -> loại ảnh in, màn hình (kể cả khi nghiêng).
4. Mũi nhô ra: độ sâu của mũi so với trung bình 2 điểm má cùng hàng phải nhỏ hơn ít nhất
   ``min_nose_mm`` -> loại ảnh in bị uốn cong (cong đều thì mũi không nhô hơn má rõ rệt).
5. Hồng ngoại (nếu bật): phải tìm thấy khuôn mặt cùng cỡ, gần cùng vị trí trên ảnh IR.
   Màn hình điện thoại / laptop không phát hồng ngoại nên trên ảnh IR gần như trống.

Kết quả từng khung hình được bỏ phiếu qua ``LivenessVoter`` (cần ``min_live_votes`` trên
``window`` khung gần nhất) để một khung nhiễu không làm sai quyết định.

Giới hạn: mặt nạ 3D tốt (silicon, in 3D) vẫn có thể qua các kiểm tra hình học này.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .camera_source import Frame
from .engine import DetectedFace

MESSAGES = {
    "LIVE": "Người thật",
    "DISABLED": "Không kiểm tra chống giả mạo",
    "NO_DEPTH": "Không đo được độ sâu (đứng cách camera 0.4 - 1.2 m)",
    "TOO_CLOSE": "Quá gần camera, lùi ra một chút",
    "TOO_FAR": "Quá xa camera, lại gần hơn",
    "BAD_SIZE": "Kích thước khuôn mặt bất thường (ảnh / màn hình?)",
    "FLAT": "Khuôn mặt phẳng (ảnh in / màn hình?)",
    "NO_NOSE": "Khuôn mặt không khớp",
    "NO_IR_FACE": "Không thấy mặt trên camera hồng ngoại (màn hình?)",
}


@dataclass(frozen=True)
class LivenessConfig:
    mode: str = "auto"  # auto (bật khi camera có độ sâu) | on (bắt buộc) | off
    min_distance: float = 0.30
    max_distance: float = 1.20
    min_valid_ratio: float = 0.45
    min_face_width_m: float = 0.10
    max_face_width_m: float = 0.26
    min_relief_mm: float = 4.0
    min_nose_mm: float = 7.0
    use_ir: bool = True
    ir_detect_score: float = 0.60
    ir_max_offset: float = 1.0  # độ lệch tâm tối đa giữa mặt IR và mặt màu (tính theo bề ngang mặt)
    window: int = 8
    min_live_votes: int = 5

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "LivenessConfig":
        cfg = cfg or {}
        kwargs: dict[str, Any] = {}
        for name, default in cls.__dataclass_fields__.items():
            if name not in cfg or cfg[name] is None:
                continue
            value = cfg[name]
            base = type(default.default)
            if base is bool:
                kwargs[name] = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            elif base is str:
                kwargs[name] = str(value).lower()
            else:
                kwargs[name] = base(value)
        return cls(**kwargs)


@dataclass(frozen=True)
class LivenessResult:
    live: bool
    reason: str
    distance: float = 0.0  # m
    face_width_m: float = 0.0
    relief_mm: float = 0.0
    nose_mm: float = 0.0
    ir_face: bool | None = None  # None = không kiểm tra IR

    @property
    def message(self) -> str:
        return MESSAGES.get(self.reason, self.reason)

    def debug_text(self) -> str:
        ir = "-" if self.ir_face is None else ("ok" if self.ir_face else "KHÔNG")
        return (f"d={self.distance:.2f}m rộng={self.face_width_m * 100:.0f}cm "
                f"lồi={self.relief_mm:.1f}mm mũi={self.nose_mm:.1f}mm IR={ir}")


def _window_median(depth: np.ndarray, u: float, v: float, radius: int, lo: float, hi: float) -> float | None:
    h, w = depth.shape
    x0, x1 = max(0, int(u) - radius), min(w, int(u) + radius + 1)
    y0, y1 = max(0, int(v) - radius), min(h, int(v) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    patch = depth[y0:y1, x0:x1]
    vals = patch[(patch > lo) & (patch < hi)]
    return float(np.median(vals)) if vals.size >= 3 else None


def check_depth(
    depth: np.ndarray,
    box: tuple[int, int, int, int],
    landmarks: np.ndarray,
    fx: float,
    cfg: LivenessConfig,
) -> LivenessResult:
    """Kiểm tra 1-4 trên bản đồ độ sâu (mét, đã căn theo ảnh màu)."""
    h_img, w_img = depth.shape[:2]
    x, y, w, h = box
    # Lấy phần trong của khung mặt để tránh dính nền / tóc
    x0, x1 = max(0, int(x + 0.15 * w)), min(w_img, int(x + 0.85 * w))
    y0, y1 = max(0, int(y + 0.10 * h)), min(h_img, int(y + 0.90 * h))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return LivenessResult(False, "NO_DEPTH")
    patch = depth[y0:y1, x0:x1]
    valid = np.isfinite(patch) & (patch > 0.05)
    if valid.mean() < cfg.min_valid_ratio:
        return LivenessResult(False, "NO_DEPTH")

    dist = float(np.median(patch[valid]))
    width_m = float(w * dist / fx) if fx else 0.0
    base = dict(distance=dist, face_width_m=width_m)
    if dist < cfg.min_distance:
        return LivenessResult(False, "TOO_CLOSE", **base)
    if dist > cfg.max_distance:
        return LivenessResult(False, "TOO_FAR", **base)
    if fx and not (cfg.min_face_width_m <= width_m <= cfg.max_face_width_m):
        return LivenessResult(False, "BAD_SIZE", **base)

    # Bỏ điểm thuộc nền / vật khác (cách trung vị > 12 cm), rồi khớp mặt phẳng z = a*u + b*v + c
    inlier = valid & (np.abs(patch - dist) < 0.12)
    vs, us = np.nonzero(inlier)
    if us.size < 30:
        return LivenessResult(False, "NO_DEPTH", **base)
    step = max(1, us.size // 4000)
    us_f, vs_f = us[::step].astype(np.float64), vs[::step].astype(np.float64)
    zs = patch[vs[::step], us[::step]].astype(np.float64)
    A = np.column_stack([us_f, vs_f, np.ones_like(us_f)])
    coef, *_ = np.linalg.lstsq(A, zs, rcond=None)
    relief_mm = float(np.std(zs - A @ coef) * 1000.0)

    # Mũi so với má cùng hàng: chống ảnh nghiêng (tuyến tính) và ảnh uốn cong đều
    nose_u, nose_v = float(landmarks[2][0]), float(landmarks[2][1])
    radius = max(2, int(round(0.04 * w)))
    lo, hi = dist - 0.12, dist + 0.12
    z_nose = _window_median(depth, nose_u, nose_v, radius, lo, hi)
    z_left = _window_median(depth, nose_u - 0.22 * w, nose_v, radius, lo, hi)
    z_right = _window_median(depth, nose_u + 0.22 * w, nose_v, radius, lo, hi)
    nose_mm = 0.0
    cheeks = [z for z in (z_left, z_right) if z is not None]
    # Mặt quay nghiêng: má phía xa có thể lọt ra ngoài nền -> so với má còn lại.
    # (Ảnh nghiêng một phía vẫn bị chặn bởi kiểm tra "phẳng" ở trên.)
    if z_nose is not None and cheeks:
        nose_mm = float((sum(cheeks) / len(cheeks) - z_nose) * 1000.0)

    base.update(relief_mm=relief_mm, nose_mm=nose_mm)
    if relief_mm < cfg.min_relief_mm:
        return LivenessResult(False, "FLAT", **base)
    if nose_mm < cfg.min_nose_mm:
        return LivenessResult(False, "NO_NOSE", **base)
    return LivenessResult(True, "LIVE", **base)


def ir_face_matches(color_box: tuple[int, int, int, int], ir_faces: Sequence[DetectedFace],
                    cfg: LivenessConfig) -> bool:
    """Có khuôn mặt IR cùng cỡ (0.5x - 2x) và gần cùng vị trí với khuôn mặt trên ảnh màu?"""
    x, y, w, h = color_box
    cx, cy = x + w / 2.0, y + h / 2.0
    for face in ir_faces:
        if face.score < cfg.ir_detect_score:
            continue
        fx_, fy_, fw, fh = face.box
        ratio = fw / float(max(w, 1))
        if not 0.5 <= ratio <= 2.0:
            continue
        offset = np.hypot(fx_ + fw / 2.0 - cx, fy_ + fh / 2.0 - cy)
        if offset <= cfg.ir_max_offset * w:
            return True
    return False


class IrFaceDetector:
    """YuNet riêng cho ảnh hồng ngoại (ngưỡng thấp hơn, làm mịn chấm laser của emitter)."""

    def __init__(self, detector_model: Path, score_threshold: float = 0.6, scale: float = 0.5):
        self._det = cv2.FaceDetectorYN.create(str(detector_model), "", (320, 320), score_threshold, 0.3, 20)
        self._size: tuple[int, int] | None = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.scale = scale  # chạy ở nửa kích thước: nhanh ~4 lần, mặt ở 1.2 m vẫn đủ lớn

    def detect(self, ir: np.ndarray) -> list[DetectedFace]:
        """Khuôn mặt trên ảnh IR, toạ độ theo ảnh IR gốc (đã nhân lại tỉ lệ thu nhỏ)."""
        small = ir if self.scale >= 1.0 else cv2.resize(ir, None, fx=self.scale, fy=self.scale,
                                                        interpolation=cv2.INTER_AREA)
        # thu nhỏ đã làm mờ bớt chấm laser của emitter -> median nhỏ hơn
        gray = self._clahe.apply(cv2.medianBlur(small, 3 if self.scale < 1.0 else 5))
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        if self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, rows = self._det.detect(img)
        if rows is None:
            return []
        k = 1.0 / self.scale if self.scale < 1.0 else 1.0
        faces = []
        for r in rows:
            r = np.asarray(r, np.float32).copy()
            r[:14] *= k
            faces.append(DetectedFace(tuple(int(round(v)) for v in r[:4]), r[4:14].reshape(5, 2), float(r[14]), r))
        return faces


class LivenessChecker:
    def __init__(self, cfg: LivenessConfig, ir_detector: IrFaceDetector | None = None):
        self.cfg = cfg
        self.ir_detector = ir_detector if cfg.use_ir else None

    def ir_faces(self, frame: Frame) -> list[DetectedFace] | None:
        """Phát hiện mặt trên ảnh IR một lần cho cả khung hình (None = không kiểm tra IR)."""
        if self.ir_detector is None or frame.ir is None:
            return None
        return self.ir_detector.detect(frame.ir)

    def check(self, frame: Frame, face: DetectedFace, ir_faces: list[DetectedFace] | None) -> LivenessResult:
        if frame.depth is None:
            return LivenessResult(False, "NO_DEPTH")
        result = check_depth(frame.depth, face.box, face.landmarks, frame.fx or 0.0, self.cfg)
        if ir_faces is None:
            return result
        ir_ok = ir_face_matches(face.box, ir_faces, self.cfg)
        if result.live and not ir_ok:
            return LivenessResult(False, "NO_IR_FACE", result.distance, result.face_width_m,
                                  result.relief_mm, result.nose_mm, ir_face=False)
        return LivenessResult(result.live, result.reason, result.distance, result.face_width_m,
                              result.relief_mm, result.nose_mm, ir_face=ir_ok)


class LivenessVoter:
    """Bỏ phiếu nhiều khung hình theo từng người (profile id, hoặc 'unknown')."""

    def __init__(self, window: int = 8, min_live_votes: int = 5):
        self.window = max(1, window)
        self.min_live_votes = max(1, min(min_live_votes, self.window))
        self._votes: dict[str, deque[bool]] = {}

    def vote(self, key: str, live: bool) -> bool:
        votes = self._votes.setdefault(key, deque(maxlen=self.window))
        votes.append(bool(live))
        return sum(votes) >= self.min_live_votes

    def spoof_ratio(self, key: str) -> float:
        votes = self._votes.get(key)
        return 0.0 if not votes else 1.0 - sum(votes) / len(votes)

    def forget_except(self, keys: set[str]) -> None:
        for key in list(self._votes):
            if key not in keys:
                del self._votes[key]
