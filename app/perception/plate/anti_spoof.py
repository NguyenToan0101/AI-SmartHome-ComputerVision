"""Chống giả mạo biển số bằng camera độ sâu (Intel RealSense D455): kiểm tra MẶT PHẲNG.

Biển số thật cũng phẳng, nên không kiểm tra riêng biển mà so biển với VÙNG XUNG QUANH:

- Xe thật: quanh biển là đèn hậu, chắn bùn, bánh xe, ống xả... -> nhiều điểm lồi / lõm so với mặt biển.
- Ảnh in / ảnh trên điện thoại, màn hình: biển và "chiếc xe" trong ảnh nằm trên CÙNG một mặt phẳng.

Cách làm (độ sâu đã căn theo ảnh màu):
1. Lấy độ sâu phần trong của khung biển, khớp mặt phẳng. Với camera lỗ kim, 1/z là hàm TUYẾN TÍNH
   chính xác của toạ độ điểm ảnh (u, v) với mọi mặt phẳng (kể cả nghiêng) -> khớp 1/z = a*u + b*v + c.
2. Lấy vùng quanh biển (trên, trái, phải, dưới), chỉ giữ điểm có độ sâu gần biển (± ``depth_band_m``) để
   bỏ tường / nền ở xa.
3. Tỉ lệ điểm lệch khỏi mặt phẳng biển quá ``tolerance_mm`` phải >= ``min_offplane_ratio`` mới là xe thật.

Giới hạn (cần thêm kiểm tra kích thước thật - bước sau): điện thoại chỉ hiển thị riêng tấm biển, cầm tay
trước camera -> xung quanh là tay / người (không cùng mặt phẳng) nên có thể qua kiểm tra này.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .models import PlateBox

log = logging.getLogger("perception.garage.spoof")

MESSAGES = {
    "REAL": "Biển gắn trên vật 3D (xe thật)",
    "NO_DEPTH_CAMERA": "Camera không có độ sâu (cần RealSense)",
    "NO_DEPTH": "Phát hiện giả mạo",
    "NO_CONTEXT": "Không đủ độ sâu quanh biển số",
    "FLAT": "Biển và xung quanh cùng mặt phẳng (ảnh / màn hình?)",
}
SHORT = {"REAL": "3D", "NO_DEPTH_CAMERA": "không có độ sâu", "NO_DEPTH": "phát hiện giả mạo",
         "NO_CONTEXT": "thiếu độ sâu xung quanh", "FLAT": "GIẢ? phẳng"}


@dataclass(frozen=True)
class PlaneCheckConfig:
    tolerance_mm: float = 20.0  # điểm lệch khỏi mặt phẳng biển quá N mm = "không phẳng"
    min_offplane_ratio: float = 0.30  # tỉ lệ điểm xung quanh không phẳng tối thiểu để là xe thật
    depth_band_m: float = 0.60  # chỉ xét điểm xung quanh có độ sâu trong ± N m so với biển (bỏ nền xa)
    min_plate_valid: float = 0.30  # tỉ lệ điểm độ sâu hợp lệ tối thiểu trên biển
    min_context_ratio: float = 0.12  # tỉ lệ điểm hợp lệ (trong dải độ sâu) tối thiểu của vùng xung quanh
    margin_x: float = 0.75  # vùng xung quanh: mở rộng sang trái / phải N lần bề ngang biển
    margin_top: float = 1.5  # ... lên trên N lần chiều cao biển (đèn hậu, yên xe, cốp)
    margin_bottom: float = 0.5  # ... xuống dưới N lần chiều cao biển

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "PlaneCheckConfig":
        cfg = cfg or {}
        return cls(**{k: float(cfg[k]) for k in cls.__dataclass_fields__ if cfg.get(k) is not None})


@dataclass(frozen=True)
class PlaneResult:
    real: bool
    reason: str
    distance: float = 0.0  # m, khoảng cách tới biển
    offplane_ratio: float = 0.0  # tỉ lệ điểm xung quanh lệch khỏi mặt phẳng biển
    context_ratio: float = 0.0  # tỉ lệ điểm xung quanh có độ sâu hợp lệ

    @property
    def message(self) -> str:
        return MESSAGES.get(self.reason, self.reason)

    @property
    def short(self) -> str:
        return SHORT.get(self.reason, self.reason)


def check_plate_plane(depth: np.ndarray, box: PlateBox, cfg: PlaneCheckConfig) -> PlaneResult:
    """depth: mét (float, 0 = không đo được), cùng kích thước và căn theo ảnh màu."""
    h_img, w_img = depth.shape[:2]
    w, h = box.width, box.height
    # 1. mặt phẳng của biển (phần trong, tránh viền / ốc vít)
    px0, px1 = max(0, int(box.x1 + 0.1 * w)), min(w_img, int(box.x2 - 0.1 * w))
    py0, py1 = max(0, int(box.y1 + 0.1 * h)), min(h_img, int(box.y2 - 0.1 * h))
    if px1 - px0 < 4 or py1 - py0 < 4:
        return PlaneResult(False, "NO_DEPTH")
    plate = depth[py0:py1, px0:px1]
    valid = np.isfinite(plate) & (plate > 0.1)
    if valid.mean() < cfg.min_plate_valid:
        return PlaneResult(False, "NO_DEPTH")
    dist = float(np.median(plate[valid]))
    inl = valid & (np.abs(plate - dist) < 0.05)
    vs, us = np.nonzero(inl)
    if us.size < 12:
        return PlaneResult(False, "NO_DEPTH", dist)
    step = max(1, us.size // 3000)
    u = us[::step].astype(np.float64) + px0
    v = vs[::step].astype(np.float64) + py0
    inv_z = 1.0 / plate[vs[::step], us[::step]].astype(np.float64)
    A = np.column_stack([u, v, np.ones_like(u)])
    coef, *_ = np.linalg.lstsq(A, inv_z, rcond=None)

    # 2. vùng xung quanh biển (bỏ chính tấm biển, mở rộng thêm 8% cho chắc)
    rx0, rx1 = max(0, int(box.x1 - cfg.margin_x * w)), min(w_img, int(box.x2 + cfg.margin_x * w))
    ry0, ry1 = max(0, int(box.y1 - cfg.margin_top * h)), min(h_img, int(box.y2 + cfg.margin_bottom * h))
    ring = depth[ry0:ry1:2, rx0:rx1:2]  # lấy mẫu cách 1 điểm: đủ chính xác, nhanh gấp 4
    gv, gu = np.mgrid[ry0:ry1:2, rx0:rx1:2]
    ex, ey = 0.08 * w, 0.08 * h
    outside = ~((gu >= box.x1 - ex) & (gu <= box.x2 + ex) & (gv >= box.y1 - ey) & (gv <= box.y2 + ey))
    total = int(outside.sum())
    if total == 0:
        return PlaneResult(False, "NO_CONTEXT", dist)
    near = outside & np.isfinite(ring) & (ring > 0.1) & (np.abs(ring - dist) < cfg.depth_band_m)
    context_ratio = float(near.sum()) / total
    if context_ratio < cfg.min_context_ratio:
        return PlaneResult(False, "NO_CONTEXT", dist, context_ratio=context_ratio)

    # 3. độ lệch của điểm xung quanh so với mặt phẳng biển (đổi lại ra mét)
    pred_inv = coef[0] * gu[near] + coef[1] * gv[near] + coef[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pred_z = np.where(pred_inv > 1e-6, 1.0 / pred_inv, np.inf)
    resid = np.abs(ring[near] - pred_z)
    offplane = float(np.mean(resid > cfg.tolerance_mm / 1000.0))
    real = offplane >= cfg.min_offplane_ratio
    return PlaneResult(real, "REAL" if real else "FLAT", dist, offplane, context_ratio)


class AntiSpoofSwitch:
    """Nút bật / tắt chống giả mạo, lưu ở data/garage/settings.json -> cửa sổ trung tâm và cửa sổ camera
    (phím A) luôn khớp nhau. Chưa có file -> dùng giá trị mặc định trong config.yaml."""

    KEY = "anti_spoof"

    def __init__(self, path: Path, default: bool = True):
        self.path = Path(path)
        self.default = default
        self._enabled = default
        self._mtime = -1.0
        self.reload()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def reload(self) -> bool:
        """Đọc lại file nếu đã đổi. True nếu trạng thái thay đổi."""
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            changed = self._enabled != self.default
            self._enabled, self._mtime = self.default, -1.0
            return changed
        if mtime == self._mtime:
            return False
        self._mtime = mtime
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError) as exc:
            log.warning("Không đọc được %s: %s", self.path, exc)
            return False
        new = bool(data.get(self.KEY, self.default))
        changed, self._enabled = new != self._enabled, new
        return changed

    def set(self, enabled: bool) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError):
            data = {}
        data[self.KEY] = bool(enabled)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self._enabled = bool(enabled)
        self._mtime = self.path.stat().st_mtime
