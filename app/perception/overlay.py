"""Vẽ chữ tiếng Việt có dấu lên khung hình OpenCV (Pillow + font hệ thống), dùng chung cho mọi camera."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .face.recognizer import _ascii
from .face.recognizer import _put_text as _cv_put_text

# Font Hershey của OpenCV không có dấu tiếng Việt -> vẽ bằng Pillow với font hệ thống
_FONT_FILES = (
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
)


@lru_cache(maxsize=16)
def _font(size: int):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for path in _FONT_FILES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None


@lru_cache(maxsize=512)
def _sprite(text: str, size: int, color: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Chữ đã vẽ sẵn (màu BGR + độ trong suốt) và độ lệch so với điểm chân chữ. Vẽ 1 lần, dùng lại
    cho mọi khung hình: dòng chữ đứng yên (tiêu đề, hướng dẫn) gần như không tốn thời gian."""
    font = _font(size)
    if font is None:
        return None
    from PIL import Image, ImageDraw

    stroke = 2
    left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=stroke)
    w, h = right - left + 1, bottom - top + 1
    if w <= 0 or h <= 0:
        return None
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # Ảnh đích là BGR: vẽ thẳng màu BGR, kênh màu vẫn khớp vì không đổi sang RGB
    ImageDraw.Draw(canvas).text((-left, -top), text, font=font, fill=(*color, 255), anchor="ls",
                                stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    rgba = np.asarray(canvas)
    return rgba[:, :, :3].astype(np.float32), rgba[:, :, 3:].astype(np.float32) / 255.0, left, top


def put_text(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int],
             scale: float = 0.6) -> None:
    """Như cv2.putText (org = điểm đầu đường chân chữ) nhưng có dấu tiếng Việt, viền đen cho dễ đọc."""
    sprite = _sprite(text, max(10, int(round(scale * 32))), tuple(int(c) for c in color)) if text else None
    if sprite is None:  # không có Pillow / font: chữ không dấu
        if text:
            _cv_put_text(img, _ascii(text), org, color, scale)
        return
    rgb, alpha, left, top = sprite
    x0, y0 = int(org[0]) + left, int(org[1]) + top
    h, w = img.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)  # phần chữ bị cắt ở mép ảnh
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x0 + rgb.shape[1]), min(h, y0 + rgb.shape[0])
    if x0c >= x1c or y0c >= y1c:
        return
    rgb = rgb[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    alpha = alpha[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    region = img[y0c:y1c, x0c:x1c].astype(np.float32)
    img[y0c:y1c, x0c:x1c] = (region + (rgb - region) * alpha).astype(np.uint8)
