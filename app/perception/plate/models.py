"""Hai model ONNX của nhận diện biển số, chạy bằng onnxruntime (CPU, không cần GPU / torch).

- ``PlateDetector``: YOLOv9-tiny 384x384 (open-image-models, MIT) đã gồm NMS ("end2end").
  Đầu vào 1x3x384x384 RGB float 0-1 (letterbox), đầu ra (N, 7) = [batch, x1, y1, x2, y2, lớp, điểm].
- ``PlateOCR``: CCT-S v2 "global" (fast-plate-ocr, MIT) đọc biển số ~65 nước, CÓ Việt Nam, kể cả biển 2 dòng.
  Đầu vào Nx64x128x3 RGB uint8, đầu ra ``plate`` (N, 10 ô, 37 ký tự) + ``region`` (N, 66 nước).

Không dùng gói pip ``fast-alpr`` vì nó kéo theo ``opencv-python-headless`` (đè lên OpenCV hiện có và làm
hỏng cửa sổ camera); phần tiền xử lý / giải mã được viết lại theo đúng mã nguồn của hai thư viện.
Tải model: python scripts/download_models.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def _session(model_path: Path):
    import onnxruntime as ort

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Thiếu model biển số: {model_path} -> chạy: python scripts/download_models.py")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


# ====================================================================== phát hiện biển số

@dataclass(frozen=True)
class PlateBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def letterbox(img: np.ndarray, size: int, color: tuple[int, int, int] = (114, 114, 114)
              ) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Thu phóng giữ tỉ lệ + viền xám thành size x size (giống preprocess của YOLOv9)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    if (w, h) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def parse_detections(pred: np.ndarray, ratio: float, pad: tuple[float, float], conf: float,
                     frame_shape: tuple[int, ...]) -> list[PlateBox]:
    """(N, 7) [batch, x1, y1, x2, y2, lớp, điểm] trên ảnh letterbox -> hộp trên ảnh gốc, điểm giảm dần."""
    h, w = frame_shape[:2]
    boxes = []
    for row in np.asarray(pred, dtype=np.float32).reshape(-1, 7):
        score = float(row[6])
        if score < conf:
            continue
        x1 = int(np.clip((row[1] - pad[0]) / ratio, 0, w - 1))
        y1 = int(np.clip((row[2] - pad[1]) / ratio, 0, h - 1))
        x2 = int(np.clip((row[3] - pad[0]) / ratio, 0, w - 1))
        y2 = int(np.clip((row[4] - pad[1]) / ratio, 0, h - 1))
        if x2 > x1 and y2 > y1:
            boxes.append(PlateBox(x1, y1, x2, y2, score))
    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes


class PlateDetector:
    def __init__(self, model_path: Path, conf: float = 0.4):
        self._sess = _session(model_path)
        inp = self._sess.get_inputs()[0]
        self._input = inp.name
        self._output = self._sess.get_outputs()[0].name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 384
        self.conf = conf

    def detect(self, frame_bgr: np.ndarray) -> list[PlateBox]:
        img, ratio, pad = letterbox(frame_bgr, self.size)
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
        pred = self._sess.run([self._output], {self._input: x})[0]
        return parse_detections(pred, ratio, pad, self.conf, frame_bgr.shape)


# ====================================================================== đọc ký tự

@dataclass(frozen=True)
class OcrConfig:
    max_plate_slots: int = 10
    alphabet: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
    pad_char: str = "_"
    img_height: int = 64
    img_width: int = 128
    image_color_mode: str = "rgb"
    plate_regions: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_yaml(cls, path: Path) -> "OcrConfig":
        with open(path, encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}
        return cls(
            max_plate_slots=int(data.get("max_plate_slots", 10)),
            alphabet=str(data.get("alphabet", cls.alphabet)),
            pad_char=str(data.get("pad_char", "_")),
            img_height=int(data.get("img_height", 64)),
            img_width=int(data.get("img_width", 128)),
            image_color_mode=str(data.get("image_color_mode", "rgb")),
            plate_regions=tuple(data.get("plate_regions") or ()),
        )


@dataclass(frozen=True)
class PlateReading:
    text: str  # đã bỏ ký tự đệm
    char_probs: tuple[float, ...]
    region: str | None = None
    region_prob: float = 0.0

    @property
    def min_conf(self) -> float:
        return min(self.char_probs) if self.char_probs else 0.0

    @property
    def mean_conf(self) -> float:
        return float(np.mean(self.char_probs)) if self.char_probs else 0.0


def decode(plate_out: np.ndarray, cfg: OcrConfig, region_out: np.ndarray | None = None) -> list[PlateReading]:
    """Đầu ra model (N, ô, ký tự) đã softmax -> chuỗi + độ tin cậy từng ký tự (bỏ ký tự đệm cuối)."""
    probs = np.asarray(plate_out, dtype=np.float32).reshape(-1, cfg.max_plate_slots, len(cfg.alphabet))
    idx = probs.argmax(axis=-1)
    best = probs.max(axis=-1)
    readings = []
    for n in range(probs.shape[0]):
        chars = [cfg.alphabet[i] for i in idx[n]]
        confs = [float(p) for p in best[n]]
        while chars and chars[-1] == cfg.pad_char:
            chars.pop()
            confs.pop()
        text = "".join(c for c in chars if c != cfg.pad_char)
        confs = [p for c, p in zip(chars, confs) if c != cfg.pad_char]
        region, region_prob = None, 0.0
        if region_out is not None and cfg.plate_regions:
            r = np.asarray(region_out, dtype=np.float32).reshape(probs.shape[0], -1)[n]
            k = int(r.argmax())
            if k < len(cfg.plate_regions):
                region, region_prob = cfg.plate_regions[k], float(r[k])
        readings.append(PlateReading(text, tuple(confs), region, region_prob))
    return readings


class PlateOCR:
    def __init__(self, model_path: Path, config_path: Path):
        self.cfg = OcrConfig.from_yaml(config_path)
        self._sess = _session(model_path)
        self._input = self._sess.get_inputs()[0].name
        names = [o.name for o in self._sess.get_outputs()]
        self._plate = "plate" if "plate" in names else names[0]
        self._region = "region" if "region" in names else None

    def _prepare(self, crop_bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB) if self.cfg.image_color_mode == "rgb" \
            else cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)[:, :, None]
        # crop nhỏ (biển ở xa) -> phóng to bằng INTER_CUBIC cho nét chữ rõ hơn;
        # crop lớn (camera 4K) -> thu nhỏ bằng INTER_AREA để chữ không bị răng cưa
        upscale = img.shape[1] < self.cfg.img_width or img.shape[0] < self.cfg.img_height
        img = cv2.resize(img, (self.cfg.img_width, self.cfg.img_height),
                         interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA)
        if img.ndim == 2:
            img = img[:, :, None]
        return img.astype(np.uint8)

    def read(self, crops_bgr: list[np.ndarray]) -> list[PlateReading]:
        if not crops_bgr:
            return []
        x = np.stack([self._prepare(c) for c in crops_bgr])
        outputs = [self._plate] + ([self._region] if self._region else [])
        res = self._sess.run(outputs, {self._input: x})
        return decode(res[0], self.cfg, res[1] if len(res) > 1 else None)
