"""Nhận diện biển số (Garage): biển số Việt Nam, giải mã model, bỏ phiếu, danh sách được phép.
Phần cuối chạy model ONNX thật trên ảnh biển số vẽ giả lập (bỏ qua nếu chưa tải model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import PROJECT_ROOT
from app.perception.plate import vn_plate
from app.perception.plate.garage import (
    GarageConfig,
    PlateVoter,
    PlateWhitelist,
    accept_reading,
    append_event,
)
from app.perception.plate.models import OcrConfig, PlateReading, decode, letterbox, parse_detections

# ---------------------------------------------------------------- biển số Việt Nam


@pytest.mark.parametrize("raw, norm, valid, shown", [
    ("30A-123.45", "30A12345", True, "30A-123.45"),
    ("51g 1234", "51G1234", True, "51G-1234"),
    ("29-B1 123.45", "29B112345", True, "29B1-123.45"),
    ("30LD-123.45", "30LD12345", True, "30LD-123.45"),
    ("ABC", "ABC", False, "ABC"),
    ("3OA12345", "3OA12345", False, "3OA12345"),
])
def test_normalize_validate_display(raw, norm, valid, shown):
    assert vn_plate.normalize(raw) == norm
    assert vn_plate.is_valid(norm) is valid
    assert vn_plate.display(norm) == shown


def test_fix_common_ocr_confusions_by_position():
    assert vn_plate.canonical("3OA12345") == "30A12345"  # O -> 0 ở phần mã tỉnh
    assert vn_plate.canonical("308I2345") == "30B12345"  # 8 -> B ở seri, I -> 1 ở phần số
    assert vn_plate.canonical("51G1Z3S") == "51G1235"
    assert vn_plate.canonical("HELLO") == "HELLO"  # không thành biển hợp lệ -> giữ nguyên


def test_edit_distance():
    assert vn_plate.edit_distance("30A12345", "30A12345") == 0
    assert vn_plate.edit_distance("30A12345", "30A12346") == 1
    assert vn_plate.edit_distance("30A1234", "30A12345") == 1


# ---------------------------------------------------------------- model: tiền / hậu xử lý

def test_letterbox_and_parse_detections_map_back_to_frame():
    frame = np.zeros((480, 848, 3), np.uint8)
    img, ratio, pad = letterbox(frame, 384)
    assert img.shape == (384, 384, 3)
    # hộp [100, 200] x [150, 230] trên ảnh gốc -> toạ độ letterbox
    x1, y1, x2, y2 = (np.array([100, 200, 150, 230]) * ratio + np.array([pad[0], pad[1], pad[0], pad[1]]))
    pred = np.array([[0, x1, y1, x2, y2, 0, 0.9], [0, 10, 10, 20, 20, 0, 0.1]], np.float32)
    boxes = parse_detections(pred, ratio, pad, 0.4, frame.shape)
    assert len(boxes) == 1
    b = boxes[0]
    assert abs(b.x1 - 100) <= 1 and abs(b.y1 - 200) <= 1 and abs(b.x2 - 150) <= 1 and abs(b.y2 - 230) <= 1


def test_decode_strips_padding_and_reports_confidence():
    cfg = OcrConfig(plate_regions=("Vietnam", "Unknown"))
    text = "30A12345"
    out = np.full((1, cfg.max_plate_slots, len(cfg.alphabet)), 0.001, np.float32)
    for i in range(cfg.max_plate_slots):
        ch = text[i] if i < len(text) else cfg.pad_char
        out[0, i, cfg.alphabet.index(ch)] = 0.95
    region = np.array([[0.9, 0.1]], np.float32)
    reading = decode(out, cfg, region)[0]
    assert reading.text == "30A12345"
    assert len(reading.char_probs) == 8 and reading.min_conf == pytest.approx(0.95)
    assert reading.region == "Vietnam"


# ---------------------------------------------------------------- bỏ phiếu + danh sách

def test_accept_reading_needs_confidence_and_vn_format():
    cfg = GarageConfig(min_char_conf=0.6)
    assert accept_reading(PlateReading("30A12345", (0.9,) * 8), cfg) == "30A12345"
    assert accept_reading(PlateReading("3OA12345", (0.9,) * 8), cfg) == "30A12345"
    assert accept_reading(PlateReading("30A12345", (0.9,) * 7 + (0.3,)), cfg) is None  # 1 ký tự mờ
    assert accept_reading(PlateReading("HELLO1", (0.9,) * 6), cfg) is None
    assert accept_reading(PlateReading("HELLO1", (0.9,) * 6), GarageConfig(require_vn_format=False)) == "HELLO1"


def test_voter_needs_several_frames_and_respects_cooldown():
    voter = PlateVoter(window=6, min_votes=3, cooldown_seconds=60)
    assert voter.update(["30A12345"], 0.0) == []
    assert voter.update([], 0.1) == []
    assert voter.update(["30A12345"], 0.2) == []
    assert voter.update(["30A12345", "51G1234"], 0.3) == ["30A12345"]  # lần thứ 3
    assert voter.update(["30A12345"], 0.4) == []  # đã mở, đang chờ
    for t in range(6):
        voter.update(["30A12345"], 61.0 + t * 0.1)
    assert voter.votes("30A12345") == 6


def test_single_misread_never_opens():
    voter = PlateVoter(window=10, min_votes=4)
    events = [voter.update(["30A12346"] if i == 3 else ["30A12345"], i * 0.1) for i in range(10)]
    assert ["30A12346"] not in events


def test_whitelist_persist_match_and_reload(tmp_path):
    path = tmp_path / "plates.json"
    wl = PlateWhitelist(path)
    wl.add("30A-123.45", "Bố")
    with pytest.raises(ValueError):
        wl.add("xyz")
    assert json.loads(path.read_text(encoding="utf-8"))["plates"][0] == {"plate": "30A12345", "owner": "Bố", "note": ""}
    other = PlateWhitelist(path)  # tiến trình camera đọc lại file
    assert other.match("30a12345").owner == "Bố"
    assert other.match("30A12346") is None
    assert other.match("30A12346", max_edit_distance=1).owner == "Bố"
    wl.remove("30A12345")
    assert other.reload() and len(other) == 0


def test_events_are_appended_as_json_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    append_event(path, {"plate": "30A12345", "allowed": True})
    append_event(path, {"plate": "51G1234", "allowed": False})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["plate"] for x in lines] == ["30A12345", "51G1234"]


def test_garage_config_from_yaml_dict():
    cfg = GarageConfig.from_dict({"min_votes": "5", "roi": [0, 0.5, 1, 0.5], "tile_fallback": "false"})
    assert cfg.min_votes == 5 and cfg.roi == (0.0, 0.5, 1.0, 0.5) and cfg.tile_fallback is False


# ---------------------------------------------------------------- model thật (nếu đã tải)

MODELS = [PROJECT_ROOT / "models" / n for n in
          ("plate_detector_yolov9t_384.onnx", "plate_ocr_cct_s_v2_global.onnx", "plate_ocr_cct_s_v2_global.yaml")]


def _render_plate(lines: list[str], size: tuple[int, int]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    font_path = Path("C:/Windows/Fonts/arialbd.ttf")
    if not font_path.exists():
        pytest.skip("không có font Arial Bold")
    font = ImageFont.truetype(str(font_path), 64)
    im = Image.new("RGB", size, (245, 245, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([3, 3, size[0] - 4, size[1] - 4], outline=(0, 0, 0), width=5)
    for i, t in enumerate(lines):
        d.text((size[0] / 2, size[1] * (i + 0.5) / len(lines)), t, font=font, fill=(10, 10, 10), anchor="mm")
    return np.array(im)[:, :, ::-1].copy()


@pytest.mark.skipif(not all(p.exists() for p in MODELS), reason="chưa tải model biển số")
@pytest.mark.parametrize("lines, size, expected", [
    (["30A-123.45"], (470, 110), "30A12345"),  # ô tô 1 dòng
    (["29-B1", "123.45"], (280, 200), "29B112345"),  # xe máy 2 dòng
    (["51G", "678.90"], (280, 200), "51G67890"),  # ô tô biển vuông
])
def test_real_models_read_vietnamese_plates(lines, size, expected):
    import cv2

    from app.perception.plate.models import PlateDetector, PlateOCR

    plate = _render_plate(lines, size)
    ocr = PlateOCR(MODELS[1], MODELS[2])
    reading = ocr.read([plate])[0]
    assert vn_plate.canonical(reading.text) == expected
    assert reading.min_conf > 0.6
    if len(lines) == 1:  # phát hiện biển số trong cảnh
        scene = np.full((480, 848, 3), 90, np.uint8)
        small = cv2.resize(plate, (282, 66))
        scene[300:366, 283:565] = small
        boxes = PlateDetector(MODELS[0], 0.4).detect(scene)
        assert boxes and boxes[0].x1 < 300 < 550 < boxes[0].x2
