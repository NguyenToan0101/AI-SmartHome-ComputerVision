"""Download the MediaPipe Gesture / Pose bundles and the OpenCV Face AI models (YuNet + SFace) into models/."""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS = {
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/latest/gesture_recognizer.task"
    ),
    "pose_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    # Face AI (OpenCV Zoo): YuNet face detector (~0.2 MB) + SFace face recognizer (~37 MB)
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx"
    ),
    # Nhận diện biển số (Garage): YOLOv9-tiny phát hiện biển số (open-image-models, MIT) +
    # OCR đọc ký tự đa quốc gia có Việt Nam, kể cả biển 2 dòng (fast-plate-ocr, MIT)
    "plate_detector_yolov9t_384.onnx": (
        "https://github.com/ankandrew/open-image-models/releases/download/assets/"
        "yolo-v9-t-384-license-plates-end2end.onnx"
    ),
    "plate_ocr_cct_s_v2_global.onnx": (
        "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global.onnx"
    ),
    # Camera TV: nhận diện TV trong khung hình (RF-DETR nano 384, COCO, Apache-2.0, ~120 MB)
    "tv_detector_rfdetr_nano_384.onnx": (
        "https://github.com/ankandrew/open-image-models/releases/download/assets/rf-detr-nano-384-coco.onnx"
    ),
    "plate_ocr_cct_s_v2_global.yaml": (
        "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global_plate_config.yaml"
    ),
}

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        dest = MODELS_DIR / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already present: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"Downloading {url}\n -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"Done ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
