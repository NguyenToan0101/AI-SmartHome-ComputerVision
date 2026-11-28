"""Đánh giá phát hiện biển số (YOLOv9-t 384) trên ảnh có hộp biển số (Roboflow, gồm ảnh xe máy / ô tô VN).

    python scripts/eval/eval_plate_detection.py

mAP theo chuẩn COCO (pycocotools) + Precision / Recall / F1 tại ngưỡng detect_conf của garage.
Kết quả: Dataset/results/plate_detection/
"""

from __future__ import annotations

import contextlib
import io
import json
import time

import cv2
import numpy as np

from common import (DATASET_ROOT, PROJECT_ROOT, SERIES, TEXT_2, load_config, out_dir, plt, save_fig, save_json)
from app.perception.plate.garage import GarageConfig
from app.perception.plate.models import PlateDetector

DATA = DATASET_ROOT / "plate_detection"


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cfg = GarageConfig.from_dict((load_config().get("home") or {}).get("garage"))
    det = PlateDetector(PROJECT_ROOT / "models/plate_detector_yolov9t_384.onnx", conf=0.01)

    # gộp test + valid thành 1 bộ COCO
    images, anns, ann_id = [], [], 1
    for split in ("test", "valid"):
        d = json.load(open(DATA / split / "_annotations.coco.json", encoding="utf-8"))
        offset = len(images)
        for im in d["images"]:
            images.append({**im, "id": im["id"] + offset, "file_name": f"{split}/{im['file_name']}"})
        for a in d["annotations"]:
            anns.append({**a, "id": ann_id, "image_id": a["image_id"] + offset, "category_id": 1}); ann_id += 1
    gt_json = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "license_plate"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(); coco.dataset = gt_json; coco.createIndex()

    preds, per_image, ms = [], {}, []
    for k, im in enumerate(images):
        frame = cv2.imread(str(DATA / im["file_name"]))
        t0 = time.perf_counter()
        boxes = det.detect(frame)
        ms.append((time.perf_counter() - t0) * 1000)
        per_image[im["id"]] = [(b.x1, b.y1, b.x2, b.y2, b.score) for b in boxes]
        for b in boxes:
            preds.append({"image_id": im["id"], "category_id": 1, "score": float(b.score),
                          "bbox": [float(b.x1), float(b.y1), float(b.width), float(b.height)]})
        if (k + 1) % 300 == 0:
            print(f"  {k + 1}/{len(images)}")

    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(preds) if preds else COCO()
        ev = COCOeval(coco, dt, "bbox"); ev.evaluate(); ev.accumulate()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.summarize()
    stats = ev.stats

    # P / R / F1 theo ngưỡng (IoU 0.5, ghép tham lam theo điểm)
    gts = {im["id"]: [] for im in images}
    for a in anns:
        x, y, w, h = a["bbox"]; gts[a["image_id"]].append((x, y, x + w, y + h))
    n_gt = len(anns)

    def prf(conf: float, iou_t: float = 0.5) -> dict[str, float]:
        tp = fp = 0
        for iid, ps in per_image.items():
            used = set()
            for p in sorted((p for p in ps if p[4] >= conf), key=lambda p: -p[4]):
                best, bj = 0.0, -1
                for j, g in enumerate(gts[iid]):
                    if j not in used and (v := iou(p, g)) > best:
                        best, bj = v, j
                if best >= iou_t:
                    tp += 1; used.add(bj)
                else:
                    fp += 1
        p = tp / max(1, tp + fp); r = tp / max(1, n_gt)
        return {"conf": conf, "precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r), "TP": tp, "FP": fp,
                "FN": n_gt - tp}

    ts = np.round(np.arange(0.05, 0.96, 0.05), 2)
    curve = [prf(float(t)) for t in ts]
    best = max(curve, key=lambda c: c["f1"])
    vn = [im for im in images if im["file_name"].split("/")[1].startswith(("xemay", "xe"))]
    metrics = {
        "dataset": "keremberke/license-plate-object-detection (Roboflow) test + valid",
        "num_images": len(images), "num_plates": n_gt, "num_vn_motorbike_images": len(vn),
        "mAP@0.5:0.95": float(stats[0]), "mAP@0.5": float(stats[1]), "mAP@0.75": float(stats[2]),
        "AP_small": float(stats[3]), "AP_medium": float(stats[4]), "AP_large": float(stats[5]),
        "AR@100": float(stats[8]),
        "at_garage_detect_conf": prf(cfg.detect_conf), "best_f1": best,
        "latency_ms_mean": float(np.mean(ms)),
        "coco_summary": buf.getvalue(),
    }
    out = out_dir("plate_detection")
    save_json(out / "metrics.json", metrics)

    # --- Biểu đồ 1: P / R / F1 theo ngưỡng
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ts, [c["precision"] for c in curve], color=SERIES[0], label="Precision")
    ax.plot(ts, [c["recall"] for c in curve], color=SERIES[1], label="Recall")
    ax.plot(ts, [c["f1"] for c in curve], color=SERIES[2], label="F1")
    ax.axvline(cfg.detect_conf, color=TEXT_2, linestyle="--", linewidth=1)
    ax.annotate(f"detect_conf = {cfg.detect_conf}", (cfg.detect_conf, 0.05), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=TEXT_2)
    ax.set_ylim(0, 1.02); ax.set_xlabel("Ngưỡng tin cậy"); ax.set_ylabel("Tỉ lệ")
    ax.set_title("Plate detection - Precision / Recall / F1 (IoU ≥ 0.5)"); ax.legend(loc="lower left")
    save_fig(fig, out / "prf_vs_conf.png")

    # --- Biểu đồ 2: đường Precision-Recall (IoU 0.5) từ COCOeval
    pr = ev.eval["precision"][0, :, 0, 0, 2]  # IoU=0.5, mọi recall, lớp 0, area all, maxDet 100
    rec = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec[pr > -1], pr[pr > -1], color=SERIES[0], label=f"YOLOv9-t (AP50 = {metrics['mAP@0.5']:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Plate detection - đường Precision-Recall"); ax.legend(loc="lower left")
    save_fig(fig, out / "pr_curve.png")

    print(f"mAP50 {metrics['mAP@0.5']:.4f}, mAP50-95 {metrics['mAP@0.5:0.95']:.4f}, "
          f"@conf {cfg.detect_conf}: {metrics['at_garage_detect_conf']}")


if __name__ == "__main__":
    main()
