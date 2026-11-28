"""Đánh giá RF-DETR nano 384 (Camera TV + góc học) trên COCO val2017 cho các lớp app dùng:
người, TV, laptop, chuột, bàn phím, sách.

    python scripts/eval/eval_objects_coco.py [--limit 5000]

- mAP từng lớp theo chuẩn COCO (pycocotools)
- Precision / Recall / F1 ở đúng ngưỡng trong config (home.tv, home.study)
- Mức ảnh: "có người trong khung hình" (lọc người cao >= person_min_height như app), "có TV", "có sách"
Kết quả: Dataset/results/objects_coco/
"""

from __future__ import annotations

import argparse
import contextlib
import io
import time

import cv2
import numpy as np

from common import (DATASET_ROOT, PROJECT_ROOT, SERIES, TEXT, TEXT_2, bar_labels, load_config, out_dir, plt,
                    save_fig, save_json)
from app.tv.scene import TV_DETECTOR_MODEL, TvDetector, decode_tv

ROOT = DATASET_ROOT / "objects_coco"
CLASSES = {1: "person", 72: "tv", 73: "laptop", 74: "mouse", 76: "keyboard", 84: "book"}
VI = {"person": "Người", "tv": "TV / màn hình", "laptop": "Laptop", "mouse": "Chuột", "keyboard": "Bàn phím",
      "book": "Sách vở"}


def main() -> None:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    home = load_config().get("home") or {}
    tv, study = home.get("tv") or {}, home.get("study") or {}
    thr = {1: float(tv.get("person_detect_conf", 0.5)), 72: float(tv.get("tv_detect_conf", 0.45)),
           73: float(tv.get("computer_detect_conf", 0.45)), 74: float(tv.get("keyboard_detect_conf", 0.35)),
           76: float(tv.get("keyboard_detect_conf", 0.35)), 84: float(study.get("book_detect_conf", 0.35))}
    person_min_h = float(tv.get("person_min_height", 0.12))

    det = TvDetector(PROJECT_ROOT / TV_DETECTOR_MODEL)
    so = ort.SessionOptions(); so.log_severity_level = 3  # eval chạy được nhiều luồng hơn app
    det._sess = ort.InferenceSession(str(PROJECT_ROOT / TV_DETECTOR_MODEL), sess_options=so,
                                     providers=["CPUExecutionProvider"])

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations" / "instances_val2017.json"))
    img_ids = sorted(coco.getImgIds())
    if args.limit:
        img_ids = img_ids[: args.limit]

    preds, per_image, ms = [], {}, []
    for k, iid in enumerate(img_ids):
        info = coco.loadImgs(iid)[0]
        frame = cv2.imread(str(ROOT / "val2017" / info["file_name"]))
        t0 = time.perf_counter()
        boxes, logits = det._infer(frame)
        ms.append((time.perf_counter() - t0) * 1000)
        per_image[iid] = {}
        for cid in CLASSES:
            dets = decode_tv(boxes, logits, frame.shape[:2], 0.05, cid)  # đúng hàm giải mã của app
            per_image[iid][cid] = dets
            for d in dets:
                preds.append({"image_id": iid, "category_id": cid, "score": d.score,
                              "bbox": [d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1]})
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(img_ids)}  ({np.mean(ms):.0f} ms/ảnh)")

    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(preds)
    ap_cls = {}
    for cid, name in CLASSES.items():
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(coco, dt, "bbox"); ev.params.imgIds = img_ids; ev.params.catIds = [cid]
            ev.evaluate(); ev.accumulate(); ev.summarize()
        pr = ev.eval["precision"][0, :, 0, 0, 2]
        ap_cls[name] = {"AP50_95": float(ev.stats[0]), "AP50": float(ev.stats[1]), "AR100": float(ev.stats[8]),
                        "pr_curve": pr.tolist()}

    # P / R / F1 ở ngưỡng của app (IoU 0.5, bỏ qua GT iscrowd)
    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0

    at_thr, presence = {}, {}
    for cid, name in CLASSES.items():
        tp = fp = n_gt = 0
        img_tp = img_fp = img_fn = img_tn = 0
        for iid in img_ids:
            info = coco.loadImgs(iid)[0]; H = info["height"]
            anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, catIds=[cid], iscrowd=None))
            g = [(a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3])
                 for a in anns if not a.get("iscrowd")]
            crowd = [(a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3])
                     for a in anns if a.get("iscrowd")]
            n_gt += len(g)
            ps = [d for d in per_image[iid][cid] if d.score >= thr[cid]]
            used = set()
            for d in ps:
                bb = (d.x1, d.y1, d.x2, d.y2)
                best, bj = 0.0, -1
                for j, gg in enumerate(g):
                    if j not in used and (v := iou(bb, gg)) > best:
                        best, bj = v, j
                if best >= 0.5:
                    tp += 1; used.add(bj)
                elif not any(iou(bb, c) > 0.5 for c in crowd):
                    fp += 1
            # mức ảnh: có vật hay không (người: lọc người quá nhỏ như app)
            if cid == 1:
                gt_has = any((b[3] - b[1]) >= person_min_h * H for b in g)
                pr_has = any((d.y2 - d.y1) >= person_min_h * H for d in ps)
            else:
                gt_has, pr_has = bool(g), bool(ps)
            img_tp += gt_has and pr_has; img_fn += gt_has and not pr_has
            img_fp += pr_has and not gt_has; img_tn += not gt_has and not pr_has
        p = tp / max(1, tp + fp); r = tp / max(1, n_gt)
        at_thr[name] = {"conf": thr[cid], "precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r),
                        "TP": tp, "FP": fp, "FN": n_gt - tp, "num_gt": n_gt}
        ip = img_tp / max(1, img_tp + img_fp); ir = img_tp / max(1, img_tp + img_fn)
        presence[name] = {"precision": ip, "recall": ir, "f1": 2 * ip * ir / max(1e-9, ip + ir),
                          "accuracy": (img_tp + img_tn) / len(img_ids),
                          "images_with_object": img_tp + img_fn, "TP": img_tp, "FP": img_fp, "FN": img_fn, "TN": img_tn}

    metrics = {
        "dataset": f"COCO val2017 ({len(img_ids)} ảnh)",
        "num_images": len(img_ids),
        "mAP50_95_6classes": float(np.mean([v["AP50_95"] for v in ap_cls.values()])),
        "mAP50_6classes": float(np.mean([v["AP50"] for v in ap_cls.values()])),
        "per_class_AP": {k: {kk: vv for kk, vv in v.items() if kk != "pr_curve"} for k, v in ap_cls.items()},
        "at_app_thresholds_box_level": at_thr,
        "image_level_presence": presence,
        "latency_ms_mean": float(np.mean(ms)),
        "config": {"thresholds": {CLASSES[c]: t for c, t in thr.items()}, "person_min_height": person_min_h},
        "note": "COCO không có nhãn 'PC'; app nhận PC = hộp 'tv' có bàn phím/chuột ngay bên dưới.",
    }
    out = out_dir("objects_coco")
    save_json(out / "metrics.json", metrics)
    names = list(CLASSES.values())
    labels = [VI[n] for n in names]
    x = np.arange(len(names))

    # --- Biểu đồ 1: AP từng lớp
    fig, ax = plt.subplots(figsize=(9, 4.2))
    b1 = ax.bar(x - 0.2, [ap_cls[n]["AP50"] for n in names], 0.38, color=SERIES[0], label="AP@0.5")
    b2 = ax.bar(x + 0.2, [ap_cls[n]["AP50_95"] for n in names], 0.38, color=SERIES[2], label="AP@0.5:0.95")
    bar_labels(ax, b1, "{:.2f}"); bar_labels(ax, b2, "{:.2f}")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    ax.set_title("RF-DETR nano - Average Precision theo lớp (COCO val2017)"); ax.legend(loc="upper right")
    save_fig(fig, out / "ap_per_class.png")

    # --- Biểu đồ 2: P / R / F1 tại ngưỡng của app
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for off, key, c, nm in ((-0.27, "precision", SERIES[0], "Precision"), (0, "recall", SERIES[1], "Recall"),
                            (0.27, "f1", SERIES[2], "F1")):
        bars = ax.bar(x + off, [at_thr[n][key] for n in names], 0.25, color=c, label=nm)
        if key == "f1":
            bar_labels(ax, bars, "{:.2f}")
    ax.set_xticks(x, [f"{VI[n]}\n(ngưỡng {at_thr[n]['conf']})" for n in names], fontsize=8)
    ax.set_ylim(0, 1.08); ax.grid(axis="x", visible=False); ax.legend(loc="upper right", ncol=3)
    ax.set_title("RF-DETR nano - Precision / Recall / F1 tại ngưỡng cấu hình (IoU ≥ 0.5)")
    save_fig(fig, out / "prf_at_app_threshold.png")

    # --- Biểu đồ 3: mức ảnh (có / không có vật trong khung hình)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for off, key, c, nm in ((-0.2, "precision", SERIES[0], "Precision"), (0.2, "recall", SERIES[1], "Recall")):
        bars = ax.bar(x + off, [presence[n][key] for n in names], 0.38, color=c, label=nm)
        bar_labels(ax, bars, "{:.2f}")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.08); ax.grid(axis="x", visible=False); ax.legend(loc="upper right")
    ax.set_title("RF-DETR nano - phát hiện 'có vật trong khung hình' (mức ảnh)")
    save_fig(fig, out / "image_level_presence.png")

    # --- Biểu đồ 4: đường Precision-Recall (IoU 0.5) cho 3 lớp chính của app
    fig, ax = plt.subplots(figsize=(6.5, 5))
    rec = np.linspace(0, 1, 101)
    for n, c in (("person", SERIES[0]), ("tv", SERIES[1]), ("book", SERIES[2])):
        pr = np.array(ap_cls[n]["pr_curve"])
        ax.plot(rec[pr > -1], pr[pr > -1], color=c, label=f"{VI[n]} (AP50 {ap_cls[n]['AP50']:.2f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("RF-DETR nano - đường Precision-Recall"); ax.legend(loc="lower left")
    save_fig(fig, out / "pr_curves.png")

    for n in names:
        print(f"{n:9s} AP50={ap_cls[n]['AP50']:.3f} AP={ap_cls[n]['AP50_95']:.3f} | @{at_thr[n]['conf']}: "
              f"P={at_thr[n]['precision']:.3f} R={at_thr[n]['recall']:.3f} | ảnh: P={presence[n]['precision']:.3f} "
              f"R={presence[n]['recall']:.3f}")


if __name__ == "__main__":
    main()
