"""Đánh giá nhận diện cử chỉ tay tĩnh (MediaPipe + bộ phân loại hình học của app) trên HaGRID.

    python scripts/eval/eval_gesture_hagrid.py [--per-class 200]

Mô phỏng đúng luồng chạy thật: lật ảnh như camera selfie, MediaPipe GestureRecognizer (min_confidence
từ config), đổi nhãn tay như swap_handedness, rồi classify_static_hand_gesture() của app.
Kết quả: Dataset/results/gesture_hagrid/
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from common import (DATASET_ROOT, PROJECT_ROOT, SERIES, TEXT, TEXT_2, blues_cmap, load_config, out_dir, plt,
                    save_fig, save_json)
from app.perception.gesture.hand_features import classify_static_hand_gesture

ROOT = DATASET_ROOT / "gesture_hagrid" / "hagrid-sample-30k-384p"

# Lớp HaGRID -> cử chỉ của app (mute không có trong catalog nên bỏ)
MAPPING = {
    "palm": "OPEN_PALM", "stop": "OPEN_PALM", "stop_inverted": "OPEN_PALM",
    "fist": "FIST", "like": "THUMBS_UP", "dislike": "THUMBS_DOWN",
    "one": "POINTING", "peace": "TWO_FINGERS", "peace_inverted": "TWO_FINGERS",
    "two_up": "TWO_FINGERS", "two_up_inverted": "TWO_FINGERS",
    "three": "THREE_FINGERS", "three2": "THREE_FINGERS", "four": "FOUR_FINGERS",
    "ok": "OK_SIGN", "call": "SHAKA", "rock": "ROCK",
}
TARGETS = ["OPEN_PALM", "FIST", "THUMBS_UP", "THUMBS_DOWN", "POINTING", "TWO_FINGERS", "THREE_FINGERS",
           "FOUR_FINGERS", "OK_SIGN", "SHAKA", "ROCK"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    args = ap.parse_args()
    gcfg = load_config().get("gesture", {}) or {}
    min_conf = float(gcfg.get("min_confidence", 0.6))
    swap = bool(gcfg.get("swap_handedness", True))

    opts = mp_vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(PROJECT_ROOT / gcfg.get("model_path", "models/gesture_recognizer.task"))),
        running_mode=mp_vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf)
    rec = mp_vision.GestureRecognizer.create_from_options(opts)

    rng = random.Random(0)
    results, ms = [], []
    for cls, target in MAPPING.items():
        ann = json.load(open(ROOT / "ann_train_val" / f"{cls}.json", encoding="utf-8"))
        files = sorted((ROOT / "hagrid_30k" / f"train_val_{cls}").glob("*.jpg"))
        rng.shuffle(files)
        n = 0
        for path in files:
            a = ann.get(path.stem)
            if not a or cls not in a["labels"]:
                continue
            x, y, w, h = a["bboxes"][a["labels"].index(cls)]
            img = cv2.flip(cv2.imread(str(path)), 1)  # app lật khung hình như gương
            x = 1.0 - x - w
            mx, my = 0.2 * w, 0.2 * h
            box = (x - mx, y - my, x + w + mx, y + h + my)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            res = rec.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            pred, found = "NO_HAND", False
            for i, lms in enumerate(res.hand_landmarks or []):
                cx = float(np.mean([p.x for p in lms])); cy = float(np.mean([p.y for p in lms]))
                if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
                    continue
                c_name, c_score = None, 0.0
                if len(res.gestures) > i and res.gestures[i]:
                    c_name, c_score = res.gestures[i][0].category_name, res.gestures[i][0].score
                label = res.handedness[i][0].category_name if len(res.handedness) > i and res.handedness[i] else "Right"
                if swap:
                    label = "Right" if label == "Left" else "Left"
                pred, _ = classify_static_hand_gesture(lms, canned_name=c_name, canned_score=c_score,
                                                       is_right_hand=(label == "Right"))
                found = True
                break
            ms.append((time.perf_counter() - t0) * 1000)
            results.append({"file": path.name, "hagrid": cls, "target": target, "pred": pred, "hand_found": found,
                            "correct": pred == target, "leading_hand": a.get("leading_hand")})
            n += 1
            if n >= args.per_class:
                break
        acc = np.mean([r["correct"] for r in results if r["hagrid"] == cls])
        print(f"  {cls:16s} -> {target:14s} n={n}  acc={acc:.3f}")

    from sklearn.metrics import classification_report, confusion_matrix
    y_true = [r["target"] for r in results]
    y_pred = [r["pred"] if r["pred"] in TARGETS or r["pred"] == "NO_HAND" else "OTHER" for r in results]
    labels = TARGETS + ["OTHER", "NO_HAND"]
    report = classification_report(y_true, y_pred, labels=TARGETS, output_dict=True, zero_division=0)
    found = np.array([r["hand_found"] for r in results])
    correct = np.array([r["correct"] for r in results])
    by_hagrid = defaultdict(list)
    for r in results:
        by_hagrid[r["hagrid"]].append(r)
    upright = [r for r in results if "inverted" not in r["hagrid"]]
    metrics = {
        "dataset": "HaGRID sample 30k (384p) - " + str(len(results)) + " ảnh, 17 lớp -> 11 cử chỉ của app",
        "num_images": len(results),
        "hand_detection_rate": float(found.mean()),
        "accuracy_overall": float(correct.mean()),
        "accuracy_when_hand_found": float(correct[found].mean()) if found.any() else None,
        "accuracy_upright_only": float(np.mean([r["correct"] for r in upright])),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_gesture": {k: {m: float(report[k][m]) for m in ("precision", "recall", "f1-score", "support")} for k in TARGETS},
        "per_hagrid_class": {k: {"target": MAPPING[k], "n": len(v), "accuracy": float(np.mean([x["correct"] for x in v])),
                                 "top_wrong": Counter(x["pred"] for x in v if not x["correct"]).most_common(3)}
                             for k, v in by_hagrid.items()},
        "latency_ms_mean": float(np.mean(ms)),
        "config": {"min_confidence": min_conf, "swap_handedness": swap},
    }
    out = out_dir("gesture_hagrid")
    save_json(out / "metrics.json", metrics)
    with open(out / "predictions.csv", "w", encoding="utf-8") as f:
        f.write("file,hagrid_class,expected,predicted,hand_found,correct\n")
        for r in results:
            f.write(f"{r['file']},{r['hagrid']},{r['target']},{r['pred']},{int(r['hand_found'])},{int(r['correct'])}\n")

    # --- Biểu đồ 1: ma trận nhầm lẫn (chuẩn hoá theo hàng)
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    rows = cm[: len(TARGETS)]
    rows = rows / np.maximum(rows.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    im = ax.imshow(rows, cmap=blues_cmap(), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(TARGETS)), TARGETS, fontsize=8)
    ax.grid(False)
    for i in range(rows.shape[0]):
        for j in range(rows.shape[1]):
            if rows[i, j] >= 0.01:
                ax.text(j, i, f"{rows[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if rows[i, j] > 0.55 else TEXT)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Cử chỉ thật")
    ax.set_title("Gesture - ma trận nhầm lẫn trên HaGRID (tỉ lệ theo hàng)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    save_fig(fig, out / "confusion_matrix.png")

    # --- Biểu đồ 2: Precision / Recall / F1 từng cử chỉ (thanh ngang, sắp theo F1)
    order = sorted(TARGETS, key=lambda k: report[k]["f1-score"])
    yy = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 6))
    for off, key, c, name in ((-0.27, "precision", SERIES[0], "Precision"), (0, "recall", SERIES[1], "Recall"),
                              (0.27, "f1-score", SERIES[2], "F1")):
        ax.barh(yy + off, [report[k][key] for k in order], 0.25, color=c, label=name)
    for i, k in enumerate(order):
        ax.text(report[k]["f1-score"] + 0.01, i + 0.27, f"{report[k]['f1-score']:.2f}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(yy, order, fontsize=8); ax.set_xlim(0, 1.08); ax.grid(axis="y", visible=False)
    ax.set_title("Gesture - Precision / Recall / F1 từng cử chỉ"); ax.legend(loc="lower right")
    save_fig(fig, out / "per_gesture_prf.png")

    # --- Biểu đồ 3: accuracy theo lớp HaGRID (thấy rõ tư thế tay úp / ngược)
    ks = sorted(by_hagrid, key=lambda k: metrics["per_hagrid_class"][k]["accuracy"])
    fig, ax = plt.subplots(figsize=(9, 6))
    vals = [metrics["per_hagrid_class"][k]["accuracy"] for k in ks]
    ax.barh(range(len(ks)), vals, 0.6, color=[SERIES[1] if "inverted" in k else SERIES[0] for k in ks])
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(ks)), [f"{k} → {MAPPING[k]}" for k in ks], fontsize=8)
    ax.set_xlim(0, 1.08); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Tay thẳng"), Patch(color=SERIES[1], label="Tay ngược (inverted)")],
              loc="lower right")
    ax.set_title("Gesture - độ chính xác theo lớp HaGRID"); ax.set_xlabel("Accuracy")
    save_fig(fig, out / "accuracy_by_hagrid_class.png")

    print(f"Accuracy {metrics['accuracy_overall']:.4f} (upright {metrics['accuracy_upright_only']:.4f}), "
          f"hand found {metrics['hand_detection_rate']:.4f}, macro F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
