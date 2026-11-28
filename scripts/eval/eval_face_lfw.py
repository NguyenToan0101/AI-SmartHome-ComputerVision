"""Đánh giá nhận diện khuôn mặt (YuNet + SFace) trên LFW - giao thức 6000 cặp ảnh (10 fold).

    python scripts/eval/eval_face_lfw.py [--limit 6000]

Dùng đúng FaceEngine của app (detect_score, match_threshold, unlock_threshold lấy từ config.yaml).
Kết quả: Dataset/results/face_lfw/
"""

from __future__ import annotations

import argparse
import tarfile
import time

import cv2
import numpy as np

from common import (DATASET_ROOT, PROJECT_ROOT, SERIES, TEXT_2, load_config, out_dir, plt, save_fig,
                    save_json)
from app.perception.face.engine import FaceEngine

DATA = DATASET_ROOT / "face_lfw"


def extract() -> None:
    if not (DATA / "lfw").exists():
        print("Giải nén lfw.tgz ...")
        with tarfile.open(DATA / "raw" / "lfw.tgz") as t:
            t.extractall(DATA, filter="data")


def read_pairs() -> list[tuple[str, str, int, int]]:
    """-> (ảnh 1, ảnh 2, cùng người 1/0, fold)."""
    lines = (DATA / "raw" / "pairs.txt").read_text().strip().splitlines()
    folds, n = map(int, lines[0].split())
    pairs, i = [], 1
    img = lambda name, k: f"{name}/{name}_{int(k):04d}.jpg"  # noqa: E731
    for fold in range(folds):
        for _ in range(n):
            name, a, b = lines[i].split(); i += 1
            pairs.append((img(name, a), img(name, b), 1, fold))
        for _ in range(n):
            n1, a, n2, b = lines[i].split(); i += 1
            pairs.append((img(n1, a), img(n2, b), 0, fold))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N cặp đầu (0 = tất cả)")
    args = ap.parse_args()
    extract()
    face_cfg = load_config().get("face", {})
    detect_score = float(face_cfg.get("detect_score", 0.85))
    match_t = float(face_cfg.get("match_threshold", 0.40))
    unlock_t = float(face_cfg.get("unlock_threshold", 0.48))
    engine = FaceEngine(PROJECT_ROOT / face_cfg.get("detector_model", "models/face_detection_yunet_2023mar.onnx"),
                        PROJECT_ROOT / face_cfg.get("recognizer_model", "models/face_recognition_sface_2021dec.onnx"),
                        score_threshold=detect_score)
    pairs = read_pairs()
    if args.limit:
        pairs = pairs[: args.limit]
    images = sorted({p for a, b, _, _ in pairs for p in (a, b)})
    print(f"{len(pairs)} cặp, {len(images)} ảnh")

    emb: dict[str, np.ndarray | None] = {}
    det_ms, emb_ms = [], []
    for k, rel in enumerate(images):
        frame = cv2.imread(str(DATA / "lfw" / rel))
        t0 = time.perf_counter()
        faces = engine.detect(frame)
        t1 = time.perf_counter()
        det_ms.append((t1 - t0) * 1000)
        if not faces:
            emb[rel] = None
            continue
        h, w = frame.shape[:2]
        # ảnh LFW căn giữa vào người được gán nhãn -> chọn mặt gần tâm nhất
        face = min(faces, key=lambda f: (f.box[0] + f.box[2] / 2 - w / 2) ** 2 + (f.box[1] + f.box[3] / 2 - h / 2) ** 2)
        emb[rel] = engine.observe(frame, face).embedding
        emb_ms.append((time.perf_counter() - t1) * 1000)
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(images)}")

    labels, scores, both_ok, folds = [], [], [], []
    for a, b, same, fold in pairs:
        ea, eb = emb[a], emb[b]
        ok = ea is not None and eb is not None
        scores.append(float(np.dot(ea, eb)) if ok else -1.0)  # không thấy mặt -> coi như "khác người"
        labels.append(same); both_ok.append(ok); folds.append(fold)
    y, s, ok, folds = map(np.array, (labels, scores, both_ok, folds))

    def at(t: float, mask=None) -> dict[str, float]:
        m = np.ones_like(y, bool) if mask is None else mask
        yy, pp = y[m], s[m] >= t
        tp, tn = int(np.sum(pp & (yy == 1))), int(np.sum(~pp & (yy == 0)))
        fp, fn = int(np.sum(pp & (yy == 0))), int(np.sum(~pp & (yy == 1)))
        return {"threshold": t, "accuracy": (tp + tn) / len(yy), "TAR": tp / max(1, tp + fn),
                "FAR": fp / max(1, fp + tn), "FRR": fn / max(1, tp + fn), "precision": tp / max(1, tp + fp),
                "TP": tp, "TN": tn, "FP": fp, "FN": fn}

    # 10-fold chuẩn của LFW: chọn ngưỡng tốt nhất trên 9 fold, đo trên fold còn lại
    grid = np.arange(-0.2, 1.0, 0.005)
    fold_acc, fold_t = [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        best = max(grid, key=lambda t: np.mean((s[tr] >= t) == (y[tr] == 1)))
        fold_t.append(float(best)); fold_acc.append(float(np.mean((s[te] >= best) == (y[te] == 1))))

    from sklearn.metrics import roc_auc_score, roc_curve
    fpr, tpr, thr = roc_curve(y, s)

    def tar_at_far(target: float) -> dict[str, float]:
        i = np.searchsorted(fpr, target, side="right") - 1
        return {"FAR": target, "TAR": float(tpr[i]), "threshold": float(thr[i])}

    detect_rate = float(np.mean([e is not None for e in emb.values()]))
    metrics = {
        "dataset": "LFW (Labeled Faces in the Wild) - 6000 cặp, 10 fold",
        "num_pairs": int(len(y)), "num_images": len(images),
        "face_detection_rate": detect_rate,
        "pairs_with_both_faces": float(ok.mean()),
        "accuracy_10fold_mean": float(np.mean(fold_acc)), "accuracy_10fold_std": float(np.std(fold_acc)),
        "best_threshold_10fold_mean": float(np.mean(fold_t)),
        "roc_auc": float(roc_auc_score(y, s)),
        "at_match_threshold": at(match_t), "at_unlock_threshold": at(unlock_t),
        "at_sface_recommended_0.363": at(0.363),
        "TAR_at_FAR": [tar_at_far(v) for v in (0.1, 0.01, 0.001)],
        "latency_ms": {"detect_mean": float(np.mean(det_ms)), "embed_mean": float(np.mean(emb_ms)) if emb_ms else None},
        "config": {"detect_score": detect_score, "match_threshold": match_t, "unlock_threshold": unlock_t},
    }
    out = out_dir("face_lfw")
    save_json(out / "metrics.json", metrics)
    with open(out / "pair_scores.csv", "w", encoding="utf-8") as f:
        f.write("img1,img2,same_person,cosine,both_faces_found\n")
        for (a, b, same, _), sc, o in zip(pairs, s, ok):
            f.write(f"{a},{b},{same},{sc:.4f},{int(o)}\n")

    # --- Biểu đồ 1: phân bố điểm cosine (cùng người / khác người) + ngưỡng
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(-0.3, 1.0, 66)
    ax.hist(s[(y == 1) & ok], bins=bins, color=SERIES[0], alpha=0.75, label="Cùng người", edgecolor="white", linewidth=0.6)
    ax.hist(s[(y == 0) & ok], bins=bins, color=SERIES[1], alpha=0.75, label="Khác người", edgecolor="white", linewidth=0.6)
    top = ax.get_ylim()[1]
    for t, name, yy, dx, ha in ((match_t, "match", 0.95, -4, "right"), (unlock_t, "unlock", 0.95, 4, "left")):
        ax.axvline(t, color=TEXT_2, linestyle="--", linewidth=1)
        ax.annotate(f"{name} = {t:.2f}", (t, top * yy), xytext=(dx, 0), textcoords="offset points",
                    fontsize=8, color=TEXT_2, ha=ha)
    ax.set_title("Face (SFace) - phân bố độ tương đồng cosine trên LFW")
    ax.set_xlabel("Cosine similarity"); ax.set_ylabel("Số cặp ảnh"); ax.legend(loc="upper left")
    save_fig(fig, out / "score_distribution.png")

    # --- Biểu đồ 2: ROC (trục FAR log)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(np.clip(fpr, 1e-4, 1), tpr, color=SERIES[0], label=f"SFace (AUC = {metrics['roc_auc']:.4f})")
    for key, c, m in (("at_match_threshold", TEXT_2, "o"), ("at_unlock_threshold", SERIES[1], "s")):
        p = metrics[key]
        ax.plot(max(p["FAR"], 1e-4), p["TAR"], m, color=c, markersize=8,
                label=f"ngưỡng {p['threshold']:.2f}: TAR {p['TAR']:.1%}, FAR {p['FAR']:.2%}")
    ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0.8, 1.005)
    ax.set_title("Face - đường ROC trên LFW"); ax.set_xlabel("FAR (chấp nhận nhầm, log)"); ax.set_ylabel("TAR (chấp nhận đúng)")
    ax.legend(loc="lower right", fontsize=8)
    save_fig(fig, out / "roc.png")

    # --- Biểu đồ 3: FAR / FRR theo ngưỡng
    ts = np.arange(0.0, 0.8, 0.01)
    far = [at(t)["FAR"] for t in ts]; frr = [at(t)["FRR"] for t in ts]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ts, far, color=SERIES[1], label="FAR - nhận nhầm người lạ")
    ax.plot(ts, frr, color=SERIES[0], label="FRR - từ chối nhầm người nhà")
    for t in (match_t, unlock_t):
        ax.axvline(t, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_title("Face - FAR / FRR theo ngưỡng cosine"); ax.set_xlabel("Ngưỡng"); ax.set_ylabel("Tỉ lệ")
    ax.legend(); save_fig(fig, out / "far_frr.png")

    print(f"Accuracy 10-fold: {metrics['accuracy_10fold_mean']:.4f} ± {metrics['accuracy_10fold_std']:.4f}, "
          f"AUC {metrics['roc_auc']:.4f}, detect {detect_rate:.4f}")
    print(f"Ngưỡng match {match_t}: {metrics['at_match_threshold']}")
    print(f"Ngưỡng unlock {unlock_t}: {metrics['at_unlock_threshold']}")


if __name__ == "__main__":
    main()
