"""Đánh giá đọc ký tự biển số (OCR cct_s_v2_global) trên ảnh cắt biển số Việt Nam có nhãn.

    python scripts/eval/eval_plate_ocr_vn.py [--per-source 2000] [--split test]

Dataset: quangduc/lpr (country=VN). Dùng PlateOCR + vn_plate.canonical + accept_reading như garage.
Kết quả: Dataset/results/plate_ocr_vn/
"""

from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict

import cv2
import numpy as np
import pyarrow as pa

from common import (DATASET_ROOT, PROJECT_ROOT, SERIES, TEXT_2, bar_labels, load_config, out_dir,
                    plt, save_fig, save_json)
from app.perception.plate import vn_plate
from app.perception.plate.garage import GarageConfig, accept_reading
from app.perception.plate.models import PlateOCR

RAW = DATASET_ROOT / "plate_ocr_vn" / "raw"
COLS = ["crop_bytes", "plate_text", "layout", "split", "exclusion", "crop_missing", "several_plates"]


def load_rows(split: str, per_source: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for path in sorted(RAW.glob("*.arrow")):
        source = path.stem.replace("-part-0", "").replace("-part-g1-0", "")
        table = pa.ipc.open_file(pa.memory_map(str(path))).read_all()
        cols = [c for c in COLS if c in table.column_names]
        data = table.select(cols).to_pylist()
        keep = [r for r in data if r.get("plate_text") and not r.get("exclusion") and not r.get("crop_missing")
                and not r.get("several_plates") and r.get("crop_bytes")]
        chosen = [r for r in keep if r.get("split") == split] or keep
        rng.shuffle(chosen)
        for r in chosen[:per_source]:
            r["source"] = source
            rows.append(r)
        print(f"  {path.name}: {len(data)} dòng, hợp lệ {len(keep)}, lấy {min(per_source, len(chosen))}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=2000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    cfg = GarageConfig.from_dict((load_config().get("home") or {}).get("garage"))
    ocr = PlateOCR(PROJECT_ROOT / "models/plate_ocr_cct_s_v2_global.onnx",
                   PROJECT_ROOT / "models/plate_ocr_cct_s_v2_global.yaml")
    rows = load_rows(args.split, args.per_source)
    print(f"Tổng {len(rows)} ảnh biển số")

    results, ms = [], []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        imgs = [cv2.imdecode(np.frombuffer(r["crop_bytes"], np.uint8), cv2.IMREAD_COLOR) for r in chunk]
        good = [(r, im) for r, im in zip(chunk, imgs) if im is not None and im.size]
        t0 = time.perf_counter()
        reads = ocr.read([im for _, im in good])
        ms.append((time.perf_counter() - t0) * 1000 / max(1, len(good)))
        for (r, _), rd in zip(good, reads):
            gt = vn_plate.normalize(r["plate_text"])
            raw = vn_plate.normalize(rd.text)
            pred = vn_plate.canonical(rd.text)
            accepted = accept_reading(rd, cfg)
            results.append({
                "source": r["source"], "layout": r.get("layout") or "unknown", "gt": gt, "raw": raw, "pred": pred,
                "raw_ok": raw == gt, "ok": pred == gt, "accepted": accepted is not None,
                "accepted_ok": accepted == gt, "min_conf": rd.min_conf, "mean_conf": rd.mean_conf,
                "edit": vn_plate.edit_distance(pred, gt), "gt_len": len(gt), "gt_valid": vn_plate.is_valid(gt),
            })
        if (i // args.batch) % 20 == 0:
            print(f"  {i + len(chunk)}/{len(rows)}")

    n = len(results)
    arr = lambda k: np.array([r[k] for r in results])  # noqa: E731
    ok, raw_ok, acc, acc_ok = arr("ok"), arr("raw_ok"), arr("accepted"), arr("accepted_ok")
    edits, lens, conf = arr("edit"), arr("gt_len"), arr("min_conf")

    def group(key: str) -> dict:
        g = defaultdict(list)
        for r in results:
            g[r[key]].append(r)
        return {k: {"n": len(v), "accuracy": float(np.mean([x["ok"] for x in v])),
                    "accepted_rate": float(np.mean([x["accepted"] for x in v])),
                    "precision_when_accepted": float(np.mean([x["accepted_ok"] for x in v if x["accepted"]]))
                    if any(x["accepted"] for x in v) else None,
                    "CER": float(sum(x["edit"] for x in v) / max(1, sum(x["gt_len"] for x in v)))}
                for k, v in sorted(g.items())}

    metrics = {
        "dataset": "quangduc/lpr - ảnh cắt biển số Việt Nam (country=VN), split=" + args.split,
        "num_plates": n,
        "plate_accuracy_raw": float(raw_ok.mean()),
        "plate_accuracy_after_vn_fix": float(ok.mean()),
        "char_error_rate": float(edits.sum() / lens.sum()),
        "char_accuracy": float(1 - edits.sum() / lens.sum()),
        "within_1_char": float(np.mean(edits <= 1)),
        "accepted_rate_garage": float(acc.mean()),
        "precision_when_accepted": float(acc_ok[acc].mean()) if acc.any() else None,
        "wrong_but_accepted_rate": float(np.mean(acc & ~acc_ok)),
        "latency_ms_per_plate": float(np.mean(ms)),
        "by_source": group("source"), "by_layout": group("layout"),
        "config": {"min_char_conf": cfg.min_char_conf, "require_vn_format": cfg.require_vn_format},
    }
    out = out_dir("plate_ocr_vn")
    save_json(out / "metrics.json", metrics)
    with open(out / "predictions.csv", "w", encoding="utf-8") as f:
        f.write("source,layout,gt,pred,correct,accepted,min_conf,edit_distance\n")
        for r in results:
            f.write(f"{r['source']},{r['layout']},{r['gt']},{r['pred']},{int(r['ok'])},{int(r['accepted'])},"
                    f"{r['min_conf']:.3f},{r['edit']}\n")

    # --- Biểu đồ 1: accuracy theo nguồn dữ liệu và kiểu biển
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    for ax, key, title in ((axes[0], "by_source", "Theo nguồn ảnh"), (axes[1], "by_layout", "Theo kiểu biển")):
        g = metrics[key]
        names = list(g)
        x = np.arange(len(names))
        b1 = ax.bar(x - 0.2, [g[k]["accuracy"] for k in names], 0.38, color=SERIES[0], label="Đúng cả biển")
        b2 = ax.bar(x + 0.2, [1 - g[k]["CER"] for k in names], 0.38, color=SERIES[2], label="Đúng từng ký tự")
        bar_labels(ax, b1); bar_labels(ax, b2)
        ax.set_xticks(x, [f"{k}\n(n={g[k]['n']})" for k in names], fontsize=8)
        ax.set_ylim(0, 1.1); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_title(title); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Tỉ lệ"); fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", ncol=2, bbox_to_anchor=(0.99, 0.995), frameon=False)
    fig.suptitle("Plate OCR - độ chính xác trên biển số Việt Nam", x=0.01, y=1.0, ha="left", va="bottom", fontweight="bold")
    save_fig(fig, out / "accuracy_by_group.png")

    # --- Biểu đồ 2: đánh đổi ngưỡng tin cậy ký tự (min_char_conf)
    ts = np.linspace(0, 0.99, 100)
    cover = [np.mean(conf >= t) for t in ts]
    prec = [np.mean(ok[conf >= t]) if np.any(conf >= t) else np.nan for t in ts]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ts, prec, color=SERIES[0], label="Độ chính xác của biển được chấp nhận")
    ax.plot(ts, cover, color=SERIES[1], label="Tỉ lệ biển được chấp nhận")
    ax.axvline(cfg.min_char_conf, color=TEXT_2, linestyle="--", linewidth=1)
    ax.annotate(f"min_char_conf = {cfg.min_char_conf}", (cfg.min_char_conf, 0.05), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_ylim(0, 1.02); ax.set_xlabel("Ngưỡng tin cậy ký tự thấp nhất"); ax.set_ylabel("Tỉ lệ")
    ax.set_title("Plate OCR - chọn ngưỡng tin cậy"); ax.legend(loc="lower left")
    save_fig(fig, out / "confidence_tradeoff.png")

    # --- Biểu đồ 3: số ký tự sai mỗi biển
    fig, ax = plt.subplots(figsize=(7, 3.8))
    k = np.clip(edits, 0, 4)
    counts = [np.mean(k == i) for i in range(5)]
    bars = ax.bar(["0 (đúng)", "1", "2", "3", "≥4"], counts, color=SERIES[0], width=0.6)
    bar_labels(ax, bars); ax.set_ylim(0, max(counts) * 1.15); ax.grid(axis="x", visible=False)
    ax.set_title("Plate OCR - số ký tự sai trên mỗi biển"); ax.set_ylabel("Tỉ lệ biển")
    save_fig(fig, out / "edit_distance.png")

    print(f"Accuracy {metrics['plate_accuracy_after_vn_fix']:.4f} (raw {metrics['plate_accuracy_raw']:.4f}), "
          f"CER {metrics['char_error_rate']:.4f}, accepted {metrics['accepted_rate_garage']:.3f}, "
          f"precision@accepted {metrics['precision_when_accepted']}")


if __name__ == "__main__":
    main()
