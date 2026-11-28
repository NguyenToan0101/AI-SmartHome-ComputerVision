"""Gộp metrics.json của các bài đánh giá thành 1 báo cáo Markdown: Dataset/results/BAO_CAO_DANH_GIA_MODEL.md

    python scripts/eval/make_report.py
"""

from __future__ import annotations

import json

from common import RESULTS_ROOT


def load(name: str) -> dict | None:
    p = RESULTS_ROOT / name / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(v, d=1) -> str:
    return "-" if v is None else f"{v * 100:.{d}f}%"


def img(path: str, alt: str) -> str:
    return f"![{alt}]({path})"


def main() -> None:
    L: list[str] = ["# Báo cáo đánh giá các model AI - smarthome-perception-service", "",
                    "Tất cả số liệu được đo bằng **đúng code pipeline của app** (cùng hàm tiền xử lý, giải mã, "
                    "ngưỡng lấy từ `config/config.yaml`). Script: `smarthome-perception-service/scripts/eval/`.", ""]
    summary = ["| Model | Dataset | Số mẫu | Chỉ số chính |", "|---|---|---|---|"]

    f = load("face_lfw")
    if f:
        m, u = f["at_match_threshold"], f["at_unlock_threshold"]
        summary.append(f"| Khuôn mặt (YuNet + SFace) | LFW | {f['num_pairs']} cặp | Accuracy 10-fold "
                       f"**{pct(f['accuracy_10fold_mean'], 2)}**, AUC {f['roc_auc']:.4f} |")
        L += ["## 1. Nhận diện khuôn mặt - YuNet + SFace", "",
              f"**Dataset:** {f['dataset']} ({f['num_images']} ảnh).", "",
              "| Chỉ số | Giá trị |", "|---|---|",
              f"| Tỉ lệ phát hiện được khuôn mặt (YuNet, detect_score {f['config']['detect_score']}) | {pct(f['face_detection_rate'], 2)} |",
              f"| Accuracy 10-fold (chuẩn LFW) | {pct(f['accuracy_10fold_mean'], 2)} ± {pct(f['accuracy_10fold_std'], 2)} |",
              f"| Ngưỡng tối ưu (trung bình 10 fold) | {f['best_threshold_10fold_mean']:.3f} |",
              f"| ROC AUC | {f['roc_auc']:.4f} |", ""]
        L += ["| Ngưỡng cosine | Accuracy | TAR (nhận đúng người nhà) | FAR (nhận nhầm người lạ) | FRR (từ chối nhầm) |",
              "|---|---|---|---|---|"]
        for name, p in (("match_threshold", m), ("unlock_threshold (mở cửa)", u),
                        ("SFace khuyến nghị", f["at_sface_recommended_0.363"])):
            L.append(f"| {name} = {p['threshold']:.3f} | {pct(p['accuracy'], 2)} | {pct(p['TAR'], 2)} | "
                     f"{pct(p['FAR'], 2)} | {pct(p['FRR'], 2)} |")
        L += ["", "| FAR mục tiêu | TAR đạt được | Ngưỡng tương ứng |", "|---|---|---|"]
        for t in f["TAR_at_FAR"]:
            L.append(f"| {pct(t['FAR'], 1)} | {pct(t['TAR'], 2)} | {t['threshold']:.3f} |")
        L += ["", f"Thời gian: phát hiện {f['latency_ms']['detect_mean']:.1f} ms/ảnh, trích đặc trưng "
              f"{f['latency_ms']['embed_mean']:.1f} ms/khuôn mặt (CPU).", "",
              img("face_lfw/score_distribution.png", "phân bố cosine"), img("face_lfw/roc.png", "ROC"),
              img("face_lfw/far_frr.png", "FAR FRR"), ""]

    d = load("plate_detection")
    if d:
        a = d["at_garage_detect_conf"]
        summary.append(f"| Phát hiện biển số (YOLOv9-t) | Roboflow LP (có xe máy VN) | {d['num_images']} ảnh | "
                       f"mAP@0.5 **{d['mAP@0.5']:.3f}**, P {pct(a['precision'])} / R {pct(a['recall'])} |")
        L += ["## 2. Phát hiện biển số - YOLOv9-t 384", "", f"**Dataset:** {d['dataset']} - {d['num_images']} ảnh, "
              f"{d['num_plates']} biển số.", "", "| Chỉ số | Giá trị |", "|---|---|",
              f"| mAP@0.5 | {d['mAP@0.5']:.4f} |", f"| mAP@0.5:0.95 | {d['mAP@0.5:0.95']:.4f} |",
              f"| mAP@0.75 | {d['mAP@0.75']:.4f} |",
              f"| AP biển nhỏ / vừa / lớn | {d['AP_small']:.3f} / {d['AP_medium']:.3f} / {d['AP_large']:.3f} |",
              f"| Precision @ detect_conf {a['conf']} | {pct(a['precision'], 2)} |",
              f"| Recall @ detect_conf {a['conf']} | {pct(a['recall'], 2)} |",
              f"| F1 @ detect_conf {a['conf']} | {a['f1']:.4f} |",
              f"| F1 tốt nhất | {d['best_f1']['f1']:.4f} (ngưỡng {d['best_f1']['conf']}) |",
              f"| Thời gian | {d['latency_ms_mean']:.1f} ms/ảnh |", "",
              img("plate_detection/prf_vs_conf.png", "PRF"), img("plate_detection/pr_curve.png", "PR"), ""]

    o = load("plate_ocr_vn")
    if o:
        summary.append(f"| Đọc biển số (OCR CCT-S) | Biển số Việt Nam (quangduc/lpr) | {o['num_plates']} biển | "
                       f"Đúng cả biển **{pct(o['plate_accuracy_after_vn_fix'])}**, đúng ký tự {pct(o['char_accuracy'])} |")
        L += ["## 3. Đọc ký tự biển số Việt Nam - OCR cct_s_v2_global", "", f"**Dataset:** {o['dataset']} - "
              f"{o['num_plates']} ảnh biển số đã cắt.", "", "| Chỉ số | Giá trị |", "|---|---|",
              f"| Đúng cả biển (đầu ra thô của model) | {pct(o['plate_accuracy_raw'], 2)} |",
              f"| Đúng cả biển (sau sửa ký tự theo định dạng VN) | {pct(o['plate_accuracy_after_vn_fix'], 2)} |",
              f"| Sai tối đa 1 ký tự | {pct(o['within_1_char'], 2)} |",
              f"| Độ chính xác ký tự (1 - CER) | {pct(o['char_accuracy'], 2)} |",
              f"| Tỉ lệ được garage chấp nhận (min_char_conf {o['config']['min_char_conf']}, đúng định dạng VN) | {pct(o['accepted_rate_garage'], 2)} |",
              f"| Độ chính xác của biển được chấp nhận | {pct(o['precision_when_accepted'], 2)} |",
              f"| Đọc sai nhưng vẫn được chấp nhận | {pct(o['wrong_but_accepted_rate'], 2)} |",
              f"| Thời gian | {o['latency_ms_per_plate']:.2f} ms/biển |", "",
              "| Nhóm | Số biển | Đúng cả biển | Độ chính xác ký tự | Được chấp nhận | Chính xác khi chấp nhận |",
              "|---|---|---|---|---|---|"]
        for key in ("by_layout", "by_source"):
            for k, v in o[key].items():
                L.append(f"| {k} | {v['n']} | {pct(v['accuracy'])} | {pct(1 - v['CER'])} | {pct(v['accepted_rate'])} | "
                         f"{pct(v['precision_when_accepted'])} |")
        L += ["", img("plate_ocr_vn/accuracy_by_group.png", "OCR theo nhóm"),
              img("plate_ocr_vn/confidence_tradeoff.png", "ngưỡng tin cậy"),
              img("plate_ocr_vn/edit_distance.png", "số ký tự sai"), ""]

    g = load("gesture_hagrid")
    if g:
        summary.append(f"| Cử chỉ tay (MediaPipe + phân loại hình học) | HaGRID | {g['num_images']} ảnh | "
                       f"Accuracy **{pct(g['accuracy_overall'])}**, macro F1 {g['macro_f1']:.3f} |")
        L += ["## 4. Nhận diện cử chỉ tay tĩnh - MediaPipe + classify_static_hand_gesture", "",
              f"**Dataset:** {g['dataset']}.", "", "| Chỉ số | Giá trị |", "|---|---|",
              f"| Tỉ lệ tìm thấy bàn tay | {pct(g['hand_detection_rate'], 2)} |",
              f"| Accuracy (tất cả ảnh) | {pct(g['accuracy_overall'], 2)} |",
              f"| Accuracy (khi đã thấy tay) | {pct(g['accuracy_when_hand_found'], 2)} |",
              f"| Accuracy (chỉ tư thế tay thẳng, bỏ 'inverted') | {pct(g['accuracy_upright_only'], 2)} |",
              f"| Macro F1 / Weighted F1 | {g['macro_f1']:.4f} / {g['weighted_f1']:.4f} |",
              f"| Thời gian | {g['latency_ms_mean']:.1f} ms/ảnh |", "",
              "| Cử chỉ | Precision | Recall | F1 | Số ảnh |", "|---|---|---|---|---|"]
        for k, v in g["per_gesture"].items():
            L.append(f"| {k} | {pct(v['precision'])} | {pct(v['recall'])} | {v['f1-score']:.3f} | {int(v['support'])} |")
        ph = g["per_hagrid_class"]
        no3 = [v["accuracy"] for k, v in ph.items() if k != "three2"]
        L += ["", f"**Accuracy nếu bỏ lớp `three2`:** {pct(sum(no3) / len(no3))} "
              f"(bỏ thêm lỗi 'không thấy tay': {pct(g['accuracy_when_hand_found'])} khi đã thấy tay).", "",
              "**Lỗi chính phát hiện được:**", "",
              f"- `three2` (ngón cái + trỏ + giữa) -> app trả `TWO_FINGERS` ({ph['three2']['top_wrong'][0][1]}/"
              f"{ph['three2']['n']} ảnh): trong `hand_features.classify_static_hand_gesture`, luật TWO_FINGERS "
              "(trỏ + giữa duỗi) được xét trước luật 'đếm đủ 3 ngón' và không xét ngón cái.",
              f"- `fist` -> nhầm `THUMBS_UP` ({ph['fist']['top_wrong'][0][1]}/{ph['fist']['n']} ảnh): nắm tay mà ngón "
              "cái nằm ngang / hơi chìa ra bị coi là giơ ngón cái.",
              f"- Khoảng {pct(1 - g['hand_detection_rate'])} ảnh MediaPipe không thấy tay (min_confidence "
              f"{g['config']['min_confidence']}); ảnh HaGRID 384p chụp xa nên tay nhỏ hơn khi dùng thật trước camera.",
              "", img("gesture_hagrid/confusion_matrix.png", "confusion matrix"),
              img("gesture_hagrid/per_gesture_prf.png", "PRF từng cử chỉ"),
              img("gesture_hagrid/accuracy_by_hagrid_class.png", "accuracy theo lớp"), ""]

    c = load("objects_coco")
    if c:
        pp = c["image_level_presence"]["person"]
        summary.append(f"| Người / TV / laptop / sách (RF-DETR nano) | COCO val2017 | {c['num_images']} ảnh | "
                       f"mAP@0.5 (6 lớp) **{c['mAP50_6classes']:.3f}**, có người: P {pct(pp['precision'])} / R {pct(pp['recall'])} |")
        L += ["## 5. Người, TV, laptop, bàn phím, chuột, sách - RF-DETR nano 384", "", f"**Dataset:** {c['dataset']}.",
              "", "| Lớp | AP@0.5 | AP@0.5:0.95 | Ngưỡng app | Precision | Recall | F1 | Có vật trong ảnh: P / R |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in c["per_class_AP"].items():
            t = c["at_app_thresholds_box_level"][k]; pr = c["image_level_presence"][k]
            L.append(f"| {k} | {v['AP50']:.3f} | {v['AP50_95']:.3f} | {t['conf']} | {pct(t['precision'])} | "
                     f"{pct(t['recall'])} | {t['f1']:.3f} | {pct(pr['precision'])} / {pct(pr['recall'])} |")
        L += ["", f"mAP@0.5 trung bình 6 lớp: **{c['mAP50_6classes']:.4f}**, mAP@0.5:0.95: {c['mAP50_95_6classes']:.4f}. "
              f"Thời gian: {c['latency_ms_mean']:.1f} ms/ảnh. {c['note']}", "",
              img("objects_coco/ap_per_class.png", "AP"), img("objects_coco/prf_at_app_threshold.png", "PRF"),
              img("objects_coco/image_level_presence.png", "mức ảnh"), img("objects_coco/pr_curves.png", "PR"), ""]

    L += ["## Lưu ý khi đọc số liệu", "",
          "- Đây là dataset công khai, không phải ảnh từ camera nhà bạn: số liệu cho biết năng lực của model, "
          "nhưng ánh sáng, góc đặt camera và khoảng cách thật có thể làm kết quả cao hoặc thấp hơn.",
          "- Đánh giá trên **từng ảnh tĩnh**. Khi chạy thật, app còn bỏ phiếu qua nhiều khung hình (garage "
          "`min_votes`, face `stable_frames`, gesture `stable_frames`), nên tỉ lệ ra quyết định sai thấp hơn.",
          "- Thời gian xử lý đo trên CPU trong lúc nhiều bài đánh giá chạy song song, nên chỉ dùng để tham khảo.",
          "- Phát hiện biển số chỉ chạy model trên toàn ảnh, chưa dùng ROI / cắt vùng (tile_fallback) như garage.",
          "- COCO không có nhãn 'PC'. App coi hộp 'tv' có bàn phím / chuột ngay bên dưới là PC, nên chất lượng nhận PC "
          "phụ thuộc vào 3 lớp tv, keyboard, mouse ở bảng trên.", ""]
    L[4:4] = ["## Tổng quan", ""] + summary + [""]
    out = RESULTS_ROOT / "BAO_CAO_DANH_GIA_MODEL.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
