"""Dùng chung cho các script đánh giá model: đường dẫn, lưu số liệu, kiểu biểu đồ."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _s in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Dataset nằm cạnh project: D:\FPT\Ki_9\SEP490\Project_SEP\Dataset
DATASET_ROOT = PROJECT_ROOT.parent / "Dataset"
RESULTS_ROOT = DATASET_ROOT / "results"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

# Bảng màu categorical cố định (không xoay vòng) + thang tuần tự 1 màu
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def blues_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_blue", BLUES)


def load_config() -> dict[str, Any]:
    with open(PROJECT_ROOT / "config" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_section(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    """Tìm khối cấu hình theo tên ở mọi độ sâu (vd 'garage', 'tv', 'face')."""
    stack = [cfg]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if isinstance(node.get(key), dict):
                return node[key]
            stack.extend(v for v in node.values() if isinstance(v, dict))
    return {}


def out_dir(name: str) -> Path:
    d = RESULTS_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=float)


def save_fig(fig, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"  chart -> {path}")


def bar_labels(ax, bars, fmt="{:.1%}", inside=False):
    for b in bars:
        v = b.get_height()
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=TEXT)
