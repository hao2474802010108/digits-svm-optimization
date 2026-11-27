"""Render the experiment figures from the saved logs, without fitting models."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
COLORS = {"baseline": "#5B6577", "grid": "#00796F", "random": "#BB5828"}
NAMES = {"baseline": "Mặc định", "grid": "Grid Search", "random": "Random Search"}
BACKGROUND = "#FAFCFD"
INK = "#17324D"


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(color="#DDE5EC", linewidth=0.65)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#A9B8C7")


def save_figure(fig, path):
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def primary_trials(trials, summary):
    seed = str(summary["design"]["primary_random_seed"])
    return {
        "grid": [row for row in trials if row["method"] == "grid"],
        "random": [row for row in trials if row["method"] == "random" and row["seed"] == seed],
    }


def convergence(primary, summary, path):
    fig, (overview, zoom) = plt.subplots(
        1, 2, figsize=(9.4, 4.0), layout="constrained", sharex=True,
        gridspec_kw={"width_ratios": [1, 1.22]},
    )
    baseline = summary["methods"]["baseline"]["winner"]["cv_accuracy_mean"]
    zoom_min = min(baseline, *(summary["methods"][m]["winner"]["cv_accuracy_mean"] for m in primary))
    zoom_max = max(baseline, *(summary["methods"][m]["winner"]["cv_accuracy_mean"] for m in primary))
    zoom.set_ylim(zoom_min - 0.004, zoom_max + 0.002)
    for axis in (overview, zoom):
        axis.axhline(baseline, linestyle="--", color=COLORS["baseline"], label=NAMES["baseline"])
        for method, rows in primary.items():
            feasible_scores = [
                float(row["cv_accuracy_mean"]) if row["cv_feasible"] == "True" else -np.inf
                for row in rows
            ]
            scores = np.maximum.accumulate(feasible_scores)
            scores[~np.isfinite(scores)] = np.nan
            axis.step(range(1, len(rows) + 1), scores, where="post", color=COLORS[method],
                      linewidth=2, label=NAMES[method])
        style_axis(axis)
        axis.set_xlabel("Số cấu hình đã đánh giá")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        axis.set_xlim(1, len(primary["grid"]))
    overview.set_title("Toàn bộ lịch sử", loc="left", fontweight="bold")
    overview.set_ylabel("Accuracy CV tốt nhất trong các cấu hình khả thi")
    zoom.set_title("Vùng gần kết quả cuối", loc="left", fontweight="bold")
    zoom.legend(loc="lower right", frameon=True, facecolor="white", framealpha=1.0, fontsize=8.5)
    fig.suptitle("Lịch sử tìm kiếm", color=INK, fontsize=17, fontweight="bold")
    save_figure(fig, path)


def tradeoff(primary, summary, path):
    fig, (overview, zoom) = plt.subplots(
        1, 2, figsize=(9.8, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]},
    )
    limit = summary["design"]["support_limit"]
    baseline = summary["methods"]["baseline"]["winner"]
    selected = summary["selected"]
    for axis in (overview, zoom):
        axis.axvline(limit, color="#79899A", linewidth=1.15, linestyle="--", label="Ngưỡng 65%")
        for method, rows in primary.items():
            axis.scatter([float(row["support_ratio_max"]) for row in rows],
                         [float(row["cv_accuracy_mean"]) for row in rows],
                         s=23, alpha=0.58, color=COLORS[method], label=NAMES[method])
        axis.scatter(baseline["support_ratio_max"], baseline["cv_accuracy_mean"],
                     marker="s", s=44, color=COLORS["baseline"], label=NAMES["baseline"], zorder=5)
        axis.scatter(selected["support_ratio_max"], selected["cv_accuracy_mean"],
                     marker="*", s=181, color=INK, edgecolors="white", linewidths=0.9,
                     label="Cấu hình chọn", zorder=6)
        style_axis(axis)
        axis.set_xlabel("Tỷ lệ véc-tơ hỗ trợ lớn nhất trong CV")
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    overview.set_title("Tất cả cấu hình", loc="left", fontweight="bold")
    overview.set_ylabel("Accuracy CV trung bình")
    zoom.set_title("Vùng accuracy cao", loc="left", fontweight="bold")
    zoom.set_xlim(max(0.0, min(baseline["support_ratio_max"], selected["support_ratio_max"]) - 0.08),
                  max(limit, baseline["support_ratio_max"], selected["support_ratio_max"]) + 0.04)
    zoom.set_ylim(min(baseline["cv_accuracy_mean"], selected["cv_accuracy_mean"]) - 0.008,
                  max(baseline["cv_accuracy_mean"], selected["cv_accuracy_mean"]) + 0.003)
    zoom.legend(loc="lower right", frameon=True, facecolor="white", framealpha=1.0, fontsize=7.8)
    fig.suptitle("Độ chính xác và tỷ lệ véc-tơ hỗ trợ", color=INK, fontsize=17, fontweight="bold")
    save_figure(fig, path)


def test_confusion(summary, path):
    matrix = np.array(summary["test"]["selected"]["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(5.75, 5.15), layout="constrained")
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max(), interpolation="nearest")
    for row, column in zip(*np.nonzero(matrix), strict=True):
        value = matrix[row, column]
        ink = "white" if value > matrix.max() / 2 else "#B95628"
        axis.text(column, row, str(value), ha="center", va="center", color=ink, fontweight="bold")
    axis.set_xticks(range(10))
    axis.set_yticks(range(10))
    axis.set_xlabel("Nhãn dự đoán")
    axis.set_ylabel("Nhãn thật")
    axis.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    axis.grid(which="minor", color="#C7D9E6", linewidth=0.6)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.spines[:].set_visible(False)
    total = int(matrix.sum())
    correct = int(np.trace(matrix))
    axis.set_title(f"Ma trận nhầm lẫn trên tập test\n{correct}/{total} dự đoán đúng, ô trống = 0",
                   loc="left", color=INK, fontweight="bold", linespacing=1.45, fontsize=14)
    save_figure(fig, path)


def make_figures():
    with (ROOT / "results" / "trials.csv").open(newline="", encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "font.size": 9.5})
    primary = primary_trials(trials, summary)
    convergence(primary, summary, output / "convergence.png")
    tradeoff(primary, summary, output / "tradeoff.png")
    test_confusion(summary, output / "confusion_matrix.png")


if __name__ == "__main__":
    make_figures()
