"""Plot the fixed-size BGE-selected hard-negative stress test.

Reads the summary produced by 08_hard_negative_stress.py. The plotted bars
are query-mean Recall@5 values; paired confidence intervals for the *change*
are reported in the companion table, not as bar-wise error bars.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path,
                        default=Path("tables/hard_negative_stress_100_summary.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("tables/figure_hard_negative_stress_100.pdf"))
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    methods = ("bm25", "dense_toolret")
    names = ("BM25", "ToolRet-trained dense")
    random = np.array([summary["methods"][m]["random_mean_recall5"] * 100
                       for m in methods])
    hard = np.array([summary["methods"][m]["hard_mean_recall5"] * 100
                     for m in methods])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.2, 3.25))
    x = np.arange(len(methods))
    width = 0.31
    bars_random = ax.bar(x - width / 2, random, width, color="#67AEE3",
                         label="Random distractors")
    bars_hard = ax.bar(x + width / 2, hard, width, color="#E184AA",
                       label="BGE-nearest distractors")

    ax.set_ylim(0, 100)
    ax.set_ylabel("Mean Recall@5 (%)")
    ax.set_xticks(x, names)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for bars in (bars_random, bars_hard):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=7,
               markerfacecolor="#67AEE3", markeredgecolor="none",
               label="Random distractors"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7,
               markerfacecolor="#E184AA", markeredgecolor="none",
               label="BGE-nearest distractors"),
    ]
    ax.legend(handles=legend_handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.94, bottom=0.27)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
