"""
Plots for the Door 15 submission:
  1. RMSE comparison bar chart (all models)
  2. Ablation bar chart (table contribution)

Usage:
    .venv/bin/python 05_plot.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")

PALETTE = {
    "tabpfnrel":           "#2B7A78",
    "tabpfnrel_v2":        "#1A5C5A",
    "flat_tabpfn":         "#6DBCBB",
    "xgboost_manual":      "#E07A5F",
    "persistence":         "#BBBBBB",
    "constant_per_entity": "#CCCCCC",
    "constant_global":     "#DDDDDD",
}

LABELS = {
    "tabpfnrel":           "TabPFN-Rel V1\n(annual PDSI)",
    "tabpfnrel_v2":        "TabPFN-Rel V2\n(monthly PDSI)",
    "flat_tabpfn":         "Flat TabPFN\n(manual features)",
    "xgboost_manual":      "XGBoost\n(manual features)",
    "persistence":         "Persistence\n(last year)",
    "constant_per_entity": "Constant\nper county",
    "constant_global":     "Global\nconstant",
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def plot_comparison():
    data = load_json(RESULTS_DIR / "all_baselines.json")
    order = [
        "tabpfnrel",
        "tabpfnrel_v2",
        "flat_tabpfn",
        "xgboost_manual",
        "persistence",
        "constant_per_entity",
        "constant_global",
    ]
    models = [k for k in order if data.get(k) is not None]
    scores = [data[k] for k in models]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [PALETTE.get(m, "#AAAAAA") for m in models]
    bars = ax.bar(range(len(models)), scores, color=colors, edgecolor="white", linewidth=0.8, zorder=3)

    # Annotate bars
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.3,
            f"{val:.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABELS.get(m, m) for m in models], fontsize=9)
    ax.set_ylabel("RMSE (bu/acre)", fontsize=10)
    ax.set_title("US County Corn Yield Prediction — RMSE by Model", fontsize=11, pad=10)
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out = RESULTS_DIR / "comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_ablation():
    data = load_json(RESULTS_DIR / "ablation.json")

    conditions = ["full_schema", "no_climate", "no_history"]
    labels = [
        "Full schema\n(yields + climate)",
        "No climate\n(yields only)",
        "No history\n(entity only)",
    ]
    raw = [data[c] for c in conditions]
    colors = ["#2B7A78", "#6DBCBB", "#E07A5F"]

    # Drop None conditions
    valid = [(lbl, v, c) for lbl, v, c in zip(labels, raw, colors) if v is not None]
    labels_v = [x[0] for x in valid]
    scores_v = [x[1] for x in valid]
    colors_v = [x[2] for x in valid]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(len(labels_v)), scores_v, color=colors_v, edgecolor="white", linewidth=0.8, zorder=3)

    for bar, val in zip(bars, scores_v):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.2,
            f"{val:.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    # Delta annotations (relative to full schema)
    baseline = scores_v[0]
    for i in range(1, len(scores_v)):
        delta = scores_v[i] - baseline
        ax.annotate(
            f"+{delta:.2f}",
            xy=(i, scores_v[i] / 2),
            ha="center", va="center",
            fontsize=8, color="white", fontweight="bold",
        )

    ax.set_xticks(range(len(labels_v)))
    ax.set_xticklabels(labels_v, fontsize=8.5)
    ax.set_ylabel("RMSE (bu/acre)", fontsize=10)
    ax.set_title("Ablation: Contribution of Each Relational Table", fontsize=11, pad=10)
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    # Note if no_history was skipped
    if data.get("no_history") is None:
        ax.text(0.98, 0.04, "No-history condition: insufficient features",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#888888")

    fig.tight_layout()
    out = RESULTS_DIR / "ablation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_comparison()
    plot_ablation()
    print("Done.")
