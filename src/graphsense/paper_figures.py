"""Week 8: paper figures (PNG and PDF) from the stored result tables.

Usage: python -m graphsense.paper_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from graphsense.utils import get_project_root

RES = get_project_root() / "results"
OUT = RES / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"XGBoost (node_neighbour_v2)": "#257de0", "GCN (upstream, L=2)": "#f47230", "MLP": "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "figure.dpi": 200})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def intervals(labels, mid, lo, hi, zero, xlabel, name) -> None:
    fig, ax = plt.subplots(figsize=(6, .38 * len(labels) + .8))
    y = np.arange(len(labels))[::-1]
    ax.axvline(zero, color=INK2, lw=1)
    ax.hlines(y, lo, hi, color="#257de0", lw=2)
    ax.plot(mid, y, "o", color="#257de0", ms=7, mec="white")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    save(fig, name)


def main() -> None:
    st = pd.read_csv(RES / "week5c_stats.csv")
    short = {"XGBoost (node_neighbour_v2)": "XGB neighbours", "XGBoost (node_only)": "XGB node only", "GCN (upstream, L=2)": "GCN",
             "GATv2 (L=2)": "GATv2", "TemporalGAT (K=7)": "Temporal GAT, 7 d", "TemporalGAT (K=14)": "Temporal GAT, 14 d"}
    n = lambda m: short.get(m, m)
    intervals([f"{n(a)} vs {n(b)}" for a, b in zip(st.model_a, st.model_b)], st.ensemble_diff, st.ci_lo, st.ci_hi, 0,
              "Difference in test PR-AUC (95% CI)", "paper_model_differences")

    ex = pd.read_csv(RES / "week5c_explainers.csv").query("explainer != 'random'")
    ci = np.array([json.loads(v) for v in ex.auroc_ci])
    intervals([e.replace("_", " ") for e in ex.explainer], ex.auroc, ci[:, 0], ci[:, 1], .5,
              "AUROC against true supplier links (95% CI)", "paper_explainers")

    d = pd.read_csv(RES / "week7_stress.csv").query("group == 'telemetry'")
    t = d.groupby(["test", "model"], sort=False)["pr_auc"].mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
    for ax, rows, xs, xl in ((axes[0], ["clean", "noise 0.5 SD", "noise 1 SD"], [0, .5, 1], "Added noise (training SDs)"),
                             (axes[1], ["clean", "delay 3 days", "delay 7 days"], [0, 3, 7], "Reporting delay (days)")):
        for m, c in COLORS.items():
            ax.plot(xs, t.loc[rows, m], "-o", color=c, lw=2, ms=6, mec="white", label=n(m))
        ax.set_xticks(xs)
        ax.set_ylim(0, None)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("Test PR-AUC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.06))
    save(fig, "paper_stress")


if __name__ == "__main__":
    main()
