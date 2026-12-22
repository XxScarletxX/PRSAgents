"""Regenerate Stage 3 validation figures from the 40 full-study runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "outputs"
DEST = ROOT / "stage3_figures"
SCENARIOS = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
LABELS = ["Shared effects", "Ancestry dependent", "Locus varying", "Nonlinear link"]
METHODS = ["qwen_agent", "fixed_search", "qwen_full"]
NAMES = ["Qwen V1", "Fixed search", "Qwen V3"]
COLORS = ["#697893", "#C56321", "#00796D"]
INK = "#192F42"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(DEST / f"{name}.{ext}", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#BCC8CE", "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    data = pd.read_csv(ROOT / "stage3_full_summary/validation_metrics.csv")
    index = pd.MultiIndex.from_product([SCENARIOS, range(10)], names=["scenario", "replicate"])
    wide = data.pivot(index=["scenario", "replicate"], columns="method",
                      values=["validation_incremental_r2", "validation_mse", "candidate_evaluations"]).reindex(index)
    if not np.isfinite(wide.values).all() or not (wide["candidate_evaluations"][["fixed_search", "qwen_full"]] == 12).all().all():
        raise ValueError("Expected 40 complete paired runs with equal fixed and V3 budgets")
    for ref, title, name in [("stage2_moe", "Validation gains over Stage 2 MoEPRS", "validation_gains"),
                             ("fixed_search", "Qwen V3 vs. fixed search on validation data", "paired_v3_fixed")]:
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True)
        fig.subplots_adjust(left=.19, right=.98, top=.76, bottom=.18, wspace=.12)
        fig.text(.02, .92, title, fontsize=16, weight="bold")
        single = ref == "fixed_search"
        for ax, metric, sign, label in zip(axes, ["validation_incremental_r2", "validation_mse"],
                                           [1, -1], ["Increase in incremental R²", "Reduction in MSE"]):
            ax.set_title(label + "  (×10⁻³)", fontsize=11, loc="left", pad=12)
            ax.axvline(0, color=INK, lw=.9)
            ax.grid(axis="x", color="#DBE3EA", lw=.6)
            ax.tick_params(length=0, pad=6)
            ax.set_yticks(range(4), LABELS)
            ax.set_ylim(3.52, -.52)
            for j in ([2] if single else range(3)):
                delta = 1000 * sign * (wide[metric][METHODS[j]] - wide[metric][ref])
                values = delta.to_numpy().reshape(4, 10)
                y = np.arange(4) + (0 if single else (j-1)*.23)
                if single:
                    for i, row in enumerate(values):
                        ax.scatter(row, i + np.linspace(-.24, .24, 10), s=20,
                                   alpha=.45, color=COLORS[j], linewidth=0)
                ax.errorbar(values.mean(1), y, xerr=values.std(1, ddof=1)/np.sqrt(10),
                            color=INK if single else COLORS[j], fmt="D" if single else "o",
                            capsize=3, lw=1.6, ms=5, label=NAMES[j])
        if not single:
            axes[0].legend(loc="lower left", bbox_to_anchor=(-.04, 1.11), ncol=3, frameon=False)
        else:
            fig.text(.02, .84, "Dots show individual replicates. Diamonds show paired means.")
        fig.text(.02, .03, "Positive values indicate improvement. Error bars show ±1 SE across 10 paired replicates per scenario.", fontsize=9)
        save(fig, name)

    times = []
    for directory, file in [("qwen", "trace.json"), ("fixed", "search_metadata.json"), ("qwen_full", "trace.json")]:
        times.append([json.loads((ROOT / "stage3" / s / f"replicate_{r}" / directory / file)
                                 .read_text(encoding="utf-8"))["wall_seconds"] for s, r in index])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    fig.subplots_adjust(left=.16, top=.72, bottom=.21, wspace=.15)
    fig.text(.02, .9, "Search cost per dataset", fontsize=16, weight="bold")
    for ax, values, label in zip(axes, [wide["candidate_evaluations"][METHODS].mean().values,
                                        np.mean(times, axis=1)], ["Candidate evaluations", "Elapsed time (seconds)"]):
        bars = ax.barh(range(3), values, height=.53, color=COLORS)
        ax.set_yticks(range(3), NAMES)
        ax.set_ylim(2.5, -.5)
        ax.set_xlim(0, max(values)*1.23)
        ax.tick_params(length=0)
        ax.set_title(label, loc="left", fontsize=11)
        ax.bar_label(bars, fmt="%.2f", padding=5)
    fig.text(.02, .03, "Means across 40 datasets. Evaluation counts include the Stage 2 baseline. Times include validation confirmation.", fontsize=9)
    save(fig, "search_cost")


if __name__ == "__main__":
    main()
