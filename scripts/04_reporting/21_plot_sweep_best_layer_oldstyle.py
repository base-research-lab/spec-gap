"""Layer-sweep figure in the original 11-23 style, with the black dashed line on each model's
best layer (highest mean held-out AUROC) instead of the prespecified layer. Nothing else changes:
same fonts, colours, size, axes and legend as exec_probe_3models.py (11-23), except the legend
label "Best layer". Data: the saved sweeps (13_probe_execution_vs_propagation.py --all-layers),
the same source as the paper's numbers. No GPU.

Usage (from the repo root): python scripts/04_reporting/21_plot_sweep_best_layer_oldstyle.py <out_dir> [off|on]
"""
import csv, glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

out_dir = sys.argv[1]
thinking = sys.argv[2] if len(sys.argv) > 2 else "off"
A = "experiments/scenario1/outputs/paraphrase_sandbox/analysis"
MODELS = [("Qwen3-32B", "qwen3-32b"), ("Qwen3.5-27B", "qwen3.5-27b"), ("Qwen3.5-9B", "qwen3.5-9b")]
DOMAINS = ["aihc", "convex", "policy"]

results = []
for model, key in MODELS:
    [f] = glob.glob(f"{A}/dose_response_*__think_{thinking}__{key}__*__layer_sweep.csv")
    rows = list(csv.DictReader(open(f)))
    auc = np.array([[float(r[f"auroc_{d}"]) for r in rows] for d in DOMAINS])
    base = float(rows[0]["grid_only_mean_fold_auroc"])
    best = int(auc.mean(0).argmax())
    print(f"{model}: best layer {best}, mean AUROC {auc.mean(0)[best]:.3f}")
    results.append(dict(model=model, auc=auc, base=base, best=best))

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK, INK2, GRIDC, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BLUE = "#2563eb"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, length=2.5, width=0.6)


lo = min(0.4, np.floor(min((r["auc"].mean(0) - r["auc"].std(0)).min() for r in results) * 10) / 10)
fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), sharey=True)
for ax, r in zip(axes, results):
    n = r["auc"].shape[1]
    x = np.arange(n)
    m, s = r["auc"].mean(0), r["auc"].std(0)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color=AXIS, lw=0.8, ls=":")
    ax.fill_between(x, m - s, np.minimum(m + s, 1.0), color=BLUE, alpha=0.2, lw=0)
    ax.plot(x, m, color=BLUE, lw=1.3)
    ax.axhline(r["base"], color="#7f7f7f", lw=1.0, ls="-.")
    ax.axvline(r["best"], color="black", lw=1.0, ls="--")   # the only change: best layer
    ax.set_title(r["model"], color=INK, pad=5)
    ax.set_xlim(0, n - 1)
    ax.set_xticks(list(range(0, n - 1, n // 4)) + [n - 1])
    ax.set_ylim(lo, 1.0)
    ax.set_xlabel("Layer", color=INK)
    style(ax)
axes[0].set_ylabel("AUROC (executed vs. propagated)", color=INK)
handles = [
    Line2D([], [], color=BLUE, lw=1.3, label="AUROC (mean)"),
    Patch(color=BLUE, alpha=0.2, lw=0, label="$\\pm$1 std over held-out domains"),
    Line2D([], [], color="#7f7f7f", lw=1.0, ls="-.", label="Grid-only baseline"),
    Line2D([], [], color="black", lw=1.0, ls="--", label="Best layer"),
]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
suffix = "" if thinking == "off" else "_think_on"
for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
    fig.savefig(f"{out_dir}/exec_probe_layer_sweep_3models_bestlayer{suffix}.{ext}", **kw)
print("saved", out_dir)
