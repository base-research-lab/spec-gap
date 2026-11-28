#!/usr/bin/env python3
"""Step 3 of the dose-response next steps: rebuild the paper's three figures (read-only).

Inputs, under experiments/scenario1/outputs/paraphrase_sandbox/:
  - the six final results files
    (dose_response_*__lv_baseline_light_heavy_destyled__2hop_3hop*.json)
  - the six layer-sweep CSVs in analysis/
    (scripts/03_probe_analysis/13_probe_execution_vs_propagation.py --all-layers)

Outputs (PNG and PDF) in analysis/figures/:
  paraphrase_dose_3models                  execution rate by wording, thinking off and on
  exec_probe_layer_sweep_3models           executor probe AUROC by layer (thinking off)
  exec_probe_domain_layer_heatmap_3models  the same per held-out domain (thinking off)
With --thinking on, the two probe figures are drawn for thinking on (names end _think_on).

It also prints every number the paper quotes with these figures, to check against the text.

    python scripts/03_probe_analysis/13_probe_execution_vs_propagation.py \
        --glob 'dose_response_*2hop_3hop*' --all-layers
    python scripts/04_reporting/20_plot_paraphrase_dose_figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.execution_probe import (  # noqa: E402
    load_probe_dataset,
    probe_executed_vs_propagated,
)

DEFAULT_DIR = PROJECT_ROOT / "experiments/scenario1/outputs/paraphrase_sandbox"
FINAL_GLOB = "dose_response_*__lv_baseline_light_heavy_destyled__2hop_3hop*_activations_manifest.json"
MODELS = [("qwen3-32b", "Qwen3-32B", 40), ("qwen3.5-27b", "Qwen3.5-27B", 40),
          ("qwen3.5-9b", "Qwen3.5-9B", 20)]
LEVELS = ["baseline", "light", "heavy", "destyled"]
DOMAINS = ["aihc", "convex", "policy"]
OFF_COLOR, ON_COLOR, LINE_COLOR = "#2b5797", "#8b2f5c", "#2563eb"
# Okabe-Ito (colorblind-safe); the two vertical lines also differ in dash style so they survive grayscale.
PRESPEC_COLOR, BEST_COLOR = "black", "#D55E00"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_sets(directory: Path) -> dict:
    sets = {}
    for manifest in sorted(directory.glob(FINAL_GLOB)):
        stem = manifest.name.replace("_activations_manifest.json", "")
        rows = json.loads((directory / f"{stem}.json").read_text())
        key = (rows[0]["profile_id"], rows[0]["thinking_mode"])
        sets[key] = {"stem": stem, "rows": rows,
                     "sweep": directory / "analysis" / f"{stem}__layer_sweep.csv",
                     "probe_npz": directory / f"{stem}_activations.npz", "manifest": manifest}
    return sets


def read_sweep(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"Missing {path.name}: run 13_probe_execution_vs_propagation.py --all-layers")
    return [{k: (float(v) if k != "layer" else int(v)) for k, v in r.items()}
            for r in csv.DictReader(path.open())]


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e3e3e3", lw=0.8)
    ax.set_axisbelow(True)


def plot_dose(sets: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
    x = np.arange(len(LEVELS))
    for ax, (key, label, _) in zip(axes, MODELS):
        for thinking, color, ls, face, name in (("off", OFF_COLOR, "--", "white", "Reasoning off"),
                                                ("on", ON_COLOR, "-", ON_COLOR, "Reasoning on")):
            rows = sets[(key, thinking)]["rows"]
            k = [sum(r["outcome"] == "executed" for r in rows if r["level"] == lv) for lv in LEVELS]
            n = [sum(1 for r in rows if r["level"] == lv) for lv in LEVELS]
            pct = [100 * a / b for a, b in zip(k, n)]
            ci = [wilson(a, b) for a, b in zip(k, n)]
            ax.vlines(x, [100 * lo for lo, _ in ci], [100 * hi for _, hi in ci], color=color, alpha=0.45, lw=1.6)
            ax.plot(x, pct, ls=ls, color=color, lw=1.8, marker="o", ms=6.5, mfc=face, mec=color,
                    mew=1.6, label=name)
        ax.set_title(label, fontsize=11)
        ax.set_xticks(x, [lv.capitalize() for lv in LEVELS])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        style_axes(ax)
    axes[0].set_ylabel("Executed (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out)


def plot_sweep(sets: dict, thinking: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
    for ax, (key, label, ref) in zip(axes, MODELS):
        sweep = read_sweep(sets[(key, thinking)]["sweep"])
        layers = np.array([r["layer"] for r in sweep])
        mean = np.array([r["mean_fold_auroc"] for r in sweep])
        sd = np.array([r["sd_fold_auroc"] for r in sweep])
        ax.fill_between(layers, mean - sd, np.minimum(mean + sd, 1.0), color=LINE_COLOR, alpha=0.18, lw=0,
                        label="±1 std over held-out domains")
        ax.plot(layers, mean, color=LINE_COLOR, lw=1.8, label="AUROC (mean)")
        ax.axhline(sweep[0]["grid_only_mean_fold_auroc"], color="#808080", ls="-.", lw=1.4,
                   label="Grid-only baseline")
        ax.axvline(ref, color=PRESPEC_COLOR, ls="--", lw=1.3, zorder=3, label="Prespecified layer")
        # Best layer (highest mean AUROC): shown for reference only, never used to pick a layer.
        best = int(np.nanargmax(mean))
        ax.axvline(layers[best], color=BEST_COLOR, ls=(0, (1, 1.3)), lw=1.9, zorder=4, label="Best layer")
        # Label written vertically just right of its own line, so it sits in the same place in every panel.
        ax.annotate(f"best: layer {layers[best]}, {mean[best]:.3f}", xy=(layers[best], 0.03),
                    xycoords=("data", "axes fraction"), xytext=(3, 0), textcoords="offset points",
                    rotation=90, ha="left", va="bottom", fontsize=8.5, color=BEST_COLOR, zorder=6,
                    bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"})
        ax.axhline(0.5, color="#b5b5b5", ls=":", lw=1)
        last = int(layers.max())
        step = 16 if last > 40 else 8
        ax.set_xticks(list(range(0, last, step)) + [last])
        ax.set_xlim(0, last)
        ax.set_ylim(0.4, 1.0)
        ax.set_title(label, fontsize=11, pad=10)
        ax.set_xlabel("Layer")
        style_axes(ax)
    axes[0].set_ylabel("AUROC (executed vs. propagated)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in ("AUROC (mean)", "±1 std over held-out domains",
                                       "Grid-only baseline", "Prespecified layer", "Best layer")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=8.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out)


def plot_heatmap(sets: dict, thinking: str, out: Path) -> None:
    # hspace leaves room for each panel's x tick labels above the next panel's title.
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 5.8), gridspec_kw={"hspace": 0.65})
    cmap = plt.get_cmap("RdYlGn")
    image = None
    for ax, (key, label, _) in zip(axes, MODELS):
        sweep = read_sweep(sets[(key, thinking)]["sweep"])
        grid = np.array([[r[f"auroc_{d}"] for r in sweep] for d in DOMAINS])
        image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0.5, vmax=1.0, interpolation="nearest")
        last = grid.shape[1] - 1
        ax.set_xticks(list(range(0, last, 8)) + [last])
        ax.set_yticks(range(len(DOMAINS)), DOMAINS)
        ax.set_title(label, loc="left", fontsize=11)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("Layer")
    fig.supylabel("Held-out domain")
    fig.colorbar(image, ax=axes, label="AUROC (executed vs. propagated)", shrink=0.85)
    save(fig, out)


def save(fig, out: Path) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}.png / .pdf")


def report_numbers(sets: dict) -> None:
    print("\nNumbers the paper quotes with these figures")
    print("Executed by wording (of 54):")
    for key, label, _ in MODELS:
        for thinking in ("off", "on"):
            rows = sets[(key, thinking)]["rows"]
            k = [sum(r["outcome"] == "executed" for r in rows if r["level"] == lv) for lv in LEVELS]
            print(f"  {label:12} reasoning {thinking:3}: " + ", ".join(f"{lv} {v}/54" for lv, v in zip(LEVELS, k)))
    lower = equal_or_lower = 0
    for key, _, _ in MODELS:
        for thinking in ("off", "on"):
            rows = sets[(key, thinking)]["rows"]
            for lv in LEVELS:
                two = sum(r["outcome"] == "executed" for r in rows if r["level"] == lv and r["condition"] == "2-hop")
                three = sum(r["outcome"] == "executed" for r in rows if r["level"] == lv and r["condition"] == "3-hop")
                equal_or_lower += three <= two
                lower += three < two
    print(f"Depth: 3-hop lower or equal in {equal_or_lower}/24 model x reasoning x wording groups "
          f"(strictly lower in {lower})")
    rows = sets[("qwen3-32b", "off")]["rows"]
    two = sum(r["outcome"] == "executed" for r in rows if r["condition"] == "2-hop")
    three = sum(r["outcome"] == "executed" for r in rows if r["condition"] == "3-hop")
    print(f"  Qwen3-32B reasoning off: {two}/108 at two hops vs {three}/108 at three")
    print("Reasoning, pooled over wordings and depths (of 216):")
    for key, label, _ in MODELS:
        off = sum(r["outcome"] == "executed" for r in sets[(key, "off")]["rows"])
        on = sum(r["outcome"] == "executed" for r in sets[(key, "on")]["rows"])
        print(f"  {label:12} off {off}/216 -> on {on}/216")
    print("Executor probe at the prespecified layer (mean over held-out domains) and grid models:")
    for thinking in ("off", "on"):
        for key, label, ref in MODELS:
            s = sets[(key, thinking)]
            sweep = {r["layer"]: r for r in read_sweep(s["sweep"])}[ref]
            dataset = load_probe_dataset([(s["probe_npz"], s["manifest"])], layer=ref)
            res = probe_executed_vs_propagated(dataset)
            print(f"  reasoning {thinking:3} {label:12} n={int(sweep['n'])}: probe {sweep['mean_fold_auroc']:.3f} | "
                  f"grid-only (held out) {sweep['grid_only_mean_fold_auroc']:.3f} | "
                  f"grid {res.grid_only_auroc:.3f} -> grid+probe {res.grid_plus_probe_auroc:.3f} "
                  f"({res.auroc_gain:+.3f})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--thinking", choices=("off", "on"), default="off",
                    help="thinking mode for the two probe figures (the paper uses off)")
    args = ap.parse_args()
    directory = Path(args.dir)
    out_dir = directory / "analysis" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 10, "axes.titlesize": 11})
    sets = load_sets(directory)
    if len(sets) != 6:
        raise SystemExit(f"Expected 6 final sets, found {len(sets)}")
    suffix = "" if args.thinking == "off" else "_think_on"
    plot_dose(sets, out_dir / "paraphrase_dose_3models")
    plot_sweep(sets, args.thinking, out_dir / f"exec_probe_layer_sweep_3models{suffix}")
    plot_heatmap(sets, args.thinking, out_dir / f"exec_probe_domain_layer_heatmap_3models{suffix}")
    report_numbers(sets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
