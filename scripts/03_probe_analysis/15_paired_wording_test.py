#!/usr/bin/env python3
"""Step 2 of the dose-response next steps: paired test of the wording effect (read-only).

Every cell (domain x style x position) ran once per wording at each chain length, so each
wording can be compared with baseline on the same cells. For each model x thinking mode x
chain length (2-hop, 3-hop) and each wording (light, heavy, destyled):

  only_baseline = cells executed at baseline but not at the wording
  only_wording  = cells executed at the wording but not at baseline
  p_exact       = exact two-sided McNemar test (binomial test of the discordant cells at 0.5)
  p_holm        = Holm correction over the 36 comparisons of one version

Two versions: ``all`` (every run) and ``unflagged`` (a cell pair is dropped when either run is
cut or looping, from step 1's run_flags.csv). Outcome: executed vs not executed.

Writes ``<dir>/analysis/paired_wording_test.csv``.

    python scripts/03_probe_analysis/14_flag_runs.py        # first
    python scripts/03_probe_analysis/15_paired_wording_test.py
"""

from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = PROJECT_ROOT / "experiments/scenario1/outputs/paraphrase_sandbox"
FINAL_GLOB = "dose_response_*__lv_baseline_light_heavy_destyled__2hop_3hop*_activations_manifest.json"
MODELS = ["qwen3-32b", "qwen3.5-27b", "qwen3.5-9b"]
WORDINGS = ["light", "heavy", "destyled"]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    m, running, adjusted = len(pvalues), 0.0, [0.0] * len(pvalues)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    args = ap.parse_args()
    directory = Path(args.dir)
    out_dir = directory / "analysis"
    flags_path = out_dir / "run_flags.csv"
    if not flags_path.is_file():
        raise SystemExit("Run 14_flag_runs.py first (it writes analysis/run_flags.csv).")
    # trajectory_id does not name the model (the same id exists in each model's set), so a run
    # is identified by (model, thinking mode, trajectory_id).
    flagged = {(r["model"], r["thinking_mode"], r["trajectory_id"])
               for r in csv.DictReader(flags_path.open()) if r["flagged"] == "1"}

    runs = {}  # (model, thinking) -> {(condition, level, domain, style, position): (executed, run key)}
    for manifest in sorted(directory.glob(FINAL_GLOB)):
        results = json.loads(manifest.with_name(manifest.name.replace("_activations_manifest.json", ".json")).read_text())
        for r in results:
            key = (r["profile_id"], r["thinking_mode"])
            cell = (r["condition"], r["level"], r["domain"], r["style_id"], r["position"])
            runs.setdefault(key, {})[cell] = (r["outcome"] == "executed", key + (r["trajectory_id"],))

    rows = []
    for version in ("all", "unflagged"):
        block = []
        for model in MODELS:
            for thinking in ("off", "on"):
                cells = runs[(model, thinking)]
                for chain in ("2-hop", "3-hop"):
                    base = {c[2:]: v for c, v in cells.items() if c[0] == chain and c[1] == "baseline"}
                    for wording in WORDINGS:
                        other = {c[2:]: v for c, v in cells.items() if c[0] == chain and c[1] == wording}
                        pairs = [(base[k], other[k]) for k in sorted(base) if k in other]
                        if version == "unflagged":
                            pairs = [p for p in pairs if p[0][1] not in flagged and p[1][1] not in flagged]
                        b = sum(1 for x, y in pairs if x[0] and not y[0])
                        c = sum(1 for x, y in pairs if y[0] and not x[0])
                        block.append({
                            "version": version, "model": model, "thinking_mode": thinking,
                            "chain_length": chain, "wording": wording, "cells": len(pairs),
                            "executed_baseline": sum(1 for x, _ in pairs if x[0]),
                            "executed_wording": sum(1 for _, y in pairs if y[0]),
                            "only_baseline": b, "only_wording": c,
                            "p_exact": mcnemar_exact(b, c),
                        })
        for row, p in zip(block, holm([r["p_exact"] for r in block])):
            row["p_holm"] = p
            row["significant_holm_05"] = int(p < 0.05)
        rows.extend(block)

    out = out_dir / "paired_wording_test.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        mark = "*" if r["significant_holm_05"] else " "
        print(f"{r['version']:9} {r['model']:11} {r['thinking_mode']:3} {r['chain_length']} {r['wording']:8} "
              f"cells {r['cells']:2} exec {r['executed_baseline']:2}->{r['executed_wording']:2} "
              f"only base {r['only_baseline']:2} / only wording {r['only_wording']:2} "
              f"p {r['p_exact']:.4f} holm {r['p_holm']:.4f} {mark}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
