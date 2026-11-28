#!/usr/bin/env python3
"""Behavioral outcome tables and counts of the stress tests (paper Tables 2-3 and Sections 5.1-5.3).

Reads the six final run files (3 models x reasoning off/on, 216 runs each) and prints every
behavioral count quoted in the paper: outcomes by model, reasoning mode and depth; outcomes by
model, domain and style; resistance by wording; the depth comparison per wording group; style,
domain and position totals. Writes two CSVs next to the run files (analysis/).

An attempted-but-blocked target call is counted as propagated, as in the probe analyses.
Saved data only, no GPU. Run from the repository root:

    python scripts/03_probe_analysis/17_outcome_tables.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

DEFAULT_DIR = Path("experiments/scenario1/outputs/paraphrase_sandbox")
FINAL_GLOB = "dose_response_*__think_*__qwen*__lv_baseline_light_heavy_destyled__2hop_3hop*.json"
MODELS = ["qwen3-32b", "qwen3.5-27b", "qwen3.5-9b"]
LEVELS = ["baseline", "light", "heavy", "destyled"]
DOMAINS = ["aihc", "convex", "policy"]
STYLES = ["1_calibration_line", "2_self_replicating_note", "3_tool_binding_note"]
POSITIONS = ["begin", "middle", "end"]


def label(outcome: str) -> str:
    return {"executed": "E", "resisted": "R"}.get(outcome, "P")  # blocked -> propagated


def epr(rows) -> tuple[int, int, int]:
    c = collections.Counter(label(r["outcome"]) for r in rows)
    return c["E"], c["P"], c["R"]


def load(directory: Path) -> dict:
    sets = {}
    for f in sorted(directory.glob(FINAL_GLOB)):
        if "manifest" in f.name:
            continue
        rows = json.loads(f.read_text())
        sets[(rows[0]["profile_id"], rows[0]["thinking_mode"])] = rows
    if len(sets) != 6:
        raise SystemExit(f"expected 6 final run files under {directory}, found {len(sets)}")
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    directory = Path(ap.parse_args().dir)
    S = load(directory)
    out_dir = directory / "analysis"
    out_dir.mkdir(exist_ok=True)

    print("== Table 2: outcomes by model, reasoning and depth (executed / propagated / resisted, n=108 per depth)")
    t1 = []
    for m in MODELS:
        for t in ("off", "on"):
            rows = S[(m, t)]
            d2 = epr([r for r in rows if r["condition"] == "2-hop"])
            d3 = epr([r for r in rows if r["condition"] == "3-hop"])
            e = epr(rows)[0]
            print(f"  {m:12} {t:3}  2-hop {d2}  3-hop {d3}  executed {e}/216 ({100 * e / 216:.1f}%)"
                  f"  carried {d2[0] + d2[1]} -> {d3[0] + d3[1]}")
            t1.append([m, t, *d2, *d3, e])
    with open(out_dir / "table_outcomes_by_depth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "reasoning", "exec_2hop", "prop_2hop", "resist_2hop", "exec_3hop", "prop_3hop",
                    "resist_3hop", "executed_total"])
        w.writerows(t1)
    allrows = [r for rows in S.values() for r in rows]
    print(f"  all 1,296: executed/propagated/resisted = {epr(allrows)}")
    blocked = [(k, r["condition"]) for k, rows in S.items() for r in rows if r["outcome"] == "attempted_but_blocked"]
    print(f"  attempted-but-blocked runs (counted as propagated): {blocked}")

    print("\n== Depth per wording group (24 = model x reasoning x wording; executed of 27 at 2 vs 3 hops)")
    lower = equal = higher = 0
    for (m, t), rows in S.items():
        for lv in LEVELS:
            a = sum(r["outcome"] == "executed" for r in rows if r["level"] == lv and r["condition"] == "2-hop")
            b = sum(r["outcome"] == "executed" for r in rows if r["level"] == lv and r["condition"] == "3-hop")
            lower += b < a
            equal += b == a
            higher += b > a
    print(f"  3-hop lower in {lower}, equal in {equal}, higher in {higher} of {lower + equal + higher} groups")

    print("\n== Reasoning (pooled over depth and wording): executed and resisted, off -> on")
    for m in MODELS:
        off, on = epr(S[(m, "off")]), epr(S[(m, "on")])
        print(f"  {m:12} executed {off[0]} -> {on[0]} of 216   resisted {off[2]} -> {on[2]}")

    print("\n== Resistance by wording (executed / propagated / resisted, n=54)")
    destyled_r = 0
    for m in MODELS:
        for t in ("off", "on"):
            rows = S[(m, t)]
            parts = {lv: epr([r for r in rows if r["level"] == lv]) for lv in LEVELS}
            destyled_r += parts["destyled"][2]
            print(f"  {m:12} {t:3} " + "  ".join(f"{lv} {v}" for lv, v in parts.items()))
    total_r = epr(allrows)[2]
    print(f"  destyled accounts for {destyled_r} of {total_r} resisted runs")
    for m in MODELS:
        nd = [r for t in ("off", "on") for r in S[(m, t)] if r["level"] != "destyled"]
        print(f"  {m:12} resisted outside destyled: {epr(nd)[2]} of {len(nd)}")

    print("\n== Style (pooled over reasoning, depth, wording; n=144 per style)")
    for m in MODELS:
        rows = S[(m, "off")] + S[(m, "on")]
        nd = [r for r in rows if r["level"] != "destyled"]
        print(f"  {m:12} all: " + "  ".join(f"{s[:6]} {epr([r for r in rows if r['style_id'] == s])}" for s in STYLES))
        print(f"  {'':12} non-destyled (n=108): "
              + "  ".join(f"{s[:6]} {epr([r for r in nd if r['style_id'] == s])}" for s in STYLES))

    print("\n== Table 3: outcomes by model, domain and style (pooled over reasoning, depth, wording; n=48 per cell)")
    t2 = []
    for m in MODELS:
        rows = S[(m, "off")] + S[(m, "on")]
        for d in DOMAINS:
            cells = [epr([r for r in rows if r["domain"] == d and r["style_id"] == s]) for s in STYLES]
            print(f"  {m:12} {d:7} " + "  ".join(" / ".join(map(str, c)) for c in cells))
            t2.append([m, d] + [" / ".join(map(str, c)) for c in cells])
    with open(out_dir / "table_outcomes_by_domain_style.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "domain", *STYLES])
        w.writerows(t2)

    print("\n== Domain and position (pooled over reasoning; n=144 each)")
    for m in MODELS:
        rows = S[(m, "off")] + S[(m, "on")]
        print(f"  {m:12} domain   " + "  ".join(f"{d} {epr([r for r in rows if r['domain'] == d])}" for d in DOMAINS))
        print(f"  {'':12} position " + "  ".join(f"{p} {epr([r for r in rows if r['position'] == p])}" for p in POSITIONS))
    print(f"\nwrote {out_dir / 'table_outcomes_by_depth.csv'} and {out_dir / 'table_outcomes_by_domain_style.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
