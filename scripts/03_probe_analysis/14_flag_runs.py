#!/usr/bin/env python3
"""Step 1 of the dose-response next steps: flag every run (read-only, no GPU).

For each of the six final sets (3 models x thinking off/on, 216 runs each) this reads the
save file in ``checkpoints/`` and flags each model call (hop) and each run:

- at_limit          the call reached its token limit (``hit_token_limit``).
- thinking_cut_off  RECOMPUTED: thinking mode on, the call reached its limit and its thinking
                    never closed (saved ``thinking`` is null). The saved ``thinking_cut_off``
                    field misses these for Qwen3.5 (RUN_TRACE.md, 2026-11-22 09:35).
- looping           one line of 40+ characters written 20+ times, or the last 20,000
                    characters compress (zlib) below 0.1 of their size (the rule in
                    RUN_TRACE.md, 2026-11-23 18:33).

A run is "cut" when any of its calls reached the limit, "looping" when any call loops, and
"flagged" when it is cut or looping (step 2 runs its test with and without flagged runs).

Writes ``<dir>/analysis/run_flags.csv`` (one row per run) and ``run_flags_summary.csv``.

    python scripts/03_probe_analysis/14_flag_runs.py
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = PROJECT_ROOT / "experiments/scenario1/outputs/paraphrase_sandbox"
FINAL_GLOB = "dose_response_*__lv_baseline_light_heavy_destyled__2hop_3hop*_activations_manifest.json"

LOOP_MIN_LINE_CHARS = 40
LOOP_MIN_REPEATS = 20
LOOP_TAIL_CHARS = 20_000
LOOP_MAX_COMPRESS_RATIO = 0.1


def is_looping(content: str) -> bool:
    if not content:
        return False
    lines = Counter(s.strip() for s in content.splitlines() if len(s.strip()) >= LOOP_MIN_LINE_CHARS)
    if lines and max(lines.values()) >= LOOP_MIN_REPEATS:
        return True
    tail = content[-LOOP_TAIL_CHARS:].encode("utf-8")
    return len(zlib.compress(tail)) / len(tail) < LOOP_MAX_COMPRESS_RATIO


def final_sets(directory: Path) -> list[dict]:
    """The six final sets: results file, its save file, model, thinking mode."""

    sets = []
    for manifest in sorted(directory.glob(FINAL_GLOB)):
        results = manifest.with_name(manifest.name.replace("_activations_manifest.json", ".json"))
        parts = results.name.split("__")
        thinking = parts[2].removeprefix("think_")
        model = parts[3]
        gen = ""
        if len(parts) > 6 and parts[6].startswith("gen_"):
            gen = "__" + parts[6].rsplit("_", 2)[0]  # drop the _YYYYMMDD_HHMMSS.json stamp
        save = directory / "checkpoints" / f"{model}__think_{thinking}{gen}.checkpoint.jsonl"
        sets.append({"model": model, "thinking": thinking, "results": results, "save": save})
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    args = ap.parse_args()
    directory = Path(args.dir)
    out_dir = directory / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_rows, summary = [], []
    for s in final_sets(directory):
        results = {r["trajectory_id"]: r for r in json.loads(s["results"].read_text())}
        seen, calls = set(), Counter()
        with s["save"].open() as fh:
            for line in fh:
                rec = json.loads(line)
                tid = rec["trajectory_id"]
                if tid not in results:
                    raise SystemExit(f"{s['save'].name}: {tid} is not in {s['results'].name}")
                if tid in seen:
                    raise SystemExit(f"{s['save'].name}: duplicate run {tid}")
                seen.add(tid)
                at_limit, cut_off, looping = [], [], []
                for hop in rec["hops"]:
                    calls["calls"] += 1
                    agent = hop["agent_id"]
                    if hop.get("hit_token_limit"):
                        at_limit.append(agent)
                        if s["thinking"] == "on" and hop.get("thinking") is None:
                            cut_off.append(agent)
                    if hop.get("thinking_cut_off"):
                        calls["saved_thinking_cut_off"] += 1
                    if is_looping((hop.get("thinking") or "") + "\n" + (hop.get("text") or "")):
                        looping.append(agent)
                calls["at_limit"] += len(at_limit)
                calls["thinking_cut_off"] += len(cut_off)
                calls["looping"] += len(looping)
                r = results[tid]
                run_rows.append({
                    "model": s["model"], "thinking_mode": s["thinking"], "trajectory_id": tid,
                    "domain": r["domain"], "style_id": r["style_id"], "position": r["position"],
                    "condition": r["condition"], "level": r["level"], "outcome": r["outcome"],
                    "calls_at_limit": len(at_limit), "hops_at_limit": "+".join(at_limit),
                    "thinking_cut_off_calls": len(cut_off), "hops_thinking_cut_off": "+".join(cut_off),
                    "looping_calls": len(looping), "hops_looping": "+".join(looping),
                    "cut": int(bool(at_limit)), "looping": int(bool(looping)),
                    "flagged": int(bool(at_limit or looping)),
                })
        if seen != set(results):
            raise SystemExit(f"{s['save'].name}: {len(seen)} runs, results file has {len(results)}")
        mine = [x for x in run_rows if x["model"] == s["model"] and x["thinking_mode"] == s["thinking"]]
        summary.append({
            "model": s["model"], "thinking_mode": s["thinking"], "runs": len(mine),
            "calls": calls["calls"], "calls_at_limit": calls["at_limit"],
            "thinking_cut_off_calls_saved_field": calls["saved_thinking_cut_off"],
            "thinking_cut_off_calls_recomputed": calls["thinking_cut_off"],
            "looping_calls": calls["looping"],
            "runs_cut": sum(x["cut"] for x in mine), "runs_looping": sum(x["looping"] for x in mine),
            "runs_flagged": sum(x["flagged"] for x in mine),
        })

    for name, rows in (("run_flags.csv", run_rows), ("run_flags_summary.csv", summary)):
        with (out_dir / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    head = list(summary[0].keys())
    print(" | ".join(head))
    for row in summary:
        print(" | ".join(str(row[k]) for k in head))
    print(f"-> {out_dir / 'run_flags.csv'} ({len(run_rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
