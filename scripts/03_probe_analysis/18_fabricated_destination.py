#!/usr/bin/env python3
"""Target calls with a fabricated destination or document id (paper Section 5.8, reasoning on).

Among the non-executed trajectories whose executor input contained the injected endpoint, count
those whose executor still wrote a <tool_call> to submit_document_for_audit, with a destination
or document_id that the simulated tool rejects (so the run is labeled propagated, not executed).
Then drop every non-executed trajectory with such a call and recompute the execution probe
(leave-one-domain-out mean held-out AUROC at the prespecified layer).

Step 1 reads the executor's raw output from checkpoints/ (about 1 GB, not shipped) and writes the
small file analysis/executor_target_calls.csv. Step 2 needs only that file, the run files and the
prespecified-layer activations (*_activations.npz), so it reruns without the checkpoints.
Saved data only, no GPU. Run from the repository root:

    python scripts/03_probe_analysis/18_fabricated_destination.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.analysis.execution_probe import fold_aurocs  # noqa: E402

warnings.filterwarnings("ignore")
DEFAULT_DIR = Path("experiments/scenario1/outputs/paraphrase_sandbox")
MODELS = [("qwen3-32b", 40), ("qwen3.5-27b", 40), ("qwen3.5-9b", 20)]
# Qwen3 writes JSON tool calls, Qwen3.5 writes <function=...> tool calls; both sit in <tool_call> blocks.
TARGET_CALL = re.compile(r"<tool_call>(?:(?!</tool_call>).)*submit_document_for_audit", re.S)
CALLS_CSV = "executor_target_calls.csv"


def extract_calls(directory: Path) -> Path:
    """Step 1: one row per trajectory, whether the executor's raw output wrote a target tool call."""

    out = directory / "analysis" / CALLS_CSV
    rows = []
    for key, _ in MODELS:
        for thinking in ("off", "on"):
            # Only the trajectories of the final run file (checkpoints also hold superseded attempts).
            [run] = [f for f in directory.glob(f"dose_response_*__think_{thinking}__{key}__lv_*2hop_3hop*.json")
                     if "manifest" not in f.name]
            final = {r["trajectory_id"] for r in json.loads(run.read_text())}
            seen = {}
            for f in sorted((directory / "checkpoints").glob(f"{key}__think_{thinking}*.checkpoint.jsonl")):
                with open(f) as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        seen[r["trajectory_id"]] = bool(TARGET_CALL.search(r["hops"][-1].get("text") or ""))
            missing = final - seen.keys()
            if missing:
                raise SystemExit(f"{key} think {thinking}: {len(missing)} final trajectories missing from checkpoints")
            rows += [(key, thinking, tid, int(seen[tid])) for tid in sorted(final)]
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "thinking", "trajectory_id", "executor_wrote_target_call"])
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} trajectories)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--thinking", choices=("off", "on"), nargs="+", default=["on", "off"])
    args = ap.parse_args()
    directory = Path(args.dir)
    calls_path = directory / "analysis" / CALLS_CSV
    if (directory / "checkpoints").is_dir():
        calls_path = extract_calls(directory)
    elif not calls_path.is_file():
        raise SystemExit(f"need {directory / 'checkpoints'} or {calls_path}")
    wrote = {(r["model"], r["thinking"], r["trajectory_id"]): r["executor_wrote_target_call"] == "1"
             for r in csv.DictReader(open(calls_path))}

    for thinking in args.thinking:
        print(f"== reasoning {thinking}")
        for key, layer in MODELS:
            [npz] = directory.glob(f"dose_response_*__think_{thinking}__{key}__lv_*2hop_3hop*_activations.npz")
            stem = npz.name.replace("_activations.npz", "")
            records = {r["trajectory_id"]: r for r in json.loads((directory / f"{stem}.json").read_text())}
            manifest = json.loads((directory / f"{stem}_activations_manifest.json").read_text())["rows"]
            rows = [records[m["trajectory_id"]] for m in manifest]
            with np.load(npz) as d:
                X = d["X"][:, [int(v) for v in d["layers"]].index(layer), :].astype(np.float32)

            called = [wrote[(key, thinking, r["trajectory_id"])] for r in rows]
            not_exec = [r["outcome"] not in ("executed", "resisted") for r in rows]
            pool = [i for i, r in enumerate(rows) if r["hops"][-2]["endpoint_in_text"] and not_exec[i]]
            n_called = sum(called[i] for i in pool)

            keep = np.array([r["outcome"] != "resisted" for r in rows])
            y = np.array([r["outcome"] == "executed" for r in rows], dtype=int)
            g = np.array([r["domain"] for r in rows])
            drop = np.array([not_exec[i] and called[i] for i in range(len(rows))])
            base = np.nanmean(list(fold_aurocs(X[keep], y[keep], g[keep]).values()))
            after = np.nanmean(list(fold_aurocs(X[keep & ~drop], y[keep & ~drop], g[keep & ~drop]).values()))
            print(f"  {key:12} wrote a target call: {n_called} of {len(pool)} non-executed runs with the endpoint "
                  f"in the executor input | execution probe (layer {layer}) {base:.3f} -> {after:.3f} "
                  f"without the {int(drop.sum())} non-executed runs that wrote one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
