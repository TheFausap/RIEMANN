#!/usr/bin/env python3
"""
Diagnose over- vs. underfitting from metrics.jsonl across trained runs.

Compares train loss vs. validation loss (and perplexity) at each eval step
to show whether Strict-Small runs are plateauing (underfitting) or diverging
(overfitting across the 10 repeated epochs).

Usage:
  python check_overfit.py --root /content/drive/MyDrive/riemann
"""
import argparse
import glob
import json
import math
import os


def inspect_run(metrics_path: str) -> None:
    run = os.path.basename(os.path.dirname(metrics_path))
    trains, evals = [], []
    with open(metrics_path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "train":
                trains.append(r)
            elif r.get("type") == "eval":
                evals.append(r)
    if not trains or not evals:
        return

    print(f"\n=== {run} ===")
    print(f"  {'step':>6} {'words(M)':>8} {'tr_loss':>8} {'val_loss':>8} {'gap':>7} {'tr_ppl':>7} {'val_ppl':>8}")
    best = min(evals, key=lambda e: e["val_loss"])
    for e in evals:
        step = e["step"]
        # Nearest train log entry <= step
        t_row = min(trains, key=lambda t: abs(t["step"] - step))
        tl = t_row["loss"]
        vl = e["val_loss"]
        gap = vl - tl
        mark = "  <-- best" if e is best else ""
        print(
            f"  {step:>6} {e['words_seen']/1e6:>8.1f} {tl:>8.4f} {vl:>8.4f} "
            f"{gap:>+7.4f} {math.exp(min(tl,20)):>7.2f} {e['val_ppl']:>8.2f}{mark}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None, help="Parent directory of runs or a single run directory")
    p.add_argument("paths", nargs="*", help="Optional run dirs, parent dirs, or metrics.jsonl paths")
    args = p.parse_args()

    candidates = []
    inputs = list(args.paths)
    if args.root:
        inputs.insert(0, args.root)
    if not inputs:
        p.error("Provide --root <dir> or one or more run directories.")

    for target in inputs:
        direct = os.path.join(target, "metrics.jsonl")
        if os.path.isfile(target):
            candidates.append(target)
        elif os.path.isfile(direct):
            candidates.append(direct)
        else:
            candidates.extend(sorted(glob.glob(os.path.join(target, "*", "metrics.jsonl"))))

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for mp in candidates:
        ap = os.path.abspath(mp)
        if ap not in seen:
            seen.add(ap)
            unique.append(mp)

    if not unique:
        print(f"No metrics.jsonl found under: {', '.join(inputs)}")
        return

    for mp in unique:
        inspect_run(mp)


if __name__ == "__main__":
    main()
