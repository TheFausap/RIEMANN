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
    p.add_argument("--root", required=True)
    args = p.parse_args()
    for mp in sorted(glob.glob(os.path.join(args.root, "*", "metrics.jsonl"))):
        inspect_run(mp)


if __name__ == "__main__":
    main()
