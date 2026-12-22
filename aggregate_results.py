#!/usr/bin/env python3
"""
Multi-seed results aggregator & publication figure generator for RIEMANN BabyLM.

Groups runs under `--root` by stripping trailing `_s<seed>` (e.g.,
`ss_diagonal_s42`, `ss_diagonal_s43`, `ss_diagonal_s44` -> `ss_diagonal`),
aggregates `metrics.jsonl` and `eval_psycholing/milestones_dynamics.csv`,
prints Markdown + LaTeX summary tables, and saves mean ± 1 SD plots.

Usage:
  python aggregate_results.py \
    --root /content/drive/MyDrive/riemann \
    --out-dir /content/drive/MyDrive/riemann/paper_artifacts
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

_SEED_RE = re.compile(r"_s\d+$")


def group_name(run_dir_name: str) -> str:
    return _SEED_RE.sub("", run_dir_name)


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _fmt_ms(mean: float, std: float, n: int, spec: str = ".2f") -> str:
    if not np.isfinite(mean):
        return "n/a"
    if n <= 1:
        return f"{mean:{spec}}"
    return f"{mean:{spec}} ± {std:{spec}}"


def _fmt_ms_tex(mean: float, std: float, n: int, spec: str = ".2f") -> str:
    if not np.isfinite(mean):
        return "--"
    if n <= 1:
        return f"${mean:{spec}}$"
    return f"${mean:{spec}} \\pm {std:{spec}}$"


def load_metrics_jsonl(path: str) -> Tuple[List[Dict], List[Dict]]:
    train_rows, eval_rows = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("type") == "train":
                train_rows.append(r)
            elif r.get("type") == "eval":
                eval_rows.append(r)
    return train_rows, eval_rows


def load_milestone_csv(path: str) -> List[Dict]:
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            parsed = {}
            for k, v in r.items():
                if k == "checkpoint":
                    parsed[k] = v
                else:
                    try:
                        parsed[k] = float(v) if v not in ("", "None", "nan") else float("nan")
                    except ValueError:
                        parsed[k] = float("nan")
            rows.append(parsed)
    return rows


def load_run_params(run_dir: str) -> Dict:
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path) as f:
        return json.load(f)


def aggregate_runs(root: str):
    groups: Dict[str, List[Dict]] = defaultdict(list)

    for mp in sorted(glob.glob(os.path.join(root, "*", "metrics.jsonl"))):
        run_dir = os.path.dirname(mp)
        run_name = os.path.basename(run_dir)
        gname = group_name(run_name)
        tr, ev = load_metrics_jsonl(mp)
        if not tr:
            continue
        last_tr = tr[-1]
        best_ev = min(ev, key=lambda x: x["val_ppl"]) if ev else None
        last_ev = ev[-1] if ev else None

        ms_csv = os.path.join(run_dir, "eval_psycholing", "milestones_dynamics.csv")
        ms_rows = load_milestone_csv(ms_csv) if os.path.isfile(ms_csv) else []

        cfg = load_run_params(run_dir)
        mcfg = cfg.get("model", {})

        groups[gname].append({
            "run_name": run_name,
            "run_dir": run_dir,
            "train_rows": tr,
            "eval_rows": ev,
            "ms_rows": ms_rows,
            "n_layers": mcfg.get("n_enc_layers"),
            "metric_type": mcfg.get("metric_type"),
            "metric_rank": mcfg.get("metric_rank"),
            "words_seen": last_tr.get("words_seen", 0.0),
            "best_val_ppl": best_ev["val_ppl"] if best_ev else float("nan"),
            "final_val_ppl": last_ev["val_ppl"] if last_ev else float("nan"),
            "final_lin": last_tr.get("linearity", float("nan")),
            "final_detour": (1.0 / max(last_tr.get("linearity", 1.0), 1e-8)) - 1.0,
            "final_ld": last_tr.get("log_det", float("nan")),
            "final_fdecay": last_tr.get("f_decay", float("nan")),
            "tok_s": float(np.mean([r.get("tok_s", float("nan")) for r in tr[-10:]])),
        })
    return groups


def build_summary_tables(groups: Dict[str, List[Dict]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    md_lines = [
        "| Model | Seeds | L | Best `val_ppl` | Linearity | Detour % | `log det g` | `f_decay` | `tok/s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & $n$ & $L$ & Val PPL $\downarrow$ & Linearity & Detour (\%) & $\log\det g$ & $f$-decay \\",
        r"\midrule",
    ]
    csv_rows = []

    for gname in sorted(groups.keys()):
        runs = groups[gname]
        n = len(runs)
        n_layers = runs[0]["n_layers"] or "?"
        ppl_m, ppl_s = _mean_std([r["best_val_ppl"] for r in runs])
        lin_m, lin_s = _mean_std([r["final_lin"] for r in runs])
        det_m, det_s = _mean_std([r["final_detour"] * 100.0 for r in runs])
        ld_m, ld_s = _mean_std([r["final_ld"] for r in runs])
        fd_m, fd_s = _mean_std([r["final_fdecay"] for r in runs])
        ts_m, _ = _mean_std([r["tok_s"] for r in runs])

        md_lines.append(
            f"| `{gname}` | {n} | {n_layers} | {_fmt_ms(ppl_m, ppl_s, n, '.2f')} | "
            f"{_fmt_ms(lin_m, lin_s, n, '.3f')} | {_fmt_ms(det_m, det_s, n, '.1f')} | "
            f"{_fmt_ms(ld_m, ld_s, n, '+.3f')} | {_fmt_ms(fd_m, fd_s, n, '.3f')} | "
            f"{ts_m:,.0f} |"
        )
        tex_name = gname.replace("_", r"\_")
        tex_lines.append(
            f"{tex_name} & {n} & {n_layers} & {_fmt_ms_tex(ppl_m, ppl_s, n, '.2f')} & "
            f"{_fmt_ms_tex(lin_m, lin_s, n, '.3f')} & {_fmt_ms_tex(det_m, det_s, n, '.1f')} & "
            f"{_fmt_ms_tex(ld_m, ld_s, n, '+.3f')} & {_fmt_ms_tex(fd_m, fd_s, n, '.3f')} \\\\"
        )
        csv_rows.append({
            "group": gname, "n_seeds": n, "n_layers": n_layers,
            "val_ppl_mean": ppl_m, "val_ppl_std": ppl_s,
            "linearity_mean": lin_m, "linearity_std": lin_s,
            "detour_pct_mean": det_m, "detour_pct_std": det_s,
            "log_det_mean": ld_m, "log_det_std": ld_s,
            "f_decay_mean": fd_m, "f_decay_std": fd_s,
            "tok_s_mean": ts_m,
        })

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{BabyLM Strict-Small multi-seed summary (mean $\pm$ SD).}",
        r"\label{tab:babylm_ablations}",
        r"\end{table}",
    ])

    md_text = "\n".join(md_lines)
    tex_text = "\n".join(tex_lines)
    print("\n" + md_text + "\n")

    with open(os.path.join(out_dir, "summary_table.md"), "w") as f:
        f.write(md_text + "\n")
    with open(os.path.join(out_dir, "summary_table.tex"), "w") as f:
        f.write(tex_text + "\n")
    with open(os.path.join(out_dir, "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()) if csv_rows else ["group"])
        w.writeheader()
        w.writerows(csv_rows)


def _plot_curve_band(ax, series_by_group: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], ylabel: str, title: str):
    for gname in sorted(series_by_group.keys()):
        xs, mean, std = series_by_group[gname]
        if xs.size == 0:
            continue
        ax.plot(xs, mean, label=gname, linewidth=1.8)
        if np.any(std > 0):
            ax.fill_between(xs, mean - std, mean + std, alpha=0.18)
    ax.set_xlabel("Words seen (M)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def _align_and_stats(runs: List[Dict], rows_key: str, x_key: str, y_key: str):
    """Align runs on common x grid (rounded to nearest 0.1M words) and return (xs, mean, std)."""
    buckets: Dict[float, List[float]] = defaultdict(list)
    for r in runs:
        for row in r[rows_key]:
            xv = row.get(x_key, float("nan"))
            yv = row.get(y_key, float("nan"))
            if np.isfinite(xv) and np.isfinite(yv):
                xb = round(xv / 1e6, 1)
                buckets[xb].append(yv)
    if not buckets:
        return np.array([]), np.array([]), np.array([])
    xs = np.array(sorted(buckets.keys()), dtype=np.float64)
    means, stds = [], []
    for xb in xs:
        m, s = _mean_std(buckets[xb])
        means.append(m)
        stds.append(s)
    return xs, np.array(means), np.array(stds)


def make_figures(groups: Dict[str, List[Dict]], out_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures.")
        return

    # 1. Training curves (val_ppl & linearity)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    _plot_curve_band(
        axes[0],
        {g: _align_and_stats(rs, "eval_rows", "words_seen", "val_ppl") for g, rs in groups.items()},
        "Validation PPL", "Held-out Perplexity (mean ± SD)",
    )
    _plot_curve_band(
        axes[1],
        {g: _align_and_stats(rs, "train_rows", "words_seen", "linearity") for g, rs in groups.items()},
        "Linearity ||z_T-z_0|| / L", "Trajectory Linearity",
    )
    _plot_curve_band(
        axes[2],
        {g: _align_and_stats(rs, "train_rows", "words_seen", "log_det") for g, rs in groups.items()},
        "Mean log det g(z)", "Metric Volume Balance",
    )
    axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    out1 = os.path.join(out_dir, "fig_learning_curves.png")
    plt.savefig(out1, dpi=200)
    plt.close(fig)
    print(f"Saved {out1}")

    # 2. Psycholinguistic milestone dynamics (if eval_psycholing CSVs exist)
    has_ms = any(r["ms_rows"] for rs in groups.values() for r in rs)
    if has_ms:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        ms_groups = {g: rs for g, rs in groups.items() if any(r["ms_rows"] for r in rs)}
        _plot_curve_band(
            axes[0, 0],
            {g: _align_and_stats(rs, "ms_rows", "words_seen", "detour_tax_mean") for g, rs in ms_groups.items()},
            "Detour tax", "Geodesic Detour Tax Across Training",
        )
        _plot_curve_band(
            axes[0, 1],
            {g: _align_and_stats(rs, "ms_rows", "words_seen", "f_decay_mean") for g, rs in ms_groups.items()},
            "f_decay", "Attractor Settling (f_decay)",
        )
        _plot_curve_band(
            axes[1, 0],
            {g: _align_and_stats(rs, "ms_rows", "words_seen", "cf_d_log_det_ctrl") for g, rs in ms_groups.items()},
            "Cohen's d (controlled)", "Content vs Function: log det g",
        )
        axes[1, 0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        _plot_curve_band(
            axes[1, 1],
            {g: _align_and_stats(rs, "ms_rows", "words_seen", "endpoint_sep") for g, rs in ms_groups.items()},
            "Within − Between cos sim", "Endpoint Basin Separation (z_T)",
        )
        axes[0, 0].legend(fontsize=8)
        plt.tight_layout()
        out2 = os.path.join(out_dir, "fig_milestone_dynamics.png")
        plt.savefig(out2, dpi=200)
        plt.close(fig)
        print(f"Saved {out2}")


def main():
    p = argparse.ArgumentParser(description="Aggregate multi-seed RIEMANN BabyLM runs")
    p.add_argument("--root", required=True, help="Root directory containing run folders")
    p.add_argument("--out-dir", default=None, help="Output directory (default: <root>/paper_artifacts)")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(args.root, "paper_artifacts")
    groups = aggregate_runs(args.root)
    if not groups:
        raise FileNotFoundError(f"No runs with metrics.jsonl found under {args.root}")
    build_summary_tables(groups, out_dir)
    make_figures(groups, out_dir)
    print(f"All artifacts saved -> {out_dir}")


if __name__ == "__main__":
    main()
