#!/usr/bin/env python3
"""
Fast BabyLM zero-shot minimal-pair evaluator for RIEMANN models.

Scores:
  1. Official BLiMP (all 67 phenomena from Hugging Face `nyu-mll/blimp`, no auth).
  2. Any local BabyLM JSONL folder (--local-eval-dir, e.g., BLiMP-supplement or
     EWoK from `babylm/evaluation-pipeline-2025` with sentence_good/sentence_bad).
  3. Optional grammatical-vs-ungrammatical Riemannian geometry comparison
     (--with-geometry): tests whether ungrammatical sentences produce higher
     detour_tax, f_decay, path_length_mean, or log_det_g than their exact
     minimal-pair grammatical twins!

Why this script instead of raw `eval_zero_shot.sh`?
  `riemannian_ode` is a custom architecture, so a fresh subprocess inside
  `babylm/evaluation-pipeline-2025` won't know how to load it unless
  `hf_riemann` is imported first. This script imports `hf_riemann` directly,
  uses exact `eos_token_id` prefix alignment matching `train_babylm.py`, runs
  batched bf16 inference on CUDA, and outputs full CSV/JSON breakdowns.

Usage examples:
  # Fast pass across all 67 BLiMP subsets (200 pairs each = 13,400 pairs)
  python eval_babylm_zeroshot.py \
    --ckpt /content/drive/MyDrive/riemann/ss_diagonal_L7_s42/latest.pt \
    --tokenizer /content/drive/MyDrive/riemann/ss_diagonal_L7_s42/data_cache/tokenizer.json \
    --max-pairs 200 --with-geometry \
    --out-dir /content/drive/MyDrive/riemann/ss_diagonal_L7_s42/eval_blimp

  # Full 67,000-pair BLiMP + local BabyLM supplement/EWoK folder
  python eval_babylm_zeroshot.py \
    --ckpt "$RUN/latest.pt" \
    --tokenizer "$RUN/data_cache/tokenizer.json" \
    --local-eval-dir /content/evaluation-pipeline-2025/evaluation_data/full_eval \
    --max-pairs 0 --batch 64 \
    --out-dir "$RUN/eval_babylm"
"""
import argparse
import csv
import glob
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hf_riemann import RiemannianLMForCausalLM
from riemannian_model import get_device

BLIMP_SUBSETS = [
    "adjunct_island", "anaphor_gender_agreement", "anaphor_number_agreement",
    "animate_subject_passive", "animate_subject_trans", "causative",
    "complex_NP_island", "coordinate_structure_constraint_complex_left_branch",
    "coordinate_structure_constraint_object_extraction", "determiner_noun_agreement_1",
    "determiner_noun_agreement_2", "determiner_noun_agreement_irregular_1",
    "determiner_noun_agreement_irregular_2", "determiner_noun_agreement_with_adj_2",
    "determiner_noun_agreement_with_adj_irregular_1", "determiner_noun_agreement_with_adj_irregular_2",
    "determiner_noun_agreement_with_adjective_1", "distractor_agreement_relational_noun",
    "distractor_agreement_relative_clause", "drop_argument", "ellipsis_n_bar_1",
    "ellipsis_n_bar_2", "existential_there_object_raising", "existential_there_quantifiers_1",
    "existential_there_quantifiers_2", "existential_there_subject_raising", "expletive_it_object_raising",
    "inchoative", "intransitive", "irregular_past_participle_adjectives",
    "irregular_past_participle_verbs", "irregular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_2", "left_branch_island_echo_question",
    "left_branch_island_simple_question", "matrix_question_npi_licensor_present",
    "npi_present_1", "npi_present_2", "only_npi_licensor_present", "only_npi_scope",
    "passive_1", "passive_2", "principle_A_c_command", "principle_A_case_1",
    "principle_A_case_2", "principle_A_domain_1", "principle_A_domain_2",
    "principle_A_domain_3", "principle_A_reconstruction", "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2", "sentential_negation_npi_licensor_present",
    "sentential_negation_npi_scope", "sentential_subject_island", "superlative_quantifiers_1",
    "superlative_quantifiers_2", "tough_vs_raising_1", "tough_vs_raising_2",
    "transitive", "wh_island", "wh_questions_object_gap", "wh_questions_subject_gap",
    "wh_questions_subject_gap_long_distance", "wh_vs_that_no_gap",
    "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap",
    "wh_vs_that_with_gap_long_distance",
]

GEO_KEYS = ["detour_tax", "linearity", "log_det_g", "f_decay", "path_length"]


def _load_model(path: str, device: torch.device) -> RiemannianLMForCausalLM:
    if os.path.isdir(path):
        m = RiemannianLMForCausalLM.from_pretrained(path)
    else:
        m = RiemannianLMForCausalLM.from_training_checkpoint(path, map_location="cpu")
    return m.to(device).eval()


def _load_tokenizer(tok_path: str):
    from tokenizers import Tokenizer
    f = os.path.join(tok_path, "tokenizer.json") if os.path.isdir(tok_path) else tok_path
    if not os.path.isfile(f):
        raise FileNotFoundError(f"Tokenizer not found: {f}")
    return Tokenizer.from_file(f)


def _encode_batch(
    tok,
    texts: Sequence[str],
    prefix_id: int,
    pad_id: int,
    max_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encs = tok.encode_batch(list(texts))
    seqs = []
    for e in encs:
        ids = [prefix_id] + e.ids[: max_len - 1]
        if len(ids) < 2:
            ids = [prefix_id, pad_id]
        seqs.append(ids)
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), L), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        x[i, :n] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, :n] = True
    return x, mask


@torch.no_grad()
def _score_texts(
    model: RiemannianLMForCausalLM,
    tok,
    texts: Sequence[str],
    batch_size: int,
    prefix_id: int,
    pad_id: int,
    max_len: int,
    device: torch.device,
    use_amp: bool,
    with_geometry: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    has_ode = model.model.ode is not None and model.model.metric is not None
    do_geo = with_geometry and has_ode
    steps = int(model.config.ode_steps_infer)
    sum_lps: List[np.ndarray] = []
    mean_lps: List[np.ndarray] = []
    geo_buf: Dict[str, List[np.ndarray]] = {k: [] for k in GEO_KEYS} if do_geo else {}

    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        x, mask = _encode_batch(tok, chunk, prefix_id, pad_id, max_len, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, tel = model.model.forward_logits(x, n_steps=steps, return_telemetry=do_geo)
        lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tok_lp = lp.gather(dim=-1, index=x[:, 1:].unsqueeze(-1)).squeeze(-1)
        tmask = mask[:, 1:].float()
        s_lp = (tok_lp * tmask).sum(dim=-1)
        m_lp = s_lp / tmask.sum(dim=-1).clamp_min(1.0)
        sum_lps.append(s_lp.cpu().numpy())
        mean_lps.append(m_lp.cpu().numpy())

        if do_geo and tel is not None:
            denom = tmask.sum(dim=-1).clamp_min(1.0)
            for k in GEO_KEYS:
                if k in tel:
                    vals = tel[k][:, :-1].float()
                    g_mean = (vals * tmask).sum(dim=-1) / denom
                    geo_buf[k].append(g_mean.cpu().numpy())

    geo_out = {k: np.concatenate(v) for k, v in geo_buf.items() if v}
    return np.concatenate(sum_lps), np.concatenate(mean_lps), geo_out


def _paired_stats(good: np.ndarray, bad: np.ndarray) -> Dict[str, float]:
    """Paired difference (bad - good): positive means ungrammatical > grammatical."""
    diff = bad - good
    n = len(diff)
    if n < 2:
        return {"mean_good": float("nan"), "mean_bad": float("nan"),
                "mean_diff": float("nan"), "cohens_dz": float("nan"), "t": float("nan"), "p": float("nan")}
    md = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / math.sqrt(n) if sd > 0 else 1e-18
    t = md / max(se, 1e-18)
    p = float(math.erfc(abs(t) / math.sqrt(2.0)))
    dz = md / max(sd, 1e-18)
    return {
        "mean_good": float(good.mean()),
        "mean_bad": float(bad.mean()),
        "mean_diff": md,
        "cohens_dz": dz,
        "t": t,
        "p": p,
    }


def _load_blimp_tasks(max_pairs: int) -> List[Tuple[str, str, List[str], List[str]]]:
    from datasets import load_dataset
    tasks = []
    for name in BLIMP_SUBSETS:
        ds = load_dataset("nyu-mll/blimp", name, split="train")
        n = len(ds) if max_pairs <= 0 else min(max_pairs, len(ds))
        goods = [ds[i]["sentence_good"] for i in range(n)]
        bads = [ds[i]["sentence_bad"] for i in range(n)]
        tasks.append(("blimp", name, goods, bads))
    return tasks


def _load_local_jsonl_tasks(eval_dir: str, max_pairs: int) -> List[Tuple[str, str, List[str], List[str]]]:
    tasks = []
    files = sorted(glob.glob(os.path.join(eval_dir, "**", "*.jsonl"), recursive=True))
    for fp in files:
        goods, bads = [], []
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "sentence_good" in row and "sentence_bad" in row:
                    goods.append(row["sentence_good"])
                    bads.append(row["sentence_bad"])
                if max_pairs > 0 and len(goods) >= max_pairs:
                    break
        if goods:
            rel = os.path.relpath(fp, eval_dir).replace(os.sep, "/")
            suite = rel.split("/")[0] if "/" in rel else "local"
            name = os.path.splitext(os.path.basename(fp))[0]
            tasks.append((suite, name, goods, bads))
    return tasks


def main():
    p = argparse.ArgumentParser(description="BabyLM zero-shot minimal-pair evaluation for RIEMANN")
    p.add_argument("--ckpt", required=True, help="Path to .pt checkpoint or HF directory")
    p.add_argument("--tokenizer", required=True, help="Path to local tokenizer.json or directory")
    p.add_argument("--local-eval-dir", default=None,
                   help="Optional BabyLM JSONL folder (sentence_good/sentence_bad)")
    p.add_argument("--skip-blimp", action="store_true")
    p.add_argument("--max-pairs", type=int, default=0,
                   help="Max pairs per subset (0 = full dataset)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--prefix-mode", choices=["eos", "bos"], default="eos")
    p.add_argument("--with-geometry", action="store_true",
                   help="Compare Riemannian geometry on grammatical vs ungrammatical twins")
    p.add_argument("--out-dir", default="eval_babylm")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(get_device())
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print(f"Loading model: {args.ckpt} (device={device}, bf16={use_amp})")
    model = _load_model(args.ckpt, device)
    tok = _load_tokenizer(args.tokenizer)
    prefix_id = int(
        getattr(model.config, "eos_token_id", 2)
        if args.prefix_mode == "eos"
        else getattr(model.config, "bos_token_id", 1)
    )
    pad_id = int(getattr(model.config, "pad_token_id", 0))
    max_len = int(model.config.seq_len)

    tasks: List[Tuple[str, str, List[str], List[str]]] = []
    if not args.skip_blimp:
        print(f"Loading BLiMP (67 subsets, max_pairs={args.max_pairs or 'all'})...")
        tasks.extend(_load_blimp_tasks(args.max_pairs))
    if args.local_eval_dir:
        local_tasks = _load_local_jsonl_tasks(args.local_eval_dir, args.max_pairs)
        print(f"Loaded {len(local_tasks)} local JSONL tasks from {args.local_eval_dir}")
        tasks.extend(local_tasks)
    if not tasks:
        raise ValueError("No evaluation tasks loaded.")

    t0 = time.time()
    per_task_rows = []
    suite_acc_sum: Dict[str, List[float]] = {}
    suite_acc_mean: Dict[str, List[float]] = {}
    all_geo_good: Dict[str, List[np.ndarray]] = {k: [] for k in GEO_KEYS}
    all_geo_bad: Dict[str, List[np.ndarray]] = {k: [] for k in GEO_KEYS}

    for suite, name, goods, bads in tasks:
        g_sum, g_mean, g_geo = _score_texts(
            model, tok, goods, args.batch, prefix_id, pad_id, max_len, device, use_amp, args.with_geometry
        )
        b_sum, b_mean, b_geo = _score_texts(
            model, tok, bads, args.batch, prefix_id, pad_id, max_len, device, use_amp, args.with_geometry
        )
        acc_sum = float((g_sum > b_sum).mean())
        acc_mean = float((g_mean > b_mean).mean())
        suite_acc_sum.setdefault(suite, []).append(acc_sum)
        suite_acc_mean.setdefault(suite, []).append(acc_mean)
        per_task_rows.append({
            "suite": suite, "task": name, "n_pairs": len(goods),
            "acc_sum": acc_sum, "acc_mean": acc_mean,
        })
        if args.with_geometry:
            for k in GEO_KEYS:
                if k in g_geo and k in b_geo:
                    all_geo_good[k].append(g_geo[k])
                    all_geo_bad[k].append(b_geo[k])

    elapsed = time.time() - t0
    summary = {
        "ckpt": args.ckpt,
        "elapsed_s": elapsed,
        "suites": {},
        "geometry_bad_minus_good": {},
    }
    print(f"\n=== Zero-shot Summary ({elapsed:.1f}s) ===")
    for suite in sorted(suite_acc_sum):
        ms = float(np.mean(suite_acc_sum[suite]))
        mm = float(np.mean(suite_acc_mean[suite]))
        n_t = len(suite_acc_sum[suite])
        summary["suites"][suite] = {"n_tasks": n_t, "acc_sum": ms, "acc_mean": mm}
        print(f"  {suite:20s} ({n_t:>2d} tasks):  acc_sum={ms*100:5.2f}%  |  acc_mean={mm*100:5.2f}%")

    if args.with_geometry:
        print("\n=== Minimal-Pair Geometry (ungrammatical − grammatical) ===")
        for k in GEO_KEYS:
            if all_geo_good[k]:
                gg = np.concatenate(all_geo_good[k])
                bb = np.concatenate(all_geo_bad[k])
                st = _paired_stats(gg, bb)
                summary["geometry_bad_minus_good"][k] = st
                print(
                    f"  {k:12s}  good={st['mean_good']:+.5f}  bad={st['mean_bad']:+.5f}  "
                    f"Δ={st['mean_diff']:+.5f}  dz={st['cohens_dz']:+.3f}  "
                    f"t={st['t']:+.2f} (p={st['p']:.2e})"
                )

    csv_path = os.path.join(args.out_dir, "zeroshot_tasks.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "task", "n_pairs", "acc_sum", "acc_mean"])
        w.writeheader()
        w.writerows(per_task_rows)

    json_path = os.path.join(args.out_dir, "zeroshot_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {csv_path}\nSaved -> {json_path}")


if __name__ == "__main__":
    main()
