#!/usr/bin/env python3
"""
Psycholinguistic & learning-dynamics evaluation for Riemannian Neural ODEs.

Designed for BabyLM 2027 evaluation across three core analyses:
  1. Human Reading Times (optional --reading-times CSV/TSV):
     Nested OLS regressions + 5-fold CV testing whether geometric predictors
     (detour_tax, path_length, linearity, log_det_g, f_decay) explain reading
     times ABOVE baseline controls (log freq, char length, n_subwords) AND
     above causal surprisal (-log p(w_t | w_<t)).
  2. Content vs. Function Words:
     Compares log_det_g, path_length, detour_tax, linearity, f_decay, and
     surprisal between closed-class function words and open-class content
     words — both raw (Cohen's d, Welch's t) AND residualized on log unigram
     frequency, word length, and subword count.
  3. Basin Formation & AoA across Milestone Checkpoints:
     Evaluates milestones/words_*.pt on identical probe texts to track the
     emergence of volume spread (std log_det_g), detour_tax, f_decay,
     content-vs-function separation, and endpoint clustering over training.

Usage examples:
  # Single checkpoint — content vs. function word analysis on dev text
  python eval_psycholing.py \
    --ckpt /content/drive/MyDrive/riemann/ss_r64_s42/latest.pt \
    --tokenizer /content/drive/MyDrive/riemann/ss_r64_s42/data_cache/tokenizer.json \
    --corpus /content/babylm_data/dev \
    --out-dir /content/drive/MyDrive/riemann/eval_r64_s42

  # Full milestone trajectory + reading times CSV (columns: sentence_id,word,rt)
  python eval_psycholing.py \
    --milestones-dir /content/drive/MyDrive/riemann/ss_r64_s42/milestones \
    --tokenizer /content/drive/MyDrive/riemann/ss_r64_s42/data_cache/tokenizer.json \
    --corpus /content/babylm_data/dev \
    --reading-times /content/rt/natural_stories.csv \
    --out-dir /content/drive/MyDrive/riemann/eval_milestones_r64_s42

  # Quick synthetic smoke test (no external data needed)
  python eval_psycholing.py --ckpt /tmp/riemann_smoke/latest.pt --synthetic --out-dir /tmp/psycho_smoke
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hf_riemann import RiemannianLMForCausalLM
from riemannian_model import get_device

# Standard English closed-class function word set (lowercased)
FUNCTION_WORDS = {
    # Determiners / articles / quantifiers
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "no",
    "every", "each", "either", "neither", "all", "both", "half", "many", "much",
    "few", "little", "several", "more", "most", "less", "least", "other", "another",
    "such", "what", "which", "whose", "my", "your", "his", "her", "its", "our", "their",
    # Pronouns
    "i", "me", "you", "he", "him", "she", "it", "we", "us", "they", "them",
    "myself", "yourself", "himself", "herself", "itself", "ourselves", "themselves",
    "who", "whom", "whoever", "whomever", "whichever", "whatever",
    "someone", "anyone", "everyone", "noone", "nobody", "somebody", "anybody",
    "everybody", "something", "anything", "everything", "nothing", "one", "ones",
    # Prepositions / particles
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "up", "down",
    "out", "off", "over", "under", "about", "above", "below", "between", "among",
    "through", "during", "before", "after", "since", "until", "till", "within",
    "without", "against", "along", "around", "across", "behind", "beyond", "near",
    "into", "onto", "upon", "toward", "towards", "past", "via", "per", "despite",
    "except", "beside", "besides", "inside", "outside", "throughout", "as", "like",
    # Auxiliaries / copulas / modals
    "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    # Conjunctions / subordinators / negation
    "and", "or", "but", "nor", "so", "yet", "if", "unless", "although", "though",
    "because", "while", "whereas", "whether", "than", "then", "when", "whenever",
    "where", "wherever", "how", "why", "not", "n't", "never",
    # Common existential / discourse function items
    "there", "here", "too", "very", "just", "also", "even", "still", "only",
    "again", "already", "always", "often", "ever", "now", "well", "yes", "yeah",
    "no", "oh", "um", "uh", "ah", "okay", "ok",
}

GEO_METRICS = ["log_det_g", "path_length", "detour_tax", "linearity", "f_decay"]
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


# ── Pure-NumPy statistics helpers ────────────────────────────────────────────
def _norm_p_two_sided(t_stat: float) -> float:
    """Two-sided p-value (exact Student-t if scipy installed, else normal approx)."""
    if not math.isfinite(t_stat):
        return float("nan")
    try:
        from scipy import stats as _sp_stats  # type: ignore
        return float(2.0 * _sp_stats.norm.sf(abs(t_stat)))
    except Exception:
        return float(math.erfc(abs(t_stat) / math.sqrt(2.0)))


def _ols_fit(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Fit OLS with intercept. Returns (coef, r2, residuals, mse)."""
    n = X.shape[0]
    if X.ndim == 1:
        X = X[:, None]
    Xd = np.column_stack([np.ones(n, dtype=np.float64), X.astype(np.float64)])
    yf = y.astype(np.float64)
    beta, _, _, _ = np.linalg.lstsq(Xd, yf, rcond=None)
    pred = Xd @ beta
    resid = yf - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yf - yf.mean()) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
    mse = ss_res / max(n, 1)
    return beta, r2, resid, mse


def _ols_coef_stats(X: np.ndarray, y: np.ndarray, col_idx: int) -> Dict[str, float]:
    """Return standardized beta, t-stat, and two-sided p-value for column col_idx."""
    n, p = X.shape
    if n <= p + 2:
        return {"beta_std": float("nan"), "t": float("nan"), "p": float("nan")}
    # Standardize columns and y for comparable beta_std
    y_std = y.std()
    yz = (y - y.mean()) / max(y_std, 1e-12)
    Xz = np.empty_like(X, dtype=np.float64)
    for j in range(p):
        sj = X[:, j].std()
        Xz[:, j] = (X[:, j] - X[:, j].mean()) / max(sj, 1e-12)
    Xd = np.column_stack([np.ones(n), Xz])
    beta, _, _, _ = np.linalg.lstsq(Xd, yz, rcond=None)
    resid = yz - Xd @ beta
    s2 = float(np.sum(resid ** 2)) / max(n - p - 1, 1)
    cov = s2 * np.linalg.pinv(Xd.T @ Xd)
    se = math.sqrt(max(float(cov[col_idx + 1, col_idx + 1]), 1e-18))
    b = float(beta[col_idx + 1])
    t = b / se
    return {"beta_std": b, "t": t, "p": _norm_p_two_sided(t)}


def _cv_mse_diff(X_base: np.ndarray, X_full: np.ndarray, y: np.ndarray, n_folds: int = 5) -> float:
    """Mean 5-fold CV MSE reduction (positive = full model generalizes better)."""
    n = y.shape[0]
    if n < n_folds * 5:
        return float("nan")
    rng = np.random.default_rng(42)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    diffs = []
    for k in range(n_folds):
        val = folds[k]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        b0, _, _, _ = _ols_fit(X_base[tr], y[tr])
        b1, _, _, _ = _ols_fit(X_full[tr], y[tr])
        Xb_v = np.column_stack([np.ones(len(val)), X_base[val]])
        Xf_v = np.column_stack([np.ones(len(val)), X_full[val]])
        mse0 = float(np.mean((y[val] - Xb_v @ b0) ** 2))
        mse1 = float(np.mean((y[val] - Xf_v @ b1) ** 2))
        diffs.append(mse0 - mse1)
    return float(np.mean(diffs))


def _welch_d(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Summary stats, Cohen's d, and Welch's t comparing group a vs group b."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return {"mean_a": float("nan"), "std_a": float("nan"), "mean_b": float("nan"),
                "std_b": float("nan"), "cohens_d": float("nan"), "t": float("nan"), "p": float("nan")}
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    s_pool = math.sqrt(max(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1), 1e-18))
    se_w = math.sqrt(max(va / na + vb / nb, 1e-18))
    t = (ma - mb) / se_w
    return {
        "mean_a": ma,
        "std_a": math.sqrt(max(va, 0.0)),
        "mean_b": mb,
        "std_b": math.sqrt(max(vb, 0.0)),
        "cohens_d": (ma - mb) / s_pool,
        "t": t,
        "p": _norm_p_two_sided(t),
    }


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _safe_float(v: float) -> Optional[float]:
    return None if (v is None or not math.isfinite(v)) else float(v)


def _clean_word(w: str) -> str:
    m = _WORD_RE.search(w)
    return m.group(0).lower() if m else ""


def _is_function_word(w: str) -> bool:
    return _clean_word(w) in FUNCTION_WORDS


# ── Model loading ────────────────────────────────────────────────────────────
def load_wrapper(path: str, device: torch.device) -> RiemannianLMForCausalLM:
    if os.path.isdir(path):
        model = RiemannianLMForCausalLM.from_pretrained(path)
    else:
        model = RiemannianLMForCausalLM.from_training_checkpoint(path, map_location="cpu")
    model.to(device).eval()
    return model


def _load_tokenizer(tok_path: Optional[str]):
    if tok_path is None:
        return None
    from tokenizers import Tokenizer
    f = os.path.join(tok_path, "tokenizer.json") if os.path.isdir(tok_path) else tok_path
    return Tokenizer.from_file(f)


def _load_lines(corpus_path: str, max_lines: int = 200) -> List[str]:
    if os.path.isfile(corpus_path):
        files = [corpus_path]
    else:
        files = sorted(
            glob.glob(os.path.join(corpus_path, "*.dev"))
            + glob.glob(os.path.join(corpus_path, "*.txt"))
            + glob.glob(os.path.join(corpus_path, "*.train"))
        )
    lines: List[str] = []
    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if len(s.split()) >= 4:
                    lines.append(s)
                    if len(lines) >= max_lines:
                        return lines
    return lines


def _synthetic_sentences() -> Tuple[List[str], List[Dict]]:
    sents = [
        "The little girl walked to the garden and saw a shiny red boat near the tree.",
        "She smiled and told her mother that the small dog played with the ball in the park.",
        "Because the morning was cold, he decided to wear his warm coat before running outside.",
        "The curious cat jumped onto the table and watched the bright bird through the window.",
        "After dinner, they read a funny story about a brave fox who lived in the forest.",
    ] * 8
    rng = np.random.default_rng(7)
    rt_rows = []
    for si, s in enumerate(sents):
        for w in s.split():
            cw = _clean_word(w)
            is_fn = cw in FUNCTION_WORDS
            base = 240.0 if is_fn else 340.0
            rt = max(120.0, base + 12.0 * len(cw) + rng.normal(0, 45.0))
            rt_rows.append({"sentence_id": str(si), "word": w, "rt": float(rt)})
    return sents, rt_rows


def _load_reading_times(path: str, word_col: str, rt_col: str, sent_col: Optional[str]) -> List[Dict]:
    delim = "\t" if path.lower().endswith(".tsv") else ","
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=delim)
        fields = reader.fieldnames or []
        if word_col not in fields or rt_col not in fields:
            raise ValueError(f"Expected columns {word_col!r}, {rt_col!r} in {path}; got {fields}")
        if sent_col and sent_col not in fields:
            sent_col = None
        for r in reader:
            try:
                rt = float(r[rt_col])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(rt) or rt <= 0:
                continue
            w = (r[word_col] or "").strip()
            if not w:
                continue
            sid = str(r[sent_col]) if sent_col else "0"
            rows.append({"sentence_id": sid, "word": w, "rt": rt})
    return rows


# ── Exact word-aligned telemetry extraction ──────────────────────────────────
def _word_to_subwords(tok, words: Sequence[str], prefix_id: int, max_len: int) -> Tuple[List[int], List[Tuple[int, int]]]:
    """
    Tokenize words with leading spaces (matching ByteLevel BPE context) and track
    each word's [start, end) span in `input_ids`.
    """
    if tok is None:
        # Synthetic fallback: deterministic hash-based IDs
        ids = [prefix_id]
        spans = []
        for w in words:
            st = len(ids)
            wid = 4 + (abs(hash(w.lower())) % 1000)
            ids.append(wid)
            spans.append((st, len(ids)))
            if len(ids) >= max_len:
                break
        return ids[:max_len], [sp for sp in spans if sp[1] <= max_len]

    ids = [prefix_id]
    spans: List[Tuple[int, int]] = []
    for i, w in enumerate(words):
        piece = w if i == 0 else (" " + w)
        sub_ids = tok.encode(piece).ids
        if not sub_ids:
            continue
        if len(ids) + len(sub_ids) > max_len:
            break
        st = len(ids)
        ids.extend(sub_ids)
        spans.append((st, len(ids)))
    return ids, spans


@torch.no_grad()
def extract_word_records(
    model: RiemannianLMForCausalLM,
    tok,
    sentences: Sequence[Tuple[str, List[str], Optional[List[float]]]],
    device: torch.device,
    n_steps: Optional[int] = None,
    collect_endpoints: bool = False,
    prefix_mode: str = "eos",
) -> Tuple[List[Dict], float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Run model on sentences and align next-token surprisal + geometric telemetry
    to each word.

    Alignment note:
      surprisal[t]    = -log p(x_{t+1} | x_{<=t})
      telemetry[k][t] = geometry of the state predicting x_{t+1} from x_{<=t}
      So target token index `pos` (in [1, len(ids)-1]) maps to index `pos - 1`.
    """
    has_ode = model.model.ode is not None and model.model.metric is not None
    # train_babylm.py separates lines with eos_token_id and never emits bos_token_id,
    # so defaulting to eos avoids feeding an untrained BOS embedding at position 0.
    if prefix_mode == "eos":
        prefix_id = int(getattr(model.config, "eos_token_id", 2))
    else:
        prefix_id = int(getattr(model.config, "bos_token_id", 1))
    max_len = int(model.config.seq_len)
    steps = int(model.config.ode_steps_infer if n_steps is None else n_steps)

    records: List[Dict] = []
    tot_nll = 0.0
    tot_tok = 0
    endpoints_list: List[np.ndarray] = []
    labels_list: List[int] = []

    for sid, words, rts in sentences:
        ids, spans = _word_to_subwords(tok, words, prefix_id=prefix_id, max_len=max_len)
        if len(ids) < 2 or not spans:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits, telemetry = model.model.forward_logits(x, n_steps=steps, return_telemetry=has_ode)
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = x[:, 1:]
        surp = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)[0].cpu().numpy()
        # Next-token predictive entropy H(p(. | x_{<=t})) in nats
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)[0].cpu().numpy()
        tot_nll += float(surp.sum())
        tot_tok += int(surp.size)

        geo_np: Dict[str, np.ndarray] = {}
        if has_ode and telemetry is not None:
            for k in GEO_METRICS:
                if k in telemetry:
                    geo_np[k] = telemetry[k][0].float().cpu().numpy()  # (L,)

        z0_norm_np = None
        if has_ode:
            z0 = model.model.encoder(x)
            z0_norm_np = z0[0].float().norm(dim=-1).cpu().numpy()  # (L,)
            if collect_endpoints:
                z_fin, _, _, _, _, _ = model.model.ode.integrate(
                    z0, steps, dt=model.model.dt, return_token_stats=False
                )
                z_end_np = z_fin[0].float().cpu().numpy()  # (L, d)
            else:
                z_end_np = None
        else:
            z0_norm_np = model.model.encoder(x)[0].float().norm(dim=-1).cpu().numpy()
            z_end_np = None

        prev_rec: Optional[Dict] = None
        for wi, (st, en) in enumerate(spans):
            word = words[wi]
            cw = _clean_word(word)
            if not cw:
                continue
            # Target positions in ids are [st, en); corresponding prediction index is [st-1, en-1)
            p_st, p_en = st - 1, en - 1
            if p_st < 0 or p_en > surp.shape[0] or p_en <= p_st:
                continue
            rec: Dict = {
                "sentence_id": sid,
                "word": word,
                "clean_word": cw,
                "word_pos": wi,
                "is_func": int(cw in FUNCTION_WORDS),
                "char_len": len(cw),
                "n_subwords": en - st,
                "surprisal": float(surp[p_st:p_en].sum()),
                "entropy": float(entropy[p_st:p_en].mean()),
                "z0_norm": float(z0_norm_np[p_st:p_en].mean()),
            }
            if rts is not None:
                rec["rt"] = float(rts[wi])
            for k, arr in geo_np.items():
                if k == "path_length":
                    rec["path_length"] = float(arr[p_st:p_en].sum())
                    rec["path_length_mean"] = float(arr[p_st:p_en].mean())
                else:
                    rec[k] = float(arr[p_st:p_en].mean())
            # Spillover lag-1 covariates (same sentence/chunk only)
            if prev_rec is not None:
                rec["prev_surprisal"] = prev_rec["surprisal"]
                rec["prev_entropy"] = prev_rec["entropy"]
                rec["prev_is_func"] = prev_rec["is_func"]
                rec["prev_char_len"] = prev_rec["char_len"]
                rec["prev_n_subwords"] = prev_rec["n_subwords"]
                rec["prev_clean_word"] = prev_rec["clean_word"]
                rec["prev_z0_norm"] = prev_rec["z0_norm"]
                for k in ("path_length_mean", "detour_tax", "linearity", "log_det_g", "f_decay"):
                    if k in prev_rec:
                        rec[f"prev_{k}"] = prev_rec[k]
            prev_rec = rec
            records.append(rec)

            if z_end_np is not None and len(endpoints_list) < 1500:
                endpoints_list.append(z_end_np[p_en - 1])
                labels_list.append(rec["is_func"])

    ppl = math.exp(min(tot_nll / max(tot_tok, 1), 20.0))
    ep_arr = np.stack(endpoints_list, axis=0) if endpoints_list else None
    lb_arr = np.asarray(labels_list, dtype=np.int64) if labels_list else None
    return records, ppl, ep_arr, lb_arr


def attach_log_freq(records: List[Dict], freq_counts: Optional[Counter] = None) -> None:
    if freq_counts is None:
        freq_counts = Counter(r["clean_word"] for r in records)
    total = max(sum(freq_counts.values()), 1)
    for r in records:
        c = freq_counts.get(r["clean_word"], 0)
        r["log_freq"] = math.log((c + 1.0) / (total + 1.0))
        pw = r.get("prev_clean_word")
        if pw is not None:
            pc = freq_counts.get(pw, 0)
            r["prev_log_freq"] = math.log((pc + 1.0) / (total + 1.0))


# ── Analyses ─────────────────────────────────────────────────────────────────
def analyze_content_vs_function(records: List[Dict]) -> Dict:
    valid = [r for r in records if r["clean_word"]]
    is_fn = np.asarray([r["is_func"] for r in valid], dtype=bool)
    is_ct = ~is_fn
    if is_fn.sum() < 5 or is_ct.sum() < 5:
        return {"error": "insufficient content/function tokens"}

    controls = np.column_stack([
        np.asarray([r["log_freq"] for r in valid]),
        np.asarray([r["char_len"] for r in valid]),
        np.asarray([r["n_subwords"] for r in valid]),
    ])
    results: Dict[str, Dict] = {}
    for metric in ["surprisal"] + GEO_METRICS:
        if metric not in valid[0]:
            continue
        vals = np.asarray([r[metric] for r in valid], dtype=np.float64)
        raw = _welch_d(vals[is_ct], vals[is_fn])
        # Residualize on log_freq + char_len + n_subwords
        _, _, resid, _ = _ols_fit(controls, vals)
        ctrl = _welch_d(resid[is_ct], resid[is_fn])
        results[metric] = {
            "content_mean": _safe_float(raw["mean_a"]),
            "content_std": _safe_float(raw["std_a"]),
            "function_mean": _safe_float(raw["mean_b"]),
            "function_std": _safe_float(raw["std_b"]),
            "cohens_d_raw": _safe_float(raw["cohens_d"]),
            "t_raw": _safe_float(raw["t"]),
            "p_raw": _safe_float(raw["p"]),
            "cohens_d_controlled": _safe_float(ctrl["cohens_d"]),
            "t_controlled": _safe_float(ctrl["t"]),
            "p_controlled": _safe_float(ctrl["p"]),
        }
    return results


def analyze_reading_times(records: List[Dict]) -> Dict:
    rt_recs = [r for r in records if "rt" in r]
    if len(rt_recs) < 30:
        return {"error": f"too few reading-time tokens ({len(rt_recs)})"}

    y = np.asarray([r["rt"] for r in rt_recs], dtype=np.float64)
    X_ctrl = np.column_stack([
        np.asarray([r["log_freq"] for r in rt_recs]),
        np.asarray([r["char_len"] for r in rt_recs]),
        np.asarray([r["n_subwords"] for r in rt_recs]),
    ])
    surp = np.asarray([r["surprisal"] for r in rt_recs], dtype=np.float64)
    X_base = np.column_stack([X_ctrl, surp])

    _, r2_ctrl, _, _ = _ols_fit(X_ctrl, y)
    _, r2_base, resid_base, _ = _ols_fit(X_base, y)

    out: Dict = {
        "n_words": len(rt_recs),
        "r2_controls": _safe_float(r2_ctrl),
        "r2_controls_plus_surprisal": _safe_float(r2_base),
        "delta_r2_surprisal": _safe_float(r2_base - r2_ctrl),
        "features": {},
    }

    cand_geo = ["path_length", "path_length_mean", "log_det_g", "detour_tax", "linearity", "f_decay"]
    present_geo = [g for g in cand_geo if g in rt_recs[0]]
    for g in present_geo:
        gv = np.asarray([r[g] for r in rt_recs], dtype=np.float64)
        X_full = np.column_stack([X_base, gv])
        _, r2_full, _, _ = _ols_fit(X_full, y)
        st = _ols_coef_stats(X_full, y, col_idx=X_base.shape[1])
        cv_gain = _cv_mse_diff(X_base, X_full, y, n_folds=5)
        out["features"][g] = {
            "pearson_rt": _safe_float(_pearson(gv, y)),
            "partial_r_resid_rt": _safe_float(_pearson(gv, resid_base)),
            "delta_r2_over_surprisal": _safe_float(r2_full - r2_base),
            "cv_mse_reduction": _safe_float(cv_gain),
            "beta_std": _safe_float(st["beta_std"]),
            "t": _safe_float(st["t"]),
            "p": _safe_float(st["p"]),
        }

    scale_inv_geo = [g for g in ("path_length_mean", "log_det_g", "detour_tax", "linearity", "f_decay") if g in rt_recs[0]]
    if scale_inv_geo:
        G_all = np.column_stack([np.asarray([r[g] for r in rt_recs]) for g in scale_inv_geo])
        X_all = np.column_stack([X_base, G_all])
        _, r2_all, _, _ = _ols_fit(X_all, y)
        out["all_geo_delta_r2_over_surprisal"] = _safe_float(r2_all - r2_base)
        out["all_geo_cv_mse_reduction"] = _safe_float(_cv_mse_diff(X_base, X_all, y, n_folds=5))

    # Strict confound-controlled + lag-1 spillover regression:
    # controls = log_freq, log_freq^2, char_len, n_subwords, word_pos, is_func,
    #            z0_norm, surprisal, entropy, prev_log_freq, prev_char_len,
    #            prev_is_func, prev_surprisal, prev_entropy, prev_z0_norm
    sp_recs = [r for r in rt_recs if "prev_surprisal" in r and "prev_log_freq" in r]
    if len(sp_recs) >= 50:
        ys = np.asarray([r["rt"] for r in sp_recs], dtype=np.float64)
        lf = np.asarray([r["log_freq"] for r in sp_recs], dtype=np.float64)
        X_strict = np.column_stack([
            lf,
            lf ** 2,
            np.asarray([r["char_len"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["n_subwords"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["word_pos"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["is_func"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["z0_norm"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["surprisal"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["entropy"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["prev_log_freq"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["prev_char_len"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["prev_is_func"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["prev_surprisal"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["prev_entropy"] for r in sp_recs], dtype=np.float64),
            np.asarray([r["prev_z0_norm"] for r in sp_recs], dtype=np.float64),
        ])
        _, r2_strict, resid_strict, _ = _ols_fit(X_strict, ys)
        strict_out: Dict = {
            "n_words": len(sp_recs),
            "r2_strict_base": _safe_float(r2_strict),
            "features": {},
        }
        strict_cands = [
            g for g in (
                "path_length_mean", "log_det_g", "detour_tax", "linearity", "f_decay",
                "prev_path_length_mean", "prev_log_det_g", "prev_detour_tax", "prev_linearity", "prev_f_decay",
            ) if g in sp_recs[0]
        ]
        for g in strict_cands:
            gv = np.asarray([r[g] for r in sp_recs], dtype=np.float64)
            Xf = np.column_stack([X_strict, gv])
            _, r2f, _, _ = _ols_fit(Xf, ys)
            st = _ols_coef_stats(Xf, ys, col_idx=X_strict.shape[1])
            strict_out["features"][g] = {
                "partial_r": _safe_float(_pearson(gv, resid_strict)),
                "delta_r2": _safe_float(r2f - r2_strict),
                "cv_mse_reduction": _safe_float(_cv_mse_diff(X_strict, Xf, ys, n_folds=5)),
                "beta_std": _safe_float(st["beta_std"]),
                "t": _safe_float(st["t"]),
                "p": _safe_float(st["p"]),
            }
        if strict_cands:
            Ga = np.column_stack([np.asarray([r[g] for r in sp_recs]) for g in strict_cands])
            Xa = np.column_stack([X_strict, Ga])
            _, r2a, _, _ = _ols_fit(Xa, ys)
            strict_out["all_geo_delta_r2"] = _safe_float(r2a - r2_strict)
            strict_out["all_geo_cv_mse_reduction"] = _safe_float(_cv_mse_diff(X_strict, Xa, ys, n_folds=5))
        out["strict_spillover"] = strict_out
    return out


def endpoint_basin_separation(endpoints: Optional[np.ndarray], labels: Optional[np.ndarray]) -> Optional[float]:
    """
    Mean within-class minus between-class cosine similarity of ODE endpoints z_T
    (content vs. function). Positive values indicate geometric basin separation.
    """
    if endpoints is None or labels is None or len(endpoints) < 20:
        return None
    norms = np.linalg.norm(endpoints, axis=1, keepdims=True) + 1e-8
    E = endpoints / norms
    sim = E @ E.T
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(same, False)
    diff = labels[:, None] != labels[None, :]
    if same.sum() == 0 or diff.sum() == 0:
        return None
    return float(sim[same].mean() - sim[diff].mean())


def _save_word_csv(records: List[Dict], path: str) -> None:
    agg: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        agg[r["clean_word"]].append(r)
    cols = ["word", "count", "is_func", "char_len", "surprisal"] + [
        k for k in GEO_METRICS if records and k in records[0]
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for cw, items in sorted(agg.items(), key=lambda kv: -len(kv[1])):
            row = {
                "word": cw,
                "count": len(items),
                "is_func": items[0]["is_func"],
                "char_len": items[0]["char_len"],
                "surprisal": f"{np.mean([it['surprisal'] for it in items]):.4f}",
            }
            for k in GEO_METRICS:
                if k in items[0]:
                    row[k] = f"{np.mean([it[k] for it in items]):.5f}"
            w.writerow(row)


def _fmt(v: Optional[float], spec: str = "+.3f") -> str:
    return "   n/a" if v is None else format(v, spec)


def _try_plot_milestones(rows: List[Dict], out_path: str) -> None:
    if len(rows) < 2:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    xs = [r["words_seen"] / 1e6 for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].plot(xs, [r["ppl"] for r in rows], marker="o")
    axes[0, 0].set_title("Probe Perplexity")
    axes[0, 0].set_xlabel("Words seen (M)")
    axes[0, 0].set_ylabel("PPL")

    axes[0, 1].plot(xs, [r.get("log_det_g_std") if r.get("log_det_g_std") is not None else np.nan for r in rows], marker="o", label="std(log det g)")
    axes[0, 1].plot(xs, [r.get("detour_tax_mean") if r.get("detour_tax_mean") is not None else np.nan for r in rows], marker="s", label="detour tax")
    axes[0, 1].set_title("Manifold Warping & Detour Tax")
    axes[0, 1].set_xlabel("Words seen (M)")
    axes[0, 1].legend()

    axes[1, 0].plot(xs, [r.get("cf_d_log_det_ctrl") if r.get("cf_d_log_det_ctrl") is not None else np.nan for r in rows], marker="o", label="log det g (ctrl)")
    axes[1, 0].plot(xs, [r.get("cf_d_detour_ctrl") if r.get("cf_d_detour_ctrl") is not None else np.nan for r in rows], marker="s", label="detour tax (ctrl)")
    axes[1, 0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1, 0].set_title("Content vs Function Cohen's d (controlled)")
    axes[1, 0].set_xlabel("Words seen (M)")
    axes[1, 0].legend()

    axes[1, 1].plot(xs, [r.get("endpoint_sep") if r.get("endpoint_sep") is not None else np.nan for r in rows], marker="o", label="endpoint cos-sep")
    axes[1, 1].plot(xs, [r.get("f_decay_mean") if r.get("f_decay_mean") is not None else np.nan for r in rows], marker="s", label="f_decay")
    axes[1, 1].set_title("Basin Formation & Settling")
    axes[1, 1].set_xlabel("Words seen (M)")
    axes[1, 1].legend()

    for ax in axes.ravel():
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved milestone plot -> {out_path}")


def _extract_words_seen(ckpt_path: str) -> int:
    if os.path.isfile(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and "words_seen" in ck:
                return int(ck["words_seen"])
        except Exception:
            pass
    m = re.search(r"(\d+)M", os.path.basename(ckpt_path))
    if m:
        return int(m.group(1)) * 1_000_000
    m = re.search(r"(\d+)", os.path.basename(ckpt_path))
    return int(m.group(1)) if m else 0


def main():
    p = argparse.ArgumentParser(description="Psycholinguistic evaluation for RIEMANN")
    p.add_argument("--ckpt", default=None, help="Single .pt checkpoint or HF model directory")
    p.add_argument("--milestones-dir", default=None, help="Directory of milestone .pt checkpoints")
    p.add_argument("--tokenizer", default=None, help="Path to local tokenizer.json or directory")
    p.add_argument("--corpus", default=None, help="Held-out text file or directory for word analysis")
    p.add_argument("--max-lines", type=int, default=200)
    p.add_argument("--reading-times", default=None, help="Optional CSV/TSV with word reading times")
    p.add_argument("--word-col", default="word")
    p.add_argument("--rt-col", default="rt")
    p.add_argument("--sent-col", default="sentence_id")
    p.add_argument("--n-steps", type=int, default=None, help="Override ODE inference steps")
    p.add_argument("--prefix-mode", choices=["eos", "bos"], default="eos",
                   help="Context prefix token (default 'eos' to match train_babylm.py packing)")
    p.add_argument("--synthetic", action="store_true", help="Run smoke test on synthetic sentences/RTs")
    p.add_argument("--out-dir", default="eval_psycholing")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(get_device())

    # Collect checkpoints
    ckpts: List[str] = []
    if args.milestones_dir:
        ckpts = sorted(glob.glob(os.path.join(args.milestones_dir, "*.pt")))
    if args.ckpt:
        ckpts.append(args.ckpt)
    if not ckpts:
        raise ValueError("Provide --ckpt or --milestones-dir")

    tok = None if args.synthetic else _load_tokenizer(args.tokenizer)

    # Build probe sentences & optional reading-time sentences
    corpus_sents: List[Tuple[str, List[str], Optional[List[float]]]] = []
    rt_sents: List[Tuple[str, List[str], Optional[List[float]]]] = []
    if args.synthetic:
        raw_lines, rt_rows = _synthetic_sentences()
        corpus_sents = [(f"syn_{i}", s.split(), None) for i, s in enumerate(raw_lines)]
        by_sid: Dict[str, Tuple[List[str], List[float]]] = defaultdict(lambda: ([], []))
        for r in rt_rows:
            by_sid[r["sentence_id"]][0].append(r["word"])
            by_sid[r["sentence_id"]][1].append(r["rt"])
        rt_sents = [(f"rt_{sid}", ws, rts) for sid, (ws, rts) in by_sid.items()]
    else:
        if args.corpus:
            raw_lines = _load_lines(args.corpus, max_lines=args.max_lines)
            corpus_sents = [(f"c_{i}", s.split(), None) for i, s in enumerate(raw_lines)]
        if args.reading_times:
            rt_rows = _load_reading_times(args.reading_times, args.word_col, args.rt_col, args.sent_col)
            by_sid = defaultdict(lambda: ([], []))
            for r in rt_rows:
                by_sid[r["sentence_id"]][0].append(r["word"])
                by_sid[r["sentence_id"]][1].append(r["rt"])
            rt_sents = [(f"rt_{sid}", ws, rts) for sid, (ws, rts) in by_sid.items()]
    if not corpus_sents and not rt_sents:
        raise ValueError("Provide --corpus, --reading-times, or --synthetic")

    # Shared unigram frequency table from corpus (+ RT text if corpus missing)
    freq_counts: Counter = Counter()
    for _, ws, _ in (corpus_sents if corpus_sents else rt_sents):
        for w in ws:
            cw = _clean_word(w)
            if cw:
                freq_counts[cw] += 1

    # Evaluate each checkpoint
    milestone_rows: List[Dict] = []
    full_report: Dict = {"device": str(device), "checkpoints": []}
    word_geo_by_ckpt: List[Dict[str, Dict[str, float]]] = []
    last_records: List[Dict] = []

    for ck_path in ckpts:
        words_seen = _extract_words_seen(ck_path)
        print(f"\n=== Evaluating {ck_path} (words_seen={words_seen:,}) ===")
        model = load_wrapper(ck_path, device)
        has_ode = model.model.ode is not None and model.model.metric is not None

        probe_sents = corpus_sents if corpus_sents else rt_sents
        recs, ppl, ep_arr, lb_arr = extract_word_records(
            model, tok, probe_sents, device, n_steps=args.n_steps,
            collect_endpoints=has_ode, prefix_mode=args.prefix_mode,
        )
        attach_log_freq(recs, freq_counts)
        cf_res = analyze_content_vs_function(recs)
        ep_sep = endpoint_basin_separation(ep_arr, lb_arr) if has_ode else None

        rt_res = None
        if rt_sents:
            rt_recs, _, _, _ = extract_word_records(
                model, tok, rt_sents, device, n_steps=args.n_steps,
                collect_endpoints=False, prefix_mode=args.prefix_mode,
            )
            attach_log_freq(rt_recs, freq_counts)
            rt_res = analyze_reading_times(rt_recs)

        summary_row: Dict = {
            "checkpoint": os.path.basename(ck_path),
            "words_seen": words_seen,
            "ppl": ppl,
            "endpoint_sep": ep_sep,
        }
        if has_ode and recs:
            for k in GEO_METRICS:
                vals = np.asarray([r[k] for r in recs if k in r], dtype=np.float64)
                if len(vals):
                    summary_row[f"{k}_mean"] = float(vals.mean())
                    summary_row[f"{k}_std"] = float(vals.std())
        if isinstance(cf_res, dict) and "log_det_g" in cf_res:
            summary_row["cf_d_log_det_raw"] = cf_res["log_det_g"]["cohens_d_raw"]
            summary_row["cf_d_log_det_ctrl"] = cf_res["log_det_g"]["cohens_d_controlled"]
        if isinstance(cf_res, dict) and "detour_tax" in cf_res:
            summary_row["cf_d_detour_raw"] = cf_res["detour_tax"]["cohens_d_raw"]
            summary_row["cf_d_detour_ctrl"] = cf_res["detour_tax"]["cohens_d_controlled"]
        if isinstance(rt_res, dict) and "all_geo_delta_r2_over_surprisal" in rt_res:
            summary_row["rt_all_geo_delta_r2"] = rt_res["all_geo_delta_r2_over_surprisal"]

        milestone_rows.append(summary_row)
        full_report["checkpoints"].append({
            "path": ck_path,
            "summary": summary_row,
            "content_vs_function": cf_res,
            "reading_times": rt_res,
        })

        # Per-word mean map for cross-milestone stability correlation
        wmap: Dict[str, Dict[str, float]] = {}
        by_w: Dict[str, List[Dict]] = defaultdict(list)
        for r in recs:
            by_w[r["clean_word"]].append(r)
        for cw, items in by_w.items():
            wmap[cw] = {
                k: float(np.mean([it[k] for it in items]))
                for k in GEO_METRICS if k in items[0]
            }
        word_geo_by_ckpt.append(wmap)
        last_records = recs

        # Console summary
        print(f"  ppl={ppl:.2f} | endpoint_sep={ep_sep}")
        if isinstance(cf_res, dict):
            print("  Content vs Function:")
            for m in ["surprisal", "log_det_g", "detour_tax", "path_length", "linearity", "f_decay"]:
                if m in cf_res:
                    c = cf_res[m]
                    print(
                        f"    {m:12s}  ct={_fmt(c['content_mean'], '+.4f')}  fn={_fmt(c['function_mean'], '+.4f')}  "
                        f"d_raw={_fmt(c['cohens_d_raw'])}  d_ctrl={_fmt(c['cohens_d_controlled'])} "
                        f"(p={_fmt(c['p_controlled'], '.2e')})"
                    )
        if isinstance(rt_res, dict) and "features" in rt_res:
            print(
                f"  Reading times (n={rt_res['n_words']}): "
                f"R²_ctrl={_fmt(rt_res['r2_controls'], '.4f')}, +surp={_fmt(rt_res['r2_controls_plus_surprisal'], '.4f')}, "
                f"all_geo ΔR²={_fmt(rt_res.get('all_geo_delta_r2_over_surprisal'), '+.5f')}"
            )
            for g, fv in rt_res["features"].items():
                print(
                    f"    {g:16s}  r={_fmt(fv['pearson_rt'])}  partial_r={_fmt(fv['partial_r_resid_rt'])}  "
                    f"ΔR²={_fmt(fv['delta_r2_over_surprisal'], '+.5f')}  "
                    f"cv={_fmt(fv['cv_mse_reduction'], '+.2f')}  "
                    f"t={_fmt(fv['t'], '+.2f')} (p={_fmt(fv['p'], '.2e')})"
                )
            ss = rt_res.get("strict_spillover")
            if ss and "features" in ss:
                print(
                    f"  STRICT + spillover (n={ss['n_words']}): "
                    f"R²_base={_fmt(ss['r2_strict_base'], '.4f')}, "
                    f"all_geo ΔR²={_fmt(ss.get('all_geo_delta_r2'), '+.5f')}, "
                    f"cv={_fmt(ss.get('all_geo_cv_mse_reduction'), '+.2f')}"
                )
                for g, fv in ss["features"].items():
                    print(
                        f"    {g:22s}  pr={_fmt(fv['partial_r'])}  "
                        f"ΔR²={_fmt(fv['delta_r2'], '+.5f')}  "
                        f"cv={_fmt(fv['cv_mse_reduction'], '+.2f')}  "
                        f"t={_fmt(fv['t'], '+.2f')} (p={_fmt(fv['p'], '.2e')})"
                    )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Cross-milestone correlation with final checkpoint
    if len(word_geo_by_ckpt) >= 2:
        final_map = word_geo_by_ckpt[-1]
        for i, wmap in enumerate(word_geo_by_ckpt):
            common = sorted(set(wmap) & set(final_map))
            if len(common) >= 10:
                for k in ("log_det_g", "detour_tax"):
                    if all(k in wmap[w] and k in final_map[w] for w in common):
                        a = np.asarray([wmap[w][k] for w in common])
                        b = np.asarray([final_map[w][k] for w in common])
                        milestone_rows[i][f"corr_final_{k}"] = _pearson(a, b)

    # Save artifacts
    json_path = os.path.join(args.out_dir, "psycholing_summary.json")
    with open(json_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved JSON report -> {json_path}")

    csv_keys = sorted({k for r in milestone_rows for k in r.keys()})
    ms_csv = os.path.join(args.out_dir, "milestones_dynamics.csv")
    with open(ms_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys)
        w.writeheader()
        w.writerows(milestone_rows)
    print(f"Saved milestone CSV -> {ms_csv}")

    if last_records:
        wg_csv = os.path.join(args.out_dir, "word_geometry.csv")
        _save_word_csv(last_records, wg_csv)
        print(f"Saved word geometry CSV -> {wg_csv}")

    _try_plot_milestones(milestone_rows, os.path.join(args.out_dir, "basin_dynamics.png"))


if __name__ == "__main__":
    main()
