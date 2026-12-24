#!/usr/bin/env python3
"""
Crash-proof BabyLM training pipeline for Riemannian Neural ODEs.

Features tailored for Google Colab Pro + BabyLM Strict-Small / Strict:
  - Trains a BPE tokenizer strictly from scratch on your BabyLM train split
    (or accepts a local tokenizer.json / HF tokenizer directory — no external
    pretrained weights or tokenizers).
  - Pre-tokenizes corpus into contiguous memory-mapped uint16 `.bin` files
    for instant startup and exact deterministic cursor resume.
  - Strictly enforces BabyLM words-seen & epoch budgets (default Strict-Small:
    100M words seen, <= 10 epochs).
  - Mixed precision (bf16/fp16/fp32) backbone with fp32 Cholesky Woodbury solves.
  - Atomic checkpoint writes (`.tmp` -> `os.replace`) to Google Drive so a
    Colab disconnect never corrupts `latest.pt`.
  - Saves permanent milestone checkpoints (1M, 2M, 5M, 10M, 20M, 40M, 60M, 80M,
    100M words seen) for AoA and basin-formation evaluation.
  - Appends structured JSONL logs to `<out_dir>/metrics.jsonl`.

Usage on Colab:
  python train_babylm.py \\
    --config configs/ablation_d2_diag_lr_r64.json \\
    --data-dir /content/babylm_data/train_10M \\
    --val-dir  /content/babylm_data/dev \\
    --out-dir  /content/drive/MyDrive/riemann/strict_small_r64_seed42 \\
    --resume auto

Quick synthetic smoke test:
  python train_babylm.py --config configs/ablation_d2_diag_lr_r64.json \\
    --synthetic --steps 20 --batch 4 --out-dir /tmp/riemann_smoke
"""
import argparse
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import ModelConfig, TrainingConfig, load_config, save_config
from riemannian_model import RiemannianODEModel, get_device


# ── Reproducibility & RNG checkpointing ──────────────────────────────────────
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> Dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = [s.detach().to(device="cpu", dtype=torch.uint8) for s in state["torch_cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


# ── Atomic file save ─────────────────────────────────────────────────────────
def atomic_torch_save(obj: Dict, path: str) -> None:
    """Write checkpoint atomically so mid-write disconnects never corrupt it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


# ── Corpus & from-scratch tokenizer ──────────────────────────────────────────
def list_corpus_files(data_dir: str) -> List[str]:
    if os.path.isfile(data_dir):
        return [data_dir]
    patterns = ("*.train", "*.dev", "*.test", "*.txt")
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(data_dir, pat)))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No corpus files ({patterns}) found in {data_dir}")
    return files


def count_words(files: List[str]) -> int:
    total = 0
    for path in files:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                total += len(line.split())
    return total


def train_bpe_tokenizer(
    files: List[str],
    vocab_size: int,
    out_path: str,
    pad_token: str = "<pad>",
    unk_token: str = "<unk>",
    bos_token: str = "<bos>",
    eos_token: str = "<eos>",
) -> str:
    """Train a ByteLevel BPE tokenizer strictly from scratch on BabyLM train files."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token=unk_token))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    special_tokens = [pad_token, bos_token, eos_token, unk_token]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
    )
    tok.train(files=files, trainer=trainer)
    tok.save(out_path)
    print(f"Trained from-scratch BPE tokenizer (vocab={tok.get_vocab_size()}) -> {out_path}")
    return out_path


def load_local_tokenizer(path: str):
    """Load a local `tokenizers` JSON file (or directory containing tokenizer.json)."""
    from tokenizers import Tokenizer

    tok_file = os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path
    if not os.path.isfile(tok_file):
        raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")
    return Tokenizer.from_file(tok_file)


def tokenize_to_bin(
    files: List[str],
    tok,
    out_bin: str,
    meta_path: str,
    eos_token_id: int = 2,
    chunk_lines: int = 8192,
) -> Dict:
    """Stream-tokenize text files into a flat uint16 (or uint32) binary file."""
    vocab_size = tok.get_vocab_size()
    dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)

    total_tokens = 0
    total_words = 0
    t0 = time.time()
    tmp_bin = out_bin + ".tmp"

    with open(tmp_bin, "wb") as fout:
        for path in files:
            buf: List[str] = []
            with open(path, "r", encoding="utf-8", errors="replace") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    total_words += len(s.split())
                    buf.append(s)
                    if len(buf) >= chunk_lines:
                        encs = tok.encode_batch(buf)
                        ids_flat: List[int] = []
                        for e in encs:
                            ids_flat.extend(e.ids)
                            ids_flat.append(eos_token_id)
                        arr = np.asarray(ids_flat, dtype=dtype)
                        arr.tofile(fout)
                        total_tokens += int(arr.size)
                        buf.clear()
            if buf:
                encs = tok.encode_batch(buf)
                ids_flat = []
                for e in encs:
                    ids_flat.extend(e.ids)
                    ids_flat.append(eos_token_id)
                arr = np.asarray(ids_flat, dtype=dtype)
                arr.tofile(fout)
                total_tokens += int(arr.size)
                buf.clear()

    os.replace(tmp_bin, out_bin)
    meta = {
        "files": files,
        "vocab_size": int(vocab_size),
        "dtype": str(np.dtype(dtype)),
        "total_tokens": int(total_tokens),
        "total_words": int(total_words),
        "words_per_token": float(total_words) / max(total_tokens, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(
        f"Tokenized {total_words:,} words -> {total_tokens:,} tokens "
        f"({meta['words_per_token']:.4f} words/tok) in {time.time()-t0:.1f}s -> {out_bin}"
    )
    return meta


# ── Deterministic packed memmap sampler ──────────────────────────────────────
class PackedMemmapSampler:
    """
    Deterministic epoch-based contiguous chunk sampler over a flat token array.

    Stores only `(epoch, cursor, seed)` in checkpoints for exact resume without
    fast-forwarding or re-loading datasets into RAM.
    """
    def __init__(
        self,
        tokens: np.ndarray,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        words_per_token: float = 0.8,
        shuffle_blocks: bool = True,
    ):
        self.tokens = tokens
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.base_seed = int(seed)
        self.words_per_token = float(words_per_token)
        self.shuffle_blocks = shuffle_blocks

        self.n_blocks = (len(tokens) - 1) // self.seq_len
        if self.n_blocks < batch_size:
            raise ValueError(
                f"Corpus has only {self.n_blocks} blocks of len {seq_len}, "
                f"smaller than batch_size={batch_size}"
            )
        self.epoch = 0
        self.cursor = 0
        self._order = self._build_order(self.epoch)

    def _build_order(self, epoch: int) -> np.ndarray:
        order = np.arange(self.n_blocks, dtype=np.int64)
        if self.shuffle_blocks:
            rng = np.random.default_rng(self.base_seed + epoch * 1009)
            rng.shuffle(order)
        return order

    def state_dict(self) -> Dict:
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state: Dict) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.cursor = int(state.get("cursor", 0))
        self._order = self._build_order(self.epoch)

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Returns (x, y, n_tokens, approx_words)."""
        if self.cursor + self.batch_size > self.n_blocks:
            self.epoch += 1
            self.cursor = 0
            self._order = self._build_order(self.epoch)

        block_ids = self._order[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size

        starts = block_ids * self.seq_len
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for i, s in enumerate(starts):
            chunk = self.tokens[s:s + self.seq_len + 1]
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]

        x_t = torch.from_numpy(xs).to(device, non_blocking=(device.type == "cuda"))
        y_t = torch.from_numpy(ys).to(device, non_blocking=(device.type == "cuda"))
        n_tok = self.batch_size * self.seq_len
        n_words = int(round(n_tok * self.words_per_token))
        return x_t, y_t, n_tok, n_words


# ── LR schedule ──────────────────────────────────────────────────────────────
def build_lr_scheduler(opt: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def resolve_amp(amp_dtype: str, device: torch.device):
    if device.type != "cuda" or amp_dtype == "fp32":
        return False, torch.float32
    if amp_dtype == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        return True, torch.float16
    if amp_dtype == "fp16":
        return True, torch.float16
    raise ValueError(f"Unknown amp_dtype: {amp_dtype}")


# ── Evaluation ───────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_memmap(
    model: RiemannianODEModel,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    n_steps: int,
    dt: float,
    use_amp: bool,
    dtype: torch.dtype,
    max_batches: int = 50,
) -> Dict[str, float]:
    model.eval()
    sampler = PackedMemmapSampler(
        val_tokens, seq_len=seq_len, batch_size=batch_size, seed=0, shuffle_blocks=False
    )
    n_eval = min(max_batches, sampler.n_blocks // batch_size)
    tot_loss = tot_lin = tot_ld = tot_decay = 0.0
    for _ in range(max(n_eval, 1)):
        x, y, _, _ = sampler.next_batch(device)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            loss, _, _, diag = model(x, y, n_steps=n_steps, dt=dt)
        tot_loss += loss.item()
        tot_lin += diag["linearity"]
        tot_ld += diag["log_det"]
        tot_decay += diag["f_decay"]
    model.train()
    denom = max(n_eval, 1)
    avg_loss = tot_loss / denom
    return {
        "val_loss": avg_loss,
        "val_ppl": math.exp(min(avg_loss, 20.0)),
        "val_linearity": tot_lin / denom,
        "val_log_det": tot_ld / denom,
        "val_f_decay": tot_decay / denom,
    }


def _save_milestone(out_dir: str, milestone_w: int, payload: Dict) -> str:
    ms_dir = os.path.join(out_dir, "milestones")
    os.makedirs(ms_dir, exist_ok=True)
    if milestone_w >= 1_000_000 and milestone_w % 1_000_000 == 0:
        label = f"words_{milestone_w // 1_000_000:03d}M.pt"
    else:
        label = f"words_{milestone_w}.pt"
    ms_path = os.path.join(ms_dir, label)
    atomic_torch_save(payload, ms_path)
    return ms_path


def _param_groups(model: RiemannianODEModel, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower() or "embed" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _make_model(model_cfg: ModelConfig, train_cfg: TrainingConfig) -> RiemannianODEModel:
    return RiemannianODEModel(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        n_heads=model_cfg.n_heads,
        n_layers=model_cfg.n_enc_layers,
        max_len=model_cfg.seq_len,
        dropout=model_cfg.dropout,
        backbone=model_cfg.backbone,
        metric_type=model_cfg.metric_type,
        metric_rank=model_cfg.metric_rank,
        metric_alpha=model_cfg.metric_alpha,
        metric_hidden_dim=model_cfg.metric_hidden_dim,
        epsilon=model_cfg.epsilon,
        log_scale_bound=model_cfg.log_scale_bound,
        integrator=model_cfg.integrator,
        ode_hidden_mult=model_cfg.ode_hidden_mult,
        ode_checkpoint=model_cfg.ode_checkpoint,
        ode_position=model_cfg.ode_position,
        post_ode_norm=model_cfg.post_ode_norm,
        scale_logits=model_cfg.scale_logits,
        dt=train_cfg.dt,
        ode_steps_min=train_cfg.ode_steps_min,
        ode_steps_max=train_cfg.ode_steps_max,
        detach_log_det=model_cfg.detach_log_det,
        pad_token_id=model_cfg.pad_token_id,
        eos_token_id=model_cfg.eos_token_id,
        horizon_radius=model_cfg.horizon_radius,
        bump_strength=model_cfg.bump_strength,
        bump_width=model_cfg.bump_width,
        rotation=model_cfg.rotation,
    )


def prepare_data(args, model_cfg: ModelConfig, out_dir: str):
    if args.synthetic:
        rng = np.random.default_rng(1234)
        n_train = max(args.batch * (model_cfg.seq_len + 1) * 8, 65536)
        n_val = max(args.batch * (model_cfg.seq_len + 1) * 4, 16384)
        train_tokens = rng.integers(3, model_cfg.vocab_size, size=n_train, dtype=np.uint16)
        val_tokens = rng.integers(3, model_cfg.vocab_size, size=n_val, dtype=np.uint16)
        meta = {"words_per_token": 0.8, "total_words": int(n_train * 0.8), "total_tokens": n_train}
        return train_tokens, val_tokens, meta

    if not args.data_dir and not args.cache_dir:
        raise ValueError("Provide --data-dir (or a populated --cache-dir, or --synthetic for smoke testing).")

    cache_dir = args.cache_dir or os.path.join(out_dir, "data_cache")
    os.makedirs(cache_dir, exist_ok=True)
    tok_path = os.path.join(cache_dir, "tokenizer.json")

    train_files = None

    def _get_train_files():
        nonlocal train_files
        if train_files is None:
            if not args.data_dir:
                raise ValueError("Provide --data-dir (or reuse a populated --cache-dir).")
            train_files = list_corpus_files(args.data_dir)
        return train_files

    if args.tokenizer:
        tok = load_local_tokenizer(args.tokenizer)
    elif os.path.isfile(tok_path):
        tok = load_local_tokenizer(tok_path)
        print(f"Loaded existing tokenizer -> {tok_path}")
    else:
        train_bpe_tokenizer(_get_train_files(), vocab_size=model_cfg.vocab_size, out_path=tok_path)
        tok = load_local_tokenizer(tok_path)

    actual_vocab = tok.get_vocab_size()
    if actual_vocab != model_cfg.vocab_size:
        print(f"Note: updating model_cfg.vocab_size {model_cfg.vocab_size} -> {actual_vocab}")
        model_cfg.vocab_size = actual_vocab

    train_bin = os.path.join(cache_dir, f"train_v{actual_vocab}.bin")
    train_meta = os.path.join(cache_dir, f"train_v{actual_vocab}.meta.json")
    if os.path.isfile(train_bin) and os.path.isfile(train_meta):
        with open(train_meta) as f:
            meta = json.load(f)
    else:
        meta = tokenize_to_bin(_get_train_files(), tok, train_bin, train_meta, eos_token_id=model_cfg.eos_token_id)

    dtype = np.dtype(meta["dtype"])
    train_tokens = np.memmap(train_bin, dtype=dtype, mode="r")

    val_tokens = None
    if args.val_dir:
        val_bin = os.path.join(cache_dir, f"val_v{actual_vocab}.bin")
        val_meta = os.path.join(cache_dir, f"val_v{actual_vocab}.meta.json")
        if os.path.isfile(val_bin) and os.path.isfile(val_meta):
            with open(val_meta) as f:
                vmeta = json.load(f)
        else:
            val_files = list_corpus_files(args.val_dir)
            vmeta = tokenize_to_bin(val_files, tok, val_bin, val_meta, eos_token_id=model_cfg.eos_token_id)
        val_tokens = np.memmap(val_bin, dtype=np.dtype(vmeta["dtype"]), mode="r")

    return train_tokens, val_tokens, meta


def train(args) -> None:
    model_cfg, train_cfg = load_config(args.config)

    # CLI overrides
    if args.seq_len is not None:
        model_cfg.seq_len = args.seq_len
    if args.vocab_size is not None:
        model_cfg.vocab_size = args.vocab_size
    if args.metric_type is not None:
        model_cfg.metric_type = args.metric_type
    if args.metric_rank is not None:
        model_cfg.metric_rank = args.metric_rank
    if args.integrator is not None:
        model_cfg.integrator = args.integrator
    if args.ode_checkpoint:
        model_cfg.ode_checkpoint = True
    if args.batch is not None:
        train_cfg.batch = args.batch
    if args.grad_accum is not None:
        train_cfg.grad_accum = args.grad_accum
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.steps is not None:
        train_cfg.steps = args.steps
    if args.max_words is not None:
        train_cfg.max_words_seen = args.max_words
    if args.ode_steps is not None:
        train_cfg.ode_steps_train = args.ode_steps
        train_cfg.ode_steps_infer = args.ode_steps
    if args.amp_dtype is not None:
        train_cfg.amp_dtype = args.amp_dtype
    if args.tokenix_lambda is not None:
        train_cfg.tokenix_lambda = args.tokenix_lambda
    if args.tokenix_graph is not None:
        train_cfg.tokenix_graph = args.tokenix_graph
    if args.tokenix_mode is not None:
        train_cfg.tokenix_mode = args.tokenix_mode
    if args.tokenix_shuffle:
        train_cfg.tokenix_shuffle = True
    if args.tokenix_seed is not None:
        train_cfg.tokenix_seed = args.tokenix_seed

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    set_seed(train_cfg.seed)

    device = torch.device(get_device())
    use_amp, amp_dtype = resolve_amp(train_cfg.amp_dtype, device)
    use_scaler = use_amp and amp_dtype == torch.float16

    train_tokens, val_tokens, data_meta = prepare_data(args, model_cfg, out_dir)
    save_config(model_cfg, train_cfg, os.path.join(out_dir, "config.json"))

    model = _make_model(model_cfg, train_cfg).to(device)
    n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_met = sum(p.numel() for p in model.metric.parameters()) if model.metric is not None else 0
    n_ode = sum(p.numel() for p in model.ode.f.parameters()) if model.ode is not None else 0

    print("=" * 72)
    print(f"RIEMANN BabyLM | device={device} | amp={amp_dtype if use_amp else 'fp32'}")
    print(f"  metric={model_cfg.metric_type} (r={model_cfg.metric_rank}) | integrator={model_cfg.integrator} "
          f"| steps={train_cfg.ode_steps_train} | dt={train_cfg.dt}")
    print(f"  seq_len={model_cfg.seq_len} | vocab={model_cfg.vocab_size} | batch={train_cfg.batch}x{train_cfg.grad_accum}")
    print(f"  params={n_total/1e6:.2f}M (backbone={n_enc/1e6:.2f}M, ode.f={n_ode/1e6:.2f}M, metric={n_met/1e6:.2f}M)")
    tok_pen = None
    if train_cfg.tokenix_lambda > 0.0:
        from tokenix_penalty import build_tokenix_penalty

        cache_dir = args.cache_dir or os.path.join(out_dir, "data_cache")
        tok_src = args.tokenizer if args.tokenizer else os.path.join(cache_dir, "tokenizer.json")
        if args.synthetic and not args.tokenizer and not os.path.isfile(tok_src):
            raise ValueError("--tokenix-lambda > 0 with --synthetic requires --tokenizer <tokenizer.json>")
        tok_pen = build_tokenix_penalty(
            tok_src,
            graph=train_cfg.tokenix_graph,
            mode=train_cfg.tokenix_mode,
            shuffle=train_cfg.tokenix_shuffle,
            seed=train_cfg.tokenix_seed,
        ).to(device)
        tag = f"{train_cfg.tokenix_graph}:shuffled" if train_cfg.tokenix_shuffle else train_cfg.tokenix_graph
        print(
            f"  tokenix={tag} ({train_cfg.tokenix_mode}, λ={train_cfg.tokenix_lambda:g}) "
            f"| edges={tok_pen.n_edges:,} | active_vocab={tok_pen.n_active:,}/{tok_pen.n_vocab:,}"
        )
    print(f"  out_dir={out_dir}")
    print("=" * 72)

    opt = torch.optim.AdamW(
        _param_groups(model, train_cfg.weight_decay),
        lr=train_cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    sched = build_lr_scheduler(opt, train_cfg.steps, train_cfg.warmup_steps, train_cfg.min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    sampler = PackedMemmapSampler(
        train_tokens,
        seq_len=model_cfg.seq_len,
        batch_size=train_cfg.batch,
        seed=train_cfg.seed,
        words_per_token=data_meta.get("words_per_token", 0.8),
        shuffle_blocks=True,
    )

    step = 0
    words_seen = 0
    tokens_seen = 0
    saved_milestones = set()

    # ── Crash-proof resume ───────────────────────────────────────────────────
    resume_path = None
    if args.resume == "auto":
        candidate = os.path.join(out_dir, "latest.pt")
        if os.path.isfile(candidate):
            resume_path = candidate
    elif args.resume:
        resume_path = args.resume

    if resume_path:
        print(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        if "sampler" in ckpt:
            sampler.load_state_dict(ckpt["sampler"])
        if "rng" in ckpt:
            set_rng_state(ckpt["rng"])
        step = int(ckpt.get("step", 0))
        words_seen = int(ckpt.get("words_seen", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        saved_milestones = set(ckpt.get("saved_milestones", []))
        print(f"  Resumed at step={step}, words_seen={words_seen:,}, epoch={sampler.epoch}")

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    milestones = sorted(train_cfg.milestone_words or [])
    max_words = train_cfg.max_words_seen

    def build_ckpt_payload() -> Dict:
        return {
            "step": step,
            "words_seen": words_seen,
            "tokens_seen": tokens_seen,
            "epoch": sampler.epoch,
            "sampler": sampler.state_dict(),
            "saved_milestones": sorted(saved_milestones),
            "model_config": asdict(model_cfg),
            "train_config": asdict(train_cfg),
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "rng": get_rng_state(),
        }

    def save_latest_and_milestones(force_latest: bool = False):
        if force_latest or (train_cfg.save_every > 0 and step % train_cfg.save_every == 0):
            atomic_torch_save(build_ckpt_payload(), os.path.join(out_dir, "latest.pt"))
        for mw in milestones:
            if mw not in saved_milestones and words_seen >= mw:
                saved_milestones.add(mw)
                ms_path = _save_milestone(out_dir, mw, build_ckpt_payload())
                print(f"  [milestone] words_seen={words_seen:,} -> {ms_path}")

    running = {"loss": 0.0, "field": 0.0, "logdet": 0.0, "traj": 0.0, "decay": 0.0, "lin": 0.0, "tokx": 0.0}
    n_log = 0
    t_log = time.time()
    tokens_log = 0

    model.train()
    while step < train_cfg.steps:
        if max_words is not None and words_seen >= max_words:
            print(f"Reached max_words_seen={max_words:,}. Stopping.")
            break
        if sampler.epoch >= train_cfg.max_epochs:
            print(f"Reached max_epochs={train_cfg.max_epochs}. Stopping.")
            break

        opt.zero_grad(set_to_none=True)
        step_loss = step_field = step_ld = step_traj = step_decay = step_lin = 0.0

        for _ in range(train_cfg.grad_accum):
            x, y, n_tok, n_words = sampler.next_batch(device)
            tokens_seen += n_tok
            words_seen += n_words
            tokens_log += n_tok

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                final_loss, field_loss, metric_loss, z_loss, diag = model.compute_losses(
                    x, y, n_steps=train_cfg.ode_steps_train, dt=train_cfg.dt,
                    need_z_loss=(train_cfg.z_loss_weight > 0.0),
                )
                total_loss = (
                    final_loss
                    + train_cfg.lambda_field * field_loss
                    + train_cfg.lambda_metric * metric_loss
                    + train_cfg.z_loss_weight * z_loss
                ) / train_cfg.grad_accum

            scaler.scale(total_loss).backward()
            step_loss += final_loss.item() / train_cfg.grad_accum
            step_field += field_loss.item() / train_cfg.grad_accum
            step_ld += diag["log_det"] / train_cfg.grad_accum
            step_traj += diag["traj_norm"] / train_cfg.grad_accum
            step_decay += diag["f_decay"] / train_cfg.grad_accum
            step_lin += diag["linearity"] / train_cfg.grad_accum

        step_tokx = 0.0
        if tok_pen is not None:
            tok_raw = tok_pen(model.encoder.embed.weight)
            scaler.scale(train_cfg.tokenix_lambda * tok_raw).backward()
            step_tokx = float(tok_raw.item())

        scaler.unscale_(opt)
        if model.metric is not None:
            nn.utils.clip_grad_norm_(model.metric.parameters(), 0.5)
        nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
        if model.ode is not None:
            nn.utils.clip_grad_norm_(model.ode.f.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        running["loss"] += step_loss
        running["field"] += step_field
        running["logdet"] += step_ld
        running["traj"] += step_traj
        running["decay"] += step_decay
        running["lin"] += step_lin
        running["tokx"] += step_tokx
        n_log += 1

        if train_cfg.log_every > 0 and step % train_cfg.log_every == 0:
            elapsed = max(time.time() - t_log, 1e-6)
            tok_s = tokens_log / elapsed
            a = {k: v / n_log for k, v in running.items()}
            lr_now = sched.get_last_lr()[0]
            tokx_str = ""
            tokx_rec = {}
            if tok_pen is not None:
                edge_cos = tok_pen.edge_cosine(model.encoder.embed.weight)
                tokx_str = f"  tokx={a['tokx']:.3f}  tcos={edge_cos:+.3f}"
                tokx_rec = {"tokenix_loss": a["tokx"], "tokenix_edge_cos": edge_cos}
            print(
                f"step={step:>6}  words={words_seen/1e6:>6.2f}M  ep={sampler.epoch}  "
                f"loss={a['loss']:.4f}  field={a['field']:.4f}  ld={a['logdet']:+.3f}  "
                f"traj={a['traj']:.3f}  fDec={a['decay']:.3f}  lin={a['lin']:.3f}"
                f"{tokx_str}  lr={lr_now:.2e}  tok/s={tok_s:,.0f}"
            )
            with open(metrics_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "train",
                            "step": step,
                            "words_seen": words_seen,
                            "tokens_seen": tokens_seen,
                            "epoch": sampler.epoch,
                            "loss": a["loss"],
                            "field": a["field"],
                            "log_det": a["logdet"],
                            "traj_norm": a["traj"],
                            "f_decay": a["decay"],
                            "linearity": a["lin"],
                            **tokx_rec,
                            "lr": lr_now,
                            "tok_s": tok_s,
                        }
                    )
                    + "\n"
                )
            running = {k: 0.0 for k in running}
            n_log = 0
            tokens_log = 0
            t_log = time.time()

        if val_tokens is not None and train_cfg.eval_every > 0 and step % train_cfg.eval_every == 0:
            ev = evaluate_memmap(
                model,
                val_tokens,
                seq_len=model_cfg.seq_len,
                batch_size=train_cfg.batch,
                device=device,
                n_steps=train_cfg.ode_steps_infer,
                dt=train_cfg.dt,
                use_amp=use_amp,
                dtype=amp_dtype,
                max_batches=train_cfg.eval_max_batches,
            )
            print(
                f"  [eval] step={step} words={words_seen/1e6:.2f}M "
                f"val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.2f} "
                f"lin={ev['val_linearity']:.3f} ld={ev['val_log_det']:+.3f}"
            )
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"type": "eval", "step": step, "words_seen": words_seen, **ev}) + "\n")

        save_latest_and_milestones(force_latest=False)

    # Final atomic save
    save_latest_and_milestones(force_latest=True)
    print(f"Training finished at step={step}, words_seen={words_seen:,} -> {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="BabyLM training for Riemannian Neural ODEs")
    p.add_argument("--config", default="config.json")
    p.add_argument("--data-dir", default=None, help="BabyLM train corpus directory or file")
    p.add_argument("--val-dir", default=None, help="BabyLM dev/val corpus directory or file")
    p.add_argument("--cache-dir", default=None, help="Directory for tokenizer & .bin cache")
    p.add_argument("--tokenizer", default=None, help="Optional local tokenizer.json path or dir")
    p.add_argument("--out-dir", default="runs/riemann_babylm", help="Output/Drive checkpoint dir")
    p.add_argument("--resume", default="auto", help="'auto', checkpoint path, or '' to disable")
    p.add_argument("--synthetic", action="store_true", help="Run on random synthetic tokens")
    # Common overrides
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--metric-type", default=None)
    p.add_argument("--metric-rank", type=int, default=None)
    p.add_argument("--integrator", choices=["euler", "rk4"], default=None)
    p.add_argument("--ode-checkpoint", action="store_true",
                   help="Enable activation checkpointing per ODE step (cuts VRAM for r=64/rk4/seq=512)")
    p.add_argument("--ode-steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--max-words", type=int, default=None)
    p.add_argument("--amp-dtype", choices=["bf16", "fp16", "fp32"], default=None)
    p.add_argument("--tokenix-lambda", type=float, default=None,
                   help="Weight for Tokenix tokenizer-graph smoothness penalty on embeddings")
    p.add_argument("--tokenix-graph", choices=["prefix", "merge", "contain"], default=None)
    p.add_argument("--tokenix-mode", choices=["cosine", "rayleigh"], default=None)
    p.add_argument("--tokenix-shuffle", action="store_true",
                   help="Shuffle vertex labels (spectrum-matched structural control)")
    p.add_argument("--tokenix-seed", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
