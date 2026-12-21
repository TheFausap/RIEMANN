#!/usr/bin/env python3
"""
Riemannian Latent ODE — TinyStories  (v2: pure vector field)
============================================================
Architecture:
    tokens → encoder → z_0
    z evolves under   dz/dt = g⁻¹(z) · f_θ(z)
    z_final → out_proj → logits → cross-entropy loss

Run:
  pip install torch transformers datasets tokenizers tqdm
  python riemannian_ode.py [--config config.json] [--resume ckpt_v2_12000.pt]
"""
import os, pickle
import sys
import math
import time
import random
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset

from riemannian_model import (
    LearnedMetric,
    RiemannianODECell,
    RiemannianODEModel,
    TransformerEncoder,
    get_device,
)
from config import load_config


# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = get_device()
print(f"Device: {DEVICE}")

# ── Logging   ────────────────────────────────────────────────────────────────
class Tee:
    """Write to both stdout and a log file simultaneously."""
    def __init__(self, path):
        self.file = open(path, "a")
        self.stdout = sys.stdout
    def write(self, msg):
        self.stdout.write(msg)
        self.file.write(msg)
        self.file.flush()
    def flush(self):
        self.stdout.flush()
        self.file.flush()


# ── Dataset ──────────────────────────────────────────────────────────────────
class TinyStoriesDataset(Dataset):
    def __init__(self, tokenizer, split="train", max_samples=None, seq_len=192):
        from datasets import load_dataset
        try:
            from tqdm import tqdm
            has_tqdm = True
        except ImportError:
            has_tqdm = False
            print("  (install tqdm for a progress bar: pip install tqdm)")

        cap_str = f"{max_samples:,}" if max_samples else "all"
        print(f"Loading TinyStories ({split}, cap={cap_str})…")

        self.tok  = tokenizer
        self.data = []

        CACHE = f"tinystories_cache_seq{seq_len}.pkl"

        if os.path.exists(CACHE):
            print(f"Loading from cache: {CACHE}")
            with open(CACHE, "rb") as f:
                self.data = pickle.load(f)
            print(f"  Loaded {len(self.data):,} samples from cache")
            return

        t0 = time.time()
        print("  Fetching dataset metadata…", flush=True)
        ds = load_dataset("roneneldan/TinyStories", split=split, streaming=False)
        n_total = len(ds)
        print(f"  Dataset has {n_total:,} samples total  ({time.time()-t0:.1f}s)", flush=True)

        n_target = min(max_samples, n_total) if max_samples else n_total

        print(f"  Tokenizing {n_target:,} samples (SEQ_LEN={seq_len+1})…", flush=True)
        t1       = time.time()
        last_log = t1

        iterator = tqdm(enumerate(ds), total=n_target, unit="samples",
                        ncols=80) if has_tqdm else enumerate(ds)

        for i, row in iterator:
            if max_samples and i >= max_samples:
                break
            ids = tokenizer.encode(
                row["text"],
                truncation=True,
                max_length=seq_len + 1,
                padding="max_length",
                return_tensors="pt"
            )[0]
            self.data.append(ids)

            if not has_tqdm:
                now = time.time()
                if now - last_log >= 15.0:
                    pct        = (i + 1) / n_target * 100
                    elapsed    = now - t1
                    eta        = elapsed / (i + 1) * (n_target - i - 1)
                    throughput = (i + 1) / elapsed
                    print(f"    {i+1:>8,} / {n_target:,}  "
                          f"({pct:.1f}%)  "
                          f"{throughput:.0f} samples/s  "
                          f"ETA {eta/60:.1f}min", flush=True)
                    last_log = now

        elapsed = time.time() - t1
        print(f"  Done: {len(self.data):,} samples in {elapsed:.1f}s  "
              f"({len(self.data)/elapsed:.0f} samples/s)", flush=True)
        mem_mb = sum(t.element_size() * t.nelement() for t in self.data) / 1e6
        print(f"  Memory: ~{mem_mb:.0f} MB", flush=True)
        with open(CACHE, "wb") as f:
            pickle.dump(self.data, f)
        print(f"Saved cache → {CACHE}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids = self.data[idx]
        return ids[:-1], ids[1:]


# ── Streaming dataset ────────────────────────────────────────────────────────
class TinyStoriesStreamingDataset(IterableDataset):
    """
    Memory-efficient dataset that tokenizes on-the-fly from the HuggingFace
    streaming API. No pre-caching or pickle file — samples are decoded as
    needed. Uses a buffer shuffle so order is randomized without loading
    the full dataset into RAM.
    """
    def __init__(self, tokenizer, split="train", seq_len=192, buffer_size=10000):
        from datasets import load_dataset
        self.tok    = tokenizer
        self.seq_len = seq_len
        self.buffer_size = buffer_size
        self.ds     = load_dataset("roneneldan/TinyStories", split=split, streaming=True)

    def __iter__(self):
        buffer = []
        for row in self.ds:
            ids = self.tok.encode(
                row["text"],
                truncation=True,
                max_length=self.seq_len + 1,
                padding="max_length",
                return_tensors="pt",
            )[0]
            buffer.append((ids[:-1], ids[1:]))
            if len(buffer) >= self.buffer_size:
                random.shuffle(buffer)
                for item in buffer:
                    yield item
                buffer = []
        # Flush remaining
        if buffer:
            random.shuffle(buffer)
            for item in buffer:
                yield item


def _make_val_split(data, val_split=0.1, seed=42):
    """Split a list of (x, y) pairs into train/val by index."""
    random.seed(seed)
    n = len(data)
    n_val = max(1, int(n * val_split))
    idx = list(range(n))
    random.shuffle(idx)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    val_data  = [data[i] for i in val_idx]
    train_data = [data[i] for i in train_idx]
    return train_data, val_data


def evaluate(model, loader, device, n_steps=4, limit=None):
    """
    Run the model over a data loader and return avg cross-entropy loss
    plus perplexity. No field/metric penalties — pure language modeling
    score on held-out data.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss, _, _, _ = model(x, y, n_steps=n_steps)
            total_loss += loss.item()
            n_batches += 1
            if limit is not None and n_batches >= limit:
                break
    model.train()
    avg_loss = total_loss / max(n_batches, 1)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def train(model_cfg, train_cfg, resume=None, val_split=0.1):
    from transformers import AutoTokenizer
    sys.stdout = Tee("training_log.txt")

    print("=" * 70)
    print(" Riemannian Latent ODE  v2  ·  Pure Vector Field  ·  TinyStories")
    print("=" * 70)

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    vocab_size    = model_cfg.vocab_size

    model = RiemannianODEModel(
        vocab_size=vocab_size,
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
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params/1e6:.2f}M")
    print(f"  encoder : {sum(p.numel() for p in model.encoder.parameters())/1e6:.2f}M")
    if model.metric is not None:
        print(f"  metric  : {sum(p.numel() for p in model.metric.parameters())/1e6:.2f}M")
    if model.ode is not None:
        print(f"  ode.f   : {sum(p.numel() for p in model.ode.f.parameters())/1e6:.2f}M")

    param_groups = [{"params": model.encoder.parameters(), "lr": train_cfg.lr}]
    if model.metric is not None:
        param_groups.append({"params": model.metric.parameters(), "lr": train_cfg.lr})
    if model.ode is not None:
        param_groups.append({"params": model.ode.f.parameters(), "lr": train_cfg.lr})
    opt = torch.optim.AdamW(param_groups, lr=train_cfg.lr, weight_decay=1e-2)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_cfg.steps, eta_min=train_cfg.lr/10)

    # ── Resume ───────────────────────────────────────────────────────────────
    start_step = 0
    if resume:
        print(f"Resuming from checkpoint: {resume}")
        ckpt = torch.load(resume, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = ckpt.get("step", 0)
        print(f"  Resumed at step {start_step}")

    # ── Data ───────────────────────────────────────────────────────────────────
    use_streaming = train_cfg.streaming
    if use_streaming:
        ds = TinyStoriesStreamingDataset(tok, split="train", seq_len=model_cfg.seq_len)
        loader = DataLoader(ds, batch_size=train_cfg.batch,
                            num_workers=0, pin_memory=False, drop_last=True)
        # Streaming has no easy val split; use a small deterministic subset
        val_loader = None
    else:
        ds = TinyStoriesDataset(tok, split="train", max_samples=None,
                                seq_len=model_cfg.seq_len)
        # Held-out split (avoid loading the pickle cache twice)
        train_data, val_data = _make_val_split(ds.data, val_split=val_split)
        ds.data = train_data
        loader = DataLoader(ds, batch_size=train_cfg.batch, shuffle=True,
                            num_workers=0, pin_memory=False, drop_last=True)

        class _ListDataset(Dataset):
            def __init__(self, items):
                self.items = items
            def __len__(self):
                return len(self.items)
            def __getitem__(self, idx):
                ids = self.items[idx]
                return ids[:-1], ids[1:]

        val_loader = DataLoader(_ListDataset(val_data), batch_size=train_cfg.batch,
                                shuffle=False, num_workers=0, pin_memory=False,
                                drop_last=False)
        print(f"  Train: {len(train_data):,} samples  Val: {len(val_data):,} samples "
              f"({val_split*100:.0f}% held out)")

    step        = start_step
    running     = {"loss": 0.0, "field": 0.0, "logdet": 0.0,
                   "traj": 0.0, "decay": 0.0, "lin": 0.0}
    t0          = time.time()
    loader_iter = iter(loader)

    # Fast-forward the data loader to the right position when resuming
    for _ in range(start_step):
        try:
            next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            next(loader_iter)

    hdr = f"\n{'Step':>6}  {'Loss':>7}  {'Field':>8}  {'logDet':>7}  " \
            f"{'Traj':>7}  {'fDecay':>7}  {'Lin':>6} {'dt(s)':>6}"
    print(hdr)
    print("-" * len(hdr))

    while step < train_cfg.steps:
        try:
            x, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            x, y = next(loader_iter)

        x, y = x.to(DEVICE), y.to(DEVICE)

        final_loss, field_loss, metric_loss, diag = model(
            x, y, n_steps=train_cfg.ode_steps_train, dt=train_cfg.dt
        )

        total_loss = (final_loss
                      + train_cfg.lambda_field  * field_loss
                      + train_cfg.lambda_metric * metric_loss)

        opt.zero_grad()
        total_loss.backward()
        if model.metric is not None:
            nn.utils.clip_grad_norm_(model.metric.parameters(),  0.5)
        nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
        if model.ode is not None:
            nn.utils.clip_grad_norm_(model.ode.f.parameters(),   1.0)
        opt.step()
        sched.step()

        running["loss"]   += final_loss.item()
        running["field"]  += field_loss.item()
        running["logdet"] += diag["log_det"]
        running["traj"]   += diag["traj_norm"]
        running["decay"]  += diag["f_decay"]
        running["lin"]    += diag["linearity"]

        step += 1

        if step % train_cfg.log_every == 0:
            dt = time.time() - t0
            a  = {k: v / train_cfg.log_every for k, v in running.items()}
            print(f"{step:>6}  {a['loss']:>7.4f}  {a['field']:>8.4f}  "
                  f"{a['logdet']:>7.3f}  {a['traj']:>7.4f}  "
                  f"{a['decay']:>7.4f}  {a['lin']:>6.3f}  {dt:>6.1f}s")
            running = {"loss": 0.0, "field": 0.0, "logdet": 0.0,
                       "traj": 0.0, "decay": 0.0, "lin": 0.0}
            t0 = time.time()

        # ── Held-out evaluation ──────────────────────────────────────────────
        if val_loader is not None and step % train_cfg.eval_every == 0:
            val_loss, val_ppl = evaluate(model, val_loader, DEVICE,
                                         n_steps=train_cfg.ode_steps_infer,
                                         limit=train_cfg.eval_max_batches)
            print(f"{step:>6}  val_loss={val_loss:>7.4f}  val_ppl={val_ppl:>7.2f}")

        if step % 1000 == 0:
            torch.save({
                "step":  step,
                "model": model.state_dict(),
                "config": {"metric_type": model_cfg.metric_type,
                           "metric_alpha": model_cfg.metric_alpha,
                           "metric_rank": model_cfg.metric_rank,
                           "d_model": model_cfg.d_model},
                "opt":   opt.state_dict(),
            }, f"ckpt_v2_{step:05d}.pt")

        if step % train_cfg.gen_every == 0:
            print(f"\n--- Generation at step {step} ---")
            prompt = "Once upon a time, a little girl"
            ids    = tok.encode(prompt, return_tensors="pt")[0].to(DEVICE)
            out    = model.generate(ids, max_new=60, n_steps=train_cfg.ode_steps_infer // 2)
            print(f"Step: {train_cfg.ode_steps_infer // 2}  - {tok.decode(out)}")
            print()
            out    = model.generate(ids, max_new=60, n_steps=train_cfg.ode_steps_infer)
            print(f"Step: {train_cfg.ode_steps_infer}  - {tok.decode(out)}")
            print()
            out    = model.generate(ids, max_new=60, n_steps=train_cfg.ode_steps_infer * 2)
            print(f"Step: {train_cfg.ode_steps_infer * 2}  - {tok.decode(out)}")
            print()
            out    = model.generate(ids, max_new=60, n_steps=train_cfg.ode_steps_infer * 4)
            print(f"Step: {train_cfg.ode_steps_infer * 4}  - {tok.decode(out)}")
            print()

    print("\nTraining complete.")
    torch.save(model.state_dict(), "riemannian_ode_v2.pt")
    print("Model saved → riemannian_ode_v2.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json", help="path to JSON config file")
    p.add_argument("--resume", default=None, help="path to checkpoint to resume from")
    p.add_argument("--val-split", type=float, default=None,
                   help="fraction of data to hold out for validation (overrides config)")
    p.add_argument("--streaming", action="store_true",
                   help="use streaming dataset (tokenize on-the-fly, no pickle cache)")
    args = p.parse_args()

    model_cfg, train_cfg = load_config(args.config)
    if args.streaming:
        train_cfg.streaming = True
    val_split = args.val_split if args.val_split is not None else train_cfg.val_split
    train(model_cfg, train_cfg, resume=args.resume, val_split=val_split)