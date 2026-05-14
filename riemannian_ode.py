#!/usr/bin/env python3
"""
Riemannian Latent ODE — TinyStories  (v2: pure vector field)
============================================================
Architecture:
    tokens → encoder → z_0
    z evolves under   dz/dt = g⁻¹(z) · f_θ(z)
    z_final → out_proj → logits → cross-entropy loss

Key changes from v1:
  - ODE is a learned vector field f_θ(z), not the gradient of CE w.r.t. z
  - Loss applied only at z_final (no per-step CE inside the loop)
  - First-order flow (no momentum)
  - No inner autograd.grad — backprop is plain through the loop
  - Metric reshapes the flow: g⁻¹(z) acts on f_θ(z)
  - f_θ is zero-initialised at the output layer → ODE starts as identity
  - Diagnostics: trajectory length, vector-field decay, log det g

Geometry:
  g(z) = εI + α U(z)ᵀ U(z)            (low-rank perturbation of identity)
  Woodbury identity gives cheap g⁻¹·v
  log_det² penalty keeps the metric volume-preserving on average

Run:
  pip install torch transformers datasets tokenizers tqdm
  python riemannian_ode.py
"""

import os, pickle
import sys
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()          else
    "cpu"
)
print(f"Device: {DEVICE}")

# ── Hyper-parameters ─────────────────────────────────────────────────────────
D_MODEL      = 384
N_HEADS      = 4
N_ENC_LAYERS = 4
SEQ_LEN      = 192
BATCH        = 32
LR           = 3e-4
STEPS        = 40000
LOG_EVERY    = 50
GEN_EVERY    = 500

ODE_STEPS_TRAIN = 6
ODE_STEPS_INFER = 8
DT              = 0.1     # smaller than v1 — f can be large, no momentum to amplify

METRIC_RANK     = 64
METRIC_ALPHA    = 0.05    # softer than v1 (0.5) — prevents g⁻¹ from collapsing the flow

LAMBDA_FIELD    = 1e-4     # penalise ||f(z_final)||²  → encourages settling (basin story)
LAMBDA_METRIC   = 1e-4     # penalise log_det(g)²      → volume-preserving on average
EPSILON         = 0.1

VOCAB_SIZE      = 4096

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
    def __init__(self, tokenizer, split="train", max_samples=None):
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

        CACHE = f"tinystories_cache_seq{SEQ_LEN}.pkl"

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

        print(f"  Tokenizing {n_target:,} samples (SEQ_LEN={SEQ_LEN+1})…", flush=True)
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
                max_length=SEQ_LEN + 1,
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


# ── Learned Metric Tensor g(z) ───────────────────────────────────────────────
class LearnedMetric(nn.Module):
    """
    Position-dependent Riemannian metric:
        g(z) = εI + α U(z)ᵀ U(z)
    """
    def __init__(self, dim, rank=METRIC_RANK, alpha=METRIC_ALPHA, epsilon=0.1):
        super().__init__()
        self.dim     = dim
        self.rank    = rank
        self.alpha   = alpha
        self.epsilon = epsilon 

        self.net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, rank * dim),
        )

    def metric_grad(self, z, v):
        shape   = z.shape
        z_flat  = z.reshape(-1, self.dim)
        v_flat  = v.reshape(-1, self.dim)

        U = self.net(z_flat).reshape(-1, self.rank, self.dim)

        Uv  = torch.einsum("nrd,nd->nr",  U, v_flat).contiguous()
        UUt = torch.einsum("nrd,nsd->nrs", U, U).contiguous()
        
        M = self.epsilon * torch.eye(self.rank, device=z.device).unsqueeze(0) + self.alpha * UUt
        M = M.contiguous()
        
        # Back to the CPU fallback! Metal chokes on batched tiny solves.
        if M.device.type == 'mps':
            x = torch.linalg.solve(M.cpu(), Uv.cpu().unsqueeze(-1)).squeeze(-1).to(z.device)
        else:
            x = torch.linalg.solve(M, Uv.unsqueeze(-1)).squeeze(-1)
        
        result = (1.0 / self.epsilon) * (v_flat - self.alpha * torch.einsum("nrd,nr->nd", U, x))

        return result.reshape(shape)

    def log_det(self, z, reduce='mean'):
        import math
        z_flat = z.reshape(-1, self.dim)
        U   = self.net(z_flat).reshape(-1, self.rank, self.dim)
        UUt = torch.einsum("nrd,nsd->nrs", U, U).contiguous()
        
        M  = self.epsilon * torch.eye(self.rank, device=z.device).unsqueeze(0) + self.alpha * UUt
        M  = M.contiguous()
        
        # CPU fallback for determinant
        if M.device.type == 'mps':
            ld = torch.linalg.slogdet(M.cpu())[1].to(z.device)
        else:
            ld = torch.linalg.slogdet(M)[1]   
        
        ld = ld + (self.dim - self.rank) * math.log(self.epsilon)
        
        if reduce == 'mean':
            return ld.mean()
        return ld

# ── Riemannian ODE Cell ───────────────────────────────────────────────────────
class RiemannianODECell(nn.Module):
    """
    Evolves z under the metric-weighted flow:
        dz/dt = g⁻¹(z) · f_θ(z)

    f_θ is a learned vector field; g is the learned Riemannian metric.
    No targets enter the ODE — it is pure dynamics, decoupled from the loss.
    Loss is applied only at z_final.

    The final layer of f_θ is zero-initialised, so at init the ODE is the
    identity map: dz/dt = 0. This guarantees v2 starts at least as well as
    the no-ODE baseline; the ODE can only earn its keep by learning useful
    flow.
    """
    def __init__(self, dim, metric, hidden_mult=2):
        super().__init__()
        self.dim    = dim
        self.metric = metric
        self.f = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * hidden_mult),
            nn.SiLU(),
            nn.Linear(dim * hidden_mult, dim * hidden_mult),
            nn.SiLU(),
            nn.Linear(dim * hidden_mult, dim),
        )
        # Zero-init the output layer: dz/dt = 0 at init → identity flow
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def integrate(self, z0, n_steps, dt=DT):
        """
        Forward Euler integration of dz/dt = g⁻¹(z) · f(z).
        Returns:
            z_final         : (..., d)   evolved latent
            f_final         : (..., d)   vector field at z_final
                              (kept with graph for fixed-point penalty)
            f0_norm_detached: scalar     ||f(z0)|| (for diagnostic)
        """
        z = z0
        with torch.no_grad():
            f0_norm_detached = self.f(z0).norm(dim=-1).mean()
            total_path = torch.zeros((), device=z0.device)
            z_prev = z0

        for _ in range(n_steps):
            v  = self.f(z)
            dz = self.metric.metric_grad(z, v)
            z  = z + dt * dz
            with torch.no_grad():
                total_path = total_path + (z - z_prev).norm(dim=-1).mean()
                z_prev = z

        f_final = self.f(z)   # used by the field penalty AND as diagnostic

        with torch.no_grad():
            displacement = (z - z0).norm(dim=-1).mean()
            linearity = (displacement / (total_path + 1e-8)).detach().item()

        return z, f_final, f0_norm_detached, displacement, linearity


# ── Encoder ───────────────────────────────────────────────────────────────────
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_len=SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos   = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm    = nn.LayerNorm(d_model)

    def forward(self, x):
        B, T = x.shape
        pos  = torch.arange(T, device=x.device).unsqueeze(0)
        h    = self.embed(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h    = self.encoder(h, mask=mask, is_causal=True)
        return self.norm(h)


# ── Full Model ────────────────────────────────────────────────────────────────
class RiemannianODEModel(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=D_MODEL):
        super().__init__()
        self.d_model = d_model

        self.encoder = TransformerEncoder(vocab_size, d_model, N_HEADS, N_ENC_LAYERS)
        self.metric  = LearnedMetric(d_model, rank=METRIC_RANK, alpha=METRIC_ALPHA)
        self.ode     = RiemannianODECell(d_model, self.metric)

        # Tied embedding ↔ output projection
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.out_proj.weight = self.encoder.embed.weight

    def forward(self, x, targets, n_steps=ODE_STEPS_TRAIN):
        """
        Returns:
            final_loss   : scalar  cross-entropy at z_final
            field_loss   : scalar  ||f(z_final)||²  (settling penalty)
            metric_loss  : scalar  mean log_det(g)² (volume-preserving penalty)
            diag         : dict    traj_norm, f_decay, log_det
        """
        z0 = self.encoder(x)

        if self.training:
            n_steps = torch.randint(4, 17, (1,)).item()

        z_final, f_final, f0_norm, displacement, linearity = self.ode.integrate(z0, n_steps)

        logits = self.out_proj(z_final) / math.sqrt(self.d_model)
        B, T, V = logits.shape
        final_loss = F.cross_entropy(
            logits.reshape(B * T, V),
            targets.reshape(B * T),
            ignore_index=0,
        )

        # Penalty 1: vector field at z_final should be small (settled basin)
        field_loss = (f_final ** 2).sum(-1).mean()

        # Penalty 2: metric should be near volume-preserving (log_det near 0)
        # Detached z so the encoder/ODE aren't twisted to placate the regulariser
        log_det_per = self.metric.log_det(z_final.detach(), reduce=None)
        metric_loss = log_det_per.pow(2).mean()

        # Diagnostics (no grad)
        with torch.no_grad():
            traj_norm  = displacement.item()   # same thing, already computed
            f_fin_norm = f_final.norm(dim=-1).mean().item()
            f_decay    = f_fin_norm / (f0_norm.item() + 1e-8)
            log_det_v  = log_det_per.mean().item()

        diag = {
            "traj_norm": traj_norm,
            "f_decay":   f_decay,
            "log_det":   log_det_v,
            "linearity": linearity,
        }
        return final_loss, field_loss, metric_loss, diag

    # ── Generation ───────────────────────────────────────────────────────────
    def generate(self, prompt_ids, max_new=80, n_steps=ODE_STEPS_INFER,
                 temperature=0.9, top_p=0.92, rep_penalty=1.3, rep_window=16):
        """Nucleus sampling + repetition penalty. No autograd needed in v2."""
        self.eval()
        ids = prompt_ids.tolist()

        with torch.no_grad():
            for _ in range(max_new):
                ctx = torch.tensor(ids[-SEQ_LEN:], device=DEVICE).unsqueeze(0)
                z   = self.encoder(ctx)
                z_final, _, _, _, _ = self.ode.integrate(z, n_steps)
                logits = self.out_proj(z_final[:, -1, :]).squeeze(0) / math.sqrt(self.d_model)

                # Repetition penalty
                for tok in set(ids[-rep_window:]):
                    logits[tok] = logits[tok] / rep_penalty if logits[tok] > 0 \
                                  else logits[tok] * rep_penalty

                # Temperature + top-p
                logits = logits / temperature
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumprobs     = torch.cumsum(sorted_probs, dim=-1)
                sorted_logits[cumprobs - sorted_probs > top_p] = -float("inf")
                logits = torch.full_like(logits, -float("inf"))
                logits[sorted_idx] = sorted_logits

                probs   = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).item()

                ids.append(next_id)
                if next_id == 50256:
                    break

        self.train()
        return ids

    def generate_beam(self, prompt_ids, max_new=60, n_steps=ODE_STEPS_INFER,
                      beam_width=4, rep_penalty=1.3, rep_window=12):
        """Beam search with repetition penalty (so it doesn't lock onto a token)."""
        self.eval()
        beams = [(prompt_ids.tolist(), 0.0)]

        with torch.no_grad():
            for _ in range(max_new):
                candidates = []
                for ids, score in beams:
                    ctx = torch.tensor(ids[-SEQ_LEN:], device=DEVICE).unsqueeze(0)
                    z   = self.encoder(ctx)
                    z_final, _, _, _, _ = self.ode.integrate(z, n_steps)
                    logits = self.out_proj(z_final[:, -1, :]).squeeze(0)
                    logits = logits / math.sqrt(self.d_model)

                    # Repetition penalty
                    for tok in set(ids[-rep_window:]):
                        if logits[tok] > 0:
                            logits[tok] = logits[tok] / rep_penalty
                        else:
                            logits[tok] = logits[tok] * rep_penalty

                    log_probs = F.log_softmax(logits, dim=-1)
                    top_lp, top_ids = log_probs.topk(beam_width)
                    for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                        candidates.append((ids + [tid], score + lp))

                beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]
                if all(b[0][-1] == 50256 for b in beams):
                    break

        self.train()
        return beams[0][0]


# ── Training Loop ─────────────────────────────────────────────────────────────
def train():
    from transformers import AutoTokenizer
    sys.stdout = Tee("training_log.txt")

    print("=" * 70)
    print(" Riemannian Latent ODE  v2  ·  Pure Vector Field  ·  TinyStories")
    print("=" * 70)

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    vocab_size    = tok.vocab_size

    model = RiemannianODEModel(vocab_size=vocab_size, d_model=D_MODEL).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params/1e6:.2f}M")
    print(f"  encoder : {sum(p.numel() for p in model.encoder.parameters())/1e6:.2f}M")
    print(f"  metric  : {sum(p.numel() for p in model.metric.parameters())/1e6:.2f}M")
    print(f"  ode.f   : {sum(p.numel() for p in model.ode.f.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW([
        {"params": model.metric.parameters(),  "lr": LR},
        {"params": model.encoder.parameters(), "lr": LR},
        {"params": model.ode.f.parameters(),   "lr": LR},
    ], lr=LR, weight_decay=1e-2)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR/10)

    ds     = TinyStoriesDataset(tok, split="train", max_samples=None)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True,
                        num_workers=0, pin_memory=False, drop_last=True)

    step        = 0
    running     = {"loss": 0.0, "field": 0.0, "logdet": 0.0,
                   "traj": 0.0, "decay": 0.0, "lin": 0.0}
    t0          = time.time()
    loader_iter = iter(loader)

    hdr = f"\n{'Step':>6}  {'Loss':>7}  {'Field':>8}  {'logDet':>7}  " \
            f"{'Traj':>7}  {'fDecay':>7}  {'Lin':>6} {'dt(s)':>6}"
    print(hdr)
    print("-" * len(hdr))

    while step < STEPS:
        try:
            x, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            x, y = next(loader_iter)

        x, y = x.to(DEVICE), y.to(DEVICE)

        final_loss, field_loss, metric_loss, diag = model(x, y)

        total_loss = (final_loss
                      + LAMBDA_FIELD  * field_loss
                      + LAMBDA_METRIC * metric_loss)

        opt.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.metric.parameters(),  0.5)
        nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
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

        if step % LOG_EVERY == 0:
            dt = time.time() - t0
            a  = {k: v / LOG_EVERY for k, v in running.items()}
            print(f"{step:>6}  {a['loss']:>7.4f}  {a['field']:>8.4f}  "
                  f"{a['logdet']:>7.3f}  {a['traj']:>7.4f}  "
                  f"{a['decay']:>7.4f}  {a['lin']:>6.3f}  {dt:>6.1f}s")
            running = {"loss": 0.0, "field": 0.0, "logdet": 0.0,
                       "traj": 0.0, "decay": 0.0, "lin": 0.0}
            t0 = time.time()

        if step % 1000 == 0:
            torch.save({
                "step":  step,
                "model": model.state_dict(),
                "config": {"alpha": METRIC_ALPHA, "rank": METRIC_RANK, "dim": D_MODEL},
                "opt":   opt.state_dict(),
            }, f"ckpt_v2_{step:05d}.pt")

        if step % GEN_EVERY == 0:
            print(f"\n--- Generation at step {step} ---")
            prompt = "Once upon a time, a little girl"
            ids    = tok.encode(prompt, return_tensors="pt")[0].to(DEVICE)
            out    = model.generate(ids, max_new=60, n_steps=4)
            print(f"Step: 4  - {tok.decode(out)}")
            print()
            out    = model.generate(ids, max_new=60, n_steps=8)
            print(f"Step: 8  - {tok.decode(out)}")
            print()
            out    = model.generate(ids, max_new=60, n_steps=16)
            print(f"Step: 16 - {tok.decode(out)}")
            print()
            out    = model.generate(ids, max_new=60, n_steps=32)
            print(f"Step: 32 - {tok.decode(out)}")
            print()

    print("\nTraining complete.")
    torch.save(model.state_dict(), "riemannian_ode_v2.pt")
    print("Model saved → riemannian_ode_v2.pt")


if __name__ == "__main__":
    train()
