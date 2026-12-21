#!/usr/bin/env python3
"""
CUDA throughput & Colab Pro CU-budget benchmark for Riemannian Neural ODEs.

Measures tokens/sec, peak VRAM, estimated wall-clock minutes per 100M words
(BabyLM Strict-Small), and estimated Colab Pro Compute Units (CU) across:
  - Plain causal Transformer (parameter-matched, L=7)
  - Euclidean ODE (g = I)
  - Diagonal metric (O(d))
  - Diag+Low-Rank metric (r = 16, r = 64)
  - Legacy fp32 `linalg.solve` + `slogdet` comparison (to verify Cholesky speedup)

Example on Google Colab (L4 or A100):
  python bench_cuda.py --seq-lens 256 512 --batch 32
"""
import argparse
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from riemannian_model import RiemannianODEModel, get_device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _legacy_solve_and_logdet(U: torch.Tensor, v: torch.Tensor, epsilon: float, alpha: float):
    """Reference legacy path: fp32 linalg.solve + separate slogdet."""
    N, r, d = U.shape
    Uf = U.float()
    vf = v.float()
    Uv = torch.einsum("nrd,nd->nr", Uf, vf).contiguous()
    UUt = torch.einsum("nrd,nsd->nrs", Uf, Uf).contiguous()
    M = epsilon * torch.eye(r, device=U.device).unsqueeze(0) + alpha * UUt
    x = torch.linalg.solve(M, Uv.unsqueeze(-1)).squeeze(-1)
    g_inv_v = (1.0 / epsilon) * (vf - alpha * torch.einsum("nrd,nr->nd", Uf, x))
    ld = torch.linalg.slogdet(M)[1] + (d - r) * math.log(epsilon)
    return g_inv_v, ld


def bench_woodbury_kernel(batch: int, seq_len: int, d_model: int, rank: int, device: torch.device, iters: int = 20):
    """Compare new fp32 cholesky_ex + cholesky_solve vs legacy solve + slogdet."""
    from riemannian_model import _cholesky_woodbury

    N = batch * seq_len
    U = torch.randn(N, rank, d_model, device=device, dtype=torch.float32) * 0.05
    v = torch.randn(N, d_model, device=device, dtype=torch.float32)
    eye_r = torch.eye(rank, device=device, dtype=torch.float32)
    isd = torch.tensor(1.0 / math.sqrt(0.1), device=device, dtype=torch.float32)
    lds = torch.tensor(d_model * math.log(0.1), device=device, dtype=torch.float32)

    # Warmup
    for _ in range(3):
        _cholesky_woodbury(U, isd, lds, v, 0.05, eye_r, need_log_det=True)
        _legacy_solve_and_logdet(U, v, 0.1, 0.05)
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        g_new, ld_new = _cholesky_woodbury(U, isd, lds, v, 0.05, eye_r, need_log_det=True)
    _sync(device)
    t_new = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        g_old, ld_old = _legacy_solve_and_logdet(U, v, 0.1, 0.05)
    _sync(device)
    t_old = (time.perf_counter() - t0) / iters

    max_err_v = (g_new - g_old).abs().max().item()
    max_err_ld = (ld_new - ld_old).abs().max().item()
    print(f"\nWoodbury kernel check (N={N}, r={rank}, d={d_model}, {device}):")
    print(f"  legacy solve+slogdet : {t_old*1e3:7.2f} ms")
    print(f"  new cholesky_ex      : {t_new*1e3:7.2f} ms  ({t_old/max(t_new,1e-9):.2f}x speedup)")
    print(f"  max |Δ g⁻¹v|={max_err_v:.2e}, max |Δ log_det|={max_err_ld:.2e}")


def bench_model(
    name: str,
    model_kwargs: Dict,
    batch: int,
    grad_accum: int,
    seq_len: int,
    ode_steps: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    warmup: int,
    iters: int,
    tokens_per_word: float,
    cu_per_hr: float,
) -> Dict:
    model = RiemannianODEModel(**model_kwargs, max_len=seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    n_params = sum(p.numel() for p in model.parameters())

    x = torch.randint(3, model_kwargs["vocab_size"], (batch, seq_len), device=device)
    y = torch.randint(3, model_kwargs["vocab_size"], (batch, seq_len), device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, fl, ml, _ = model(x, y, n_steps=ode_steps)
                ((loss + 1e-4 * fl + 1e-4 * ml) / grad_accum).backward()
        opt.step()
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, fl, ml, _ = model(x, y, n_steps=ode_steps)
                ((loss + 1e-4 * fl + 1e-4 * ml) / grad_accum).backward()
        opt.step()
    _sync(device)
    elapsed = time.perf_counter() - t0

    ms_step = (elapsed / iters) * 1e3
    tok_s = (batch * grad_accum * seq_len * iters) / elapsed
    vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )

    tokens_100m_words = 100_000_000 * tokens_per_word
    min_per_run = (tokens_100m_words / max(tok_s, 1e-6)) / 60.0
    cu_per_run = (min_per_run / 60.0) * cu_per_hr

    del model, opt, x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "seq_len": seq_len,
        "params_M": n_params / 1e6,
        "ms_step": ms_step,
        "tok_s": tok_s,
        "vram_gb": vram_gb,
        "min_100m": min_per_run,
        "cu_100m": cu_per_run,
    }


def main():
    p = argparse.ArgumentParser(description="Benchmark RIEMANN models on CUDA/MPS/CPU")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--ode-checkpoint", action="store_true",
                   help="Enable activation checkpointing per ODE step")
    p.add_argument("--seq-lens", type=int, nargs="+", default=[256, 512])
    p.add_argument("--ode-steps", type=int, default=6)
    p.add_argument("--integrators", nargs="+", default=["euler", "rk4"], choices=["euler", "rk4"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--tokens-per-word", type=float, default=1.25)
    p.add_argument("--cu-per-hr", type=float, default=2.0,
                   help="Colab Pro CU/hr estimate (L4 ~1.5-2.0, A100 ~5-12; verify in Colab)")
    p.add_argument("--skip-kernel", action="store_true")
    args = p.parse_args()

    device = torch.device(get_device())
    use_amp = device.type == "cuda" and args.amp != "fp32"
    amp_dtype = torch.bfloat16 if (args.amp == "bf16" and (device.type != "cuda" or torch.cuda.is_bf16_supported())) else torch.float16
    if not use_amp:
        amp_dtype = torch.float32

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"Benchmarking on: {gpu_name} | amp={amp_dtype if use_amp else 'fp32'} | "
          f"batch={args.batch}x{args.grad_accum} | ode_checkpoint={args.ode_checkpoint}")
    print(f"CU estimate assumes {args.tokens_per_word:.2f} tok/word and {args.cu_per_hr:.2f} CU/hr (adjust --cu-per-hr for L4 vs A100)")

    if not args.skip_kernel:
        bench_woodbury_kernel(
            batch=min(args.batch, 16),
            seq_len=args.seq_lens[0],
            d_model=args.d_model,
            rank=64,
            device=device,
            iters=10,
        )

    base = dict(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        backbone="sdpa",
        ode_checkpoint=args.ode_checkpoint,
    )
    configs: List[Tuple[str, Dict, int]] = [
        ("plain_L7 (no ODE)", {**base, "n_layers": 7, "metric_type": "none"}, 0),
    ]
    for integ in args.integrators:
        configs.extend([
            (f"euclidean ({integ})", {**base, "n_layers": 4, "metric_type": "euclidean", "integrator": integ}, args.ode_steps),
            (f"diagonal ({integ})", {**base, "n_layers": 4, "metric_type": "diagonal", "integrator": integ}, args.ode_steps),
            (f"diag_lr_r16 ({integ})", {**base, "n_layers": 4, "metric_type": "diag_low_rank", "metric_rank": 16, "integrator": integ}, args.ode_steps),
            (f"diag_lr_r64 ({integ})", {**base, "n_layers": 4, "metric_type": "diag_low_rank", "metric_rank": 64, "integrator": integ}, args.ode_steps),
        ])

    for seq_len in args.seq_lens:
        print(f"\n### seq_len = {seq_len} (ode_steps={args.ode_steps}, batch={args.batch}x{args.grad_accum}, ckpt={args.ode_checkpoint})")
        print("| Model | Params | ms/step | tok/s | VRAM (GB) | min/100M w | est CU/100M w |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, kw, steps in configs:
            try:
                r = bench_model(
                    name, kw, args.batch, args.grad_accum, seq_len, steps, device,
                    amp_dtype, use_amp, args.warmup, args.iters,
                    args.tokens_per_word, args.cu_per_hr,
                )
                print(
                    f"| {r['name']} | {r['params_M']:.2f}M | {r['ms_step']:.1f} | "
                    f"{r['tok_s']:,.0f} | {r['vram_gb']:.2f} | {r['min_100m']:.1f} | {r['cu_100m']:.2f} |"
                )
            except RuntimeError as e:
                print(f"| {name} | ERROR: {str(e).splitlines()[0]} | - | - | - | - | - |")


if __name__ == "__main__":
    main()
