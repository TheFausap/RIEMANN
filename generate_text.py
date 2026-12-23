#!/usr/bin/env python3
"""
Generate text samples from one or more RIEMANN checkpoints (or HF directories)
to inspect fluency, coherence, and grammar qualitatively — optionally side-by-side
with mean continuation surprisal and Riemannian geometry telemetry.

Usage examples (Colab):
  # Single checkpoint with default BabyLM prompts
  python generate_text.py \
    --ckpt /content/drive/MyDrive/riemann/modern_diag_lr_r16_L7_10k_reg_s42/latest.pt \
    --tokenizer /content/drive/MyDrive/riemann/ss_diagonal_L7_s42/data_cache/tokenizer.json

  # Side-by-side comparison (same prompts & seeds) with geometry + greedy or sampling
  python generate_text.py \
    --ckpt $BASE/modern_plain_L7_10k_reg_s42/latest.pt \
           $BASE/modern_diag_lr_r16_L7_10k_reg_s42/latest.pt \
    --tokenizer $TOK --temperature 0.8 --top-p 0.92 --max-new 80 --show-geo

  # Custom prompt, greedy decoding
  python generate_text.py --ckpt $BASE/run/latest.pt --tokenizer $TOK \
    --prompt "Once upon a time, there was a little girl who" --temperature 0
"""
import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from hf_riemann import RiemannianLMForCausalLM
from riemannian_model import get_device

DEFAULT_PROMPTS = [
    "Once upon a time, there was a little girl who",
    "The dog chased the cat across the",
    "Mommy, can I have a cookie before",
    "The teachers who met the principal yesterday were",
    "In the middle of the forest, he found a",
    "It was raining outside, so they decided to",
]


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


def _model_label(path: str) -> str:
    p = os.path.normpath(path)
    if os.path.isfile(p):
        parent = os.path.basename(os.path.dirname(p))
        stem = os.path.basename(p)
        return parent if stem == "latest.pt" else f"{parent}/{stem}"
    return os.path.basename(p)


@torch.no_grad()
def _generate_one(
    wrapper: RiemannianLMForCausalLM,
    prompt_ids: List[int],
    max_new: int,
    n_steps: int,
    dt: float,
    temperature: float,
    top_p: float,
    top_k: int,
    rep_penalty: float,
    rep_window: int,
    eos_id: int,
    stop_eos: bool,
    device: torch.device,
    use_amp: bool,
    gen: torch.Generator,
) -> Tuple[List[int], bool]:
    model = wrapper.model
    ids = list(prompt_ids)
    stopped_eos = False

    for _ in range(max_new):
        ctx = torch.tensor(ids[-model.max_len :], dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model.forward_logits(ctx, n_steps=n_steps, dt=dt, return_telemetry=False)
        logits = logits[0, -1, :].float()

        if rep_penalty != 1.0 and rep_window > 0:
            for tid in set(ids[-rep_window:]):
                logits[tid] = logits[tid] / rep_penalty if logits[tid] > 0 else logits[tid] * rep_penalty

        if temperature <= 0.0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            if top_k > 0 and top_k < logits.numel():
                kth = torch.topk(logits, top_k).values[-1]
                logits[logits < kth] = -float("inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(sorted_probs, dim=-1)
                remove = cumprobs - sorted_probs > top_p
                remove[0] = False
                sorted_logits[remove] = -float("inf")
                logits = torch.full_like(logits, -float("inf"))
                logits[sorted_idx] = sorted_logits
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        if next_id == eos_id and stop_eos:
            stopped_eos = True
            break
        ids.append(next_id)

    return ids, stopped_eos


@torch.no_grad()
def _score_continuation(
    wrapper: RiemannianLMForCausalLM,
    full_ids: List[int],
    prompt_len: int,
    n_steps: int,
    dt: float,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Optional[float]]:
    if len(full_ids) <= prompt_len:
        return {"mean_nll": None}
    model = wrapper.model
    ids = full_ids[-model.max_len :]
    shift = len(full_ids) - len(ids)
    start_pos = max(1, prompt_len - shift)
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        logits, tel = model.forward_logits(x, n_steps=n_steps, dt=dt, return_telemetry=True)
    log_probs = F.log_softmax(logits[0, :-1, :].float(), dim=-1)
    targets = x[0, 1:]
    nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    cont_nll = nll[start_pos - 1 :]
    stats: Dict[str, Optional[float]] = {
        "mean_nll": float(cont_nll.mean().item()),
        "ppl": float(math.exp(min(cont_nll.mean().item(), 20.0))),
    }
    if tel is not None:
        for k in ("detour_tax", "linearity", "log_det_g", "f_decay", "path_length"):
            if k in tel and tel[k] is not None:
                stats[k] = float(tel[k][0, start_pos:].float().mean().item())
    return stats


def _decode_clean(tok, ids: List[int], skip_ids: set) -> str:
    kept = [i for i in ids if i not in skip_ids]
    return tok.decode(kept)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True, help="One or more .pt checkpoints or HF directories")
    p.add_argument("--tokenizer", required=True, help="Path to tokenizer.json or directory")
    p.add_argument("--prompt", action="append", default=None, help="Prompt text (repeatable)")
    p.add_argument("--prompts-file", default=None, help="Text file with one prompt per line")
    p.add_argument("--max-new", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8, help="0.0 for greedy decoding")
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    p.add_argument("--rep-window", type=int, default=24)
    p.add_argument("--n-steps", type=int, default=None, help="Override ODE inference steps")
    p.add_argument("--prefix-mode", choices=["eos", "none"], default="eos",
                   help="'eos' matches train_babylm.py document packing")
    p.add_argument("--no-stop-eos", action="store_true", help="Do not stop on EOS token")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show-geo", action="store_true", help="Print continuation NLL/PPL and geometry stats")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--out", default=None, help="Optional JSON output path")
    args = p.parse_args()

    prompts: List[str] = []
    if args.prompt:
        prompts.extend(args.prompt)
    if args.prompts_file:
        with open(args.prompts_file) as f:
            prompts.extend([line.strip() for line in f if line.strip()])
    if not prompts:
        prompts = list(DEFAULT_PROMPTS)

    tok = _load_tokenizer(args.tokenizer)
    device = torch.device(get_device())
    use_amp = (device.type == "cuda") and (not args.no_bf16)

    models = []
    for path in args.ckpt:
        label = _model_label(path)
        print(f"Loading {label} ({device}, bf16={use_amp})...")
        wrapper = _load_model(path, device)
        n_steps = wrapper.config.ode_steps_infer if args.n_steps is None else args.n_steps
        dt = float(wrapper.config.dt)
        eos_id = int(wrapper.config.eos_token_id)
        pad_id = int(wrapper.config.pad_token_id)
        models.append((label, path, wrapper, n_steps, dt, eos_id, pad_id))

    all_results = []
    mode_desc = "greedy" if args.temperature <= 0 else f"temp={args.temperature}, top_p={args.top_p}, top_k={args.top_k}"
    print(f"\nDecoding: {mode_desc} | max_new={args.max_new} | rep_penalty={args.rep_penalty} | prefix={args.prefix_mode}\n")

    for pidx, prompt in enumerate(prompts):
        print("=" * 78)
        print(f"PROMPT {pidx + 1}: {prompt}")
        print("=" * 78)
        raw_ids = tok.encode(prompt).ids
        for sidx in range(args.num_samples):
            sample_seed = args.seed + pidx * 100 + sidx
            for label, path, wrapper, n_steps, dt, eos_id, pad_id in models:
                gen = torch.Generator(device=device).manual_seed(sample_seed)
                p_ids = ([eos_id] + raw_ids) if args.prefix_mode == "eos" else list(raw_ids)
                full_ids, stopped_eos = _generate_one(
                    wrapper=wrapper,
                    prompt_ids=p_ids,
                    max_new=args.max_new,
                    n_steps=n_steps,
                    dt=dt,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    rep_penalty=args.rep_penalty,
                    rep_window=args.rep_window,
                    eos_id=eos_id,
                    stop_eos=(not args.no_stop_eos),
                    device=device,
                    use_amp=use_amp,
                    gen=gen,
                )
                cont_ids = full_ids[len(p_ids) :]
                cont_text = _decode_clean(tok, cont_ids, skip_ids={pad_id, eos_id})
                tag = f"[{label}]" if args.num_samples == 1 else f"[{label} | s={sample_seed}]"
                eos_mark = " [EOS]" if stopped_eos else ""
                print(f"\n{tag} ({len(cont_ids)} tok{eos_mark})")
                print(f"  {prompt}{cont_text}")
                stats = None
                if args.show_geo:
                    stats = _score_continuation(wrapper, full_ids, len(p_ids), n_steps, dt, device, use_amp)
                    if stats.get("mean_nll") is not None:
                        parts = [f"nll={stats['mean_nll']:.3f}", f"ppl={stats['ppl']:.2f}"]
                        for k, fmt in (
                            ("detour_tax", "detour={:.4f}"),
                            ("linearity", "lin={:.4f}"),
                            ("log_det_g", "ld={:+.3f}"),
                            ("f_decay", "fDec={:.4f}"),
                            ("path_length", "pl={:.2f}"),
                        ):
                            if k in stats and stats[k] is not None:
                                parts.append(fmt.format(stats[k]))
                        print("  " + " | ".join(parts))
                all_results.append(
                    {
                        "model": label,
                        "ckpt": path,
                        "prompt": prompt,
                        "seed": sample_seed,
                        "continuation": cont_text,
                        "n_new_tokens": len(cont_ids),
                        "stopped_eos": stopped_eos,
                        "stats": stats,
                    }
                )
        print()

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved samples -> {args.out}")


if __name__ == "__main__":
    main()
