#!/usr/bin/env python3
"""
Configuration system for the Riemannian Neural ODE project (TinyStories & BabyLM).

Loads hyperparameters from a JSON config file with sensible defaults.
"""
import json
import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ModelConfig:
    d_model: int = 384
    n_heads: int = 6
    n_enc_layers: int = 4
    seq_len: int = 256
    dropout: float = 0.1
    backbone: str = "sdpa"                # sdpa | modern (RoPE+SwiGLU+RMSNorm+QK-Norm) | legacy
    metric_type: str = "diag_low_rank"    # none | euclidean | diagonal | diag_low_rank | learned | finsler | schwarzschild | kerr
    metric_rank: int = 64
    metric_alpha: float = 0.05
    metric_hidden_dim: Optional[int] = None
    epsilon: float = 0.1                  # only used by legacy learned / finsler
    log_scale_bound: float = 2.0          # bounds s(z) in [-bound, +bound] for diagonal / diag_low_rank
    vocab_size: int = 8192
    pad_token_id: int = 0
    eos_token_id: int = 2
    integrator: str = "euler"             # euler (fast for training) | rk4 (high accuracy)
    ode_hidden_mult: int = 2
    ode_checkpoint: bool = False          # activation checkpointing per ODE step (saves VRAM)
    ode_position: str = "end"             # end | mid (modern backbone only)
    post_ode_norm: bool = False           # RMSNorm/LN after ODE before out_proj
    scale_logits: bool = True             # divide logits by sqrt(d_model) (false for std=0.02 init)
    detach_log_det: bool = True
    # Schwarzschild/Kerr-specific kwargs
    horizon_radius: float = 1.0
    bump_strength: float = 5.0
    bump_width: float = 0.5
    rotation: float = 0.3


@dataclass
class TrainingConfig:
    batch: int = 32
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 300
    weight_decay: float = 0.01
    steps: int = 20000
    max_words_seen: Optional[int] = 100_000_000   # Strict-Small cap (10M * <=10 epochs)
    max_epochs: int = 10
    seed: int = 42
    amp_dtype: str = "bf16"               # bf16 | fp16 | fp32
    log_every: int = 50
    gen_every: int = 0                    # 0 disables mid-training generation
    eval_every: int = 1000
    eval_max_batches: int = 50            # cap val batches so eval never stalls training
    save_every: int = 1000
    ode_steps_train: int = 6
    ode_steps_min: Optional[int] = None   # set both min/max to randomize training steps
    ode_steps_max: Optional[int] = None
    ode_steps_infer: int = 6
    dt: float = 0.1
    lambda_field: float = 1e-4
    lambda_metric: float = 1e-4
    z_loss_weight: float = 0.0            # optional PaLM/Llama z-loss for logit stability
    # Optional Tokenix tokenizer-graph smoothness penalty on embeddings (training only)
    tokenix_lambda: float = 0.0           # 0.0 disables; Tokenix default is 0.1 (cosine)
    tokenix_graph: str = "prefix"         # prefix | merge | contain
    tokenix_mode: str = "cosine"          # cosine | rayleigh
    tokenix_shuffle: bool = False         # shuffled-graph structural control
    tokenix_seed: int = 42
    streaming: bool = False
    val_split: float = 0.05
    # Milestone checkpoints (in words seen) for AoA / basin-formation evaluation
    milestone_words: List[int] = field(
        default_factory=lambda: [
            1_000_000,
            2_000_000,
            5_000_000,
            10_000_000,
            20_000_000,
            40_000_000,
            60_000_000,
            80_000_000,
            100_000_000,
        ]
    )


def load_config(path: Optional[str] = None) -> Tuple[ModelConfig, TrainingConfig]:
    """Load config from a JSON file, falling back to defaults."""
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()

    if path and os.path.exists(path):
        with open(path) as f:
            data = json.load(f) or {}

        for k, v in data.get("model", {}).items():
            if hasattr(model_cfg, k):
                setattr(model_cfg, k, v)

        for k, v in data.get("training", {}).items():
            if hasattr(train_cfg, k):
                setattr(train_cfg, k, v)

    return model_cfg, train_cfg


def save_config(model_cfg: ModelConfig, train_cfg: TrainingConfig, path: str) -> None:
    """Serialize both dataclasses to JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({"model": asdict(model_cfg), "training": asdict(train_cfg)}, f, indent=2)
