#!/usr/bin/env python3
"""
Hugging Face `transformers`-compatible wrapper for RiemannianODEModel.

Exposes:
  - RiemannianLMConfig (PretrainedConfig)
  - RiemannianLMForCausalLM (PreTrainedModel)

Compatible with `babylm-eval` / `lm-evaluation-harness` (returns standard
CausalLMOutputWithPast logits & loss) and provides
`compute_sequence_log_likelihoods(...)` returning per-token surprisal paired
with geometric telemetry (path_length, detour_tax, linearity, log_det_g,
f_decay) for psycholinguistic evaluation (reading times, content-vs-function
words, basin formation across milestone checkpoints).

Example conversion from a training checkpoint:
  python hf_riemann.py --ckpt /content/drive/MyDrive/riemann/milestones/words_010M.pt \
                       --out  /content/drive/MyDrive/riemann/hf_010M
"""
import argparse
import os
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from riemannian_model import RiemannianODEModel


class RiemannianLMConfig(PretrainedConfig):
    model_type = "riemannian_ode"

    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 384,
        n_heads: int = 6,
        n_enc_layers: int = 4,
        seq_len: int = 256,
        dropout: float = 0.1,
        backbone: str = "sdpa",
        metric_type: str = "diag_low_rank",
        metric_rank: int = 64,
        metric_alpha: float = 0.05,
        metric_hidden_dim: Optional[int] = None,
        epsilon: float = 0.1,
        log_scale_bound: float = 2.0,
        integrator: str = "euler",
        ode_hidden_mult: int = 2,
        ode_steps_infer: int = 6,
        ode_position: str = "end",
        post_ode_norm: bool = False,
        scale_logits: bool = True,
        dt: float = 0.1,
        detach_log_det: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        horizon_radius: float = 1.0,
        bump_strength: float = 5.0,
        bump_width: float = 0.5,
        rotation: float = 0.3,
        **kwargs: Any,
    ):
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_enc_layers = int(n_enc_layers)
        self.seq_len = int(seq_len)
        self.dropout = float(dropout)
        self.backbone = backbone
        self.metric_type = metric_type
        self.metric_rank = int(metric_rank)
        self.metric_alpha = float(metric_alpha)
        self.metric_hidden_dim = metric_hidden_dim
        self.epsilon = float(epsilon)
        self.log_scale_bound = float(log_scale_bound)
        self.integrator = integrator
        self.ode_hidden_mult = int(ode_hidden_mult)
        self.ode_steps_infer = int(ode_steps_infer)
        self.ode_position = ode_position
        self.post_ode_norm = bool(post_ode_norm)
        self.scale_logits = bool(scale_logits)
        self.dt = float(dt)
        self.detach_log_det = bool(detach_log_det)
        self.horizon_radius = float(horizon_radius)
        self.bump_strength = float(bump_strength)
        self.bump_width = float(bump_width)
        self.rotation = float(rotation)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class RiemannianLMForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = RiemannianLMConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"model.out_proj.weight": "model.encoder.embed.weight"}

    def __init__(self, config: RiemannianLMConfig):
        super().__init__(config)
        self.model = RiemannianODEModel(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_enc_layers,
            max_len=config.seq_len,
            dropout=config.dropout,
            backbone=config.backbone,
            metric_type=config.metric_type,
            metric_rank=config.metric_rank,
            metric_alpha=config.metric_alpha,
            metric_hidden_dim=config.metric_hidden_dim,
            epsilon=config.epsilon,
            log_scale_bound=config.log_scale_bound,
            integrator=config.integrator,
            ode_hidden_mult=config.ode_hidden_mult,
            ode_position=getattr(config, "ode_position", "end"),
            post_ode_norm=getattr(config, "post_ode_norm", False),
            scale_logits=getattr(config, "scale_logits", True),
            dt=config.dt,
            detach_log_det=config.detach_log_det,
            pad_token_id=config.pad_token_id,
            eos_token_id=config.eos_token_id,
            horizon_radius=config.horizon_radius,
            bump_strength=config.bump_strength,
            bump_width=config.bump_width,
            rotation=config.rotation,
        )
        tied = {"model.out_proj.weight": "model.encoder.embed.weight"}
        if self.model.metric is not None and self.model.ode is not None:
            for name, _ in self.model.metric.named_parameters():
                tied[f"model.ode.metric.{name}"] = f"model.metric.{name}"
        self._tied_weights_keys = tied
        self.post_init()

    def _init_weights(self, module):
        # Preserve RiemannianODEModel's careful zero/small initializations.
        pass

    def get_input_embeddings(self):
        return self.model.encoder.embed

    def set_input_embeddings(self, new_embeddings):
        self.model.encoder.embed = new_embeddings
        self.model.out_proj.weight = new_embeddings.weight

    def get_output_embeddings(self):
        return self.model.out_proj

    def set_output_embeddings(self, new_embeddings):
        self.model.out_proj = new_embeddings

    def tie_weights(self, **kwargs):
        self.model.out_proj.weight = self.model.encoder.embed.weight
        if self.model.metric is not None and self.model.ode is not None:
            self.model.ode.metric = self.model.metric
        if kwargs or hasattr(self, "all_tied_weights_keys"):
            try:
                return super().tie_weights(**kwargs)
            except TypeError:
                return super().tie_weights()

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        n_steps: Optional[int] = None,
        **kwargs: Any,
    ):
        return_dict = True if return_dict is None else return_dict
        steps = self.config.ode_steps_infer if n_steps is None else int(n_steps)
        logits, _ = self.model.forward_logits(input_ids, n_steps=steps, return_telemetry=False)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            if attention_mask is not None:
                shift_mask = attention_mask[..., 1:].contiguous()
                shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)).float(),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    @torch.no_grad()
    def compute_sequence_log_likelihoods(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,
        return_telemetry: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute exact causal log-likelihoods and aligned geometric telemetry.

        Returns dict with:
          - token_log_probs : (B, T-1) log p(x_t | x_{<t})
          - surprisal       : (B, T-1) -log p(x_t | x_{<t}) in nats
          - sum_log_prob    : (B,)     sequence log-likelihood
          - mean_log_prob   : (B,)     length-normalized log-likelihood
          - If return_telemetry=True and ODE is active:
              path_length, detour_tax, linearity, log_det_g, f_decay,
              displacement, f0_norm, f_final_norm — each (B, T), where index
              t corresponds to the hidden state predicting token t+1.
        """
        self.eval()
        steps = self.config.ode_steps_infer if n_steps is None else int(n_steps)
        logits, telemetry = self.model.forward_logits(
            input_ids, n_steps=steps, return_telemetry=return_telemetry
        )
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        if attention_mask is not None:
            mask = attention_mask[:, 1:].float()
        else:
            mask = (targets != self.config.pad_token_id).float()

        sum_lp = (tok_lp * mask).sum(dim=-1)
        mean_lp = sum_lp / mask.sum(dim=-1).clamp_min(1.0)

        out: Dict[str, torch.Tensor] = {
            "token_log_probs": tok_lp,
            "surprisal": -tok_lp,
            "sum_log_prob": sum_lp,
            "mean_log_prob": mean_lp,
            "mask": mask,
        }
        if telemetry is not None:
            for k, v in telemetry.items():
                out[k] = v
        return out

    def prepare_inputs_for_generation(self, input_ids: torch.LongTensor, **kwargs: Any):
        max_len = self.config.seq_len
        if input_ids.shape[1] > max_len:
            input_ids = input_ids[:, -max_len:]
        return {"input_ids": input_ids}

    @classmethod
    def from_training_checkpoint(
        cls, ckpt_path: str, map_location: str = "cpu"
    ) -> "RiemannianLMForCausalLM":
        """Load a training checkpoint produced by train_babylm.py or riemannian_ode.py."""
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        model_cfg_dict = ckpt.get("model_config") or ckpt.get("config") or {}
        train_cfg_dict = ckpt.get("train_config") or {}

        state = ckpt["model"] if "model" in ckpt else ckpt
        # Infer legacy defaults if loading an old TinyStories v2 checkpoint
        if "model_config" not in ckpt:
            embed_w = state.get("encoder.embed.weight")
            pos_w = state.get("encoder.pos.weight")
            if embed_w is not None:
                model_cfg_dict.setdefault("vocab_size", int(embed_w.shape[0]))
                model_cfg_dict.setdefault("d_model", int(embed_w.shape[1]))
            if pos_w is not None:
                model_cfg_dict.setdefault("seq_len", int(pos_w.shape[0]))
            model_cfg_dict.setdefault("backbone", "legacy")
            model_cfg_dict.setdefault("integrator", "rk4")
            model_cfg_dict.setdefault("metric_type", "learned")
            model_cfg_dict.setdefault("n_heads", 4)
            model_cfg_dict.setdefault("n_enc_layers", 4)

        hf_kwargs = dict(model_cfg_dict)
        if "ode_steps_infer" in train_cfg_dict:
            hf_kwargs.setdefault("ode_steps_infer", train_cfg_dict["ode_steps_infer"])
        if "dt" in train_cfg_dict:
            hf_kwargs.setdefault("dt", train_cfg_dict["dt"])

        # Keep only keys accepted by RiemannianLMConfig
        import inspect
        valid = set(inspect.signature(RiemannianLMConfig.__init__).parameters) - {"self", "kwargs"}
        hf_kwargs = {k: v for k, v in hf_kwargs.items() if k in valid}

        cfg = RiemannianLMConfig(**hf_kwargs)
        wrapper = cls(cfg)
        wrapper.model.load_state_dict(state, strict=True)
        return wrapper


# Register for AutoConfig / AutoModelForCausalLM
try:
    AutoConfig.register("riemannian_ode", RiemannianLMConfig)
    AutoModelForCausalLM.register(RiemannianLMConfig, RiemannianLMForCausalLM)
except ValueError:
    # Already registered in this process
    pass


def main():
    p = argparse.ArgumentParser(description="Convert a RIEMANN checkpoint to HF format.")
    p.add_argument("--ckpt", required=True, help="Path to .pt training checkpoint")
    p.add_argument("--out", required=True, help="Output directory for save_pretrained")
    p.add_argument("--tokenizer", default=None, help="Optional local tokenizer dir/json to copy")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    wrapper = RiemannianLMForCausalLM.from_training_checkpoint(args.ckpt, map_location="cpu")
    wrapper.save_pretrained(args.out)
    n_params = sum(p.numel() for p in wrapper.parameters())
    print(f"Saved HF model ({n_params/1e6:.2f}M params) -> {args.out}")

    if args.tokenizer:
        import shutil
        if os.path.isdir(args.tokenizer):
            for name in os.listdir(args.tokenizer):
                src = os.path.join(args.tokenizer, name)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(args.out, name))
        elif os.path.isfile(args.tokenizer):
            shutil.copy2(args.tokenizer, os.path.join(args.out, os.path.basename(args.tokenizer)))
        print(f"Copied tokenizer artifacts from {args.tokenizer}")


if __name__ == "__main__":
    main()
