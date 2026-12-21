# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research experiment: "Sculpting the Latent Space — Riemannian Neural ODEs for Language Modeling." It replaces the flat Euclidean latent space of a Transformer language model with a learned, position-dependent Riemannian manifold, and trains a continuous-time ODE flow $dz/dt = g^{-1}(z) \cdot f_\theta(z)$ on the TinyStories dataset.

## Commands

There is no test suite, linter, or build system. The repo is a shared model module, a config system, two executable Python scripts, and a LaTeX paper.

**Run training** (downloads TinyStories from Hugging Face, trains ~40k steps, writes checkpoints every 1000 steps, evaluates on held-out data every 1000 steps, and generates every 500 steps):

```
pip install torch transformers datasets tokenizers tqdm matplotlib numpy
python riemannian_ode.py [--config config.json] [--resume ckpt_v2_12000.pt] [--val-split 0.1] [--streaming]
```

Flags:
- `--config` — path to JSON config file (default: `config.json`)
- `--resume` — path to checkpoint to resume from (restores model + optimizer state + step counter)
- `--val-split` — fraction of data to hold out for validation (default: 0.1)
- `--streaming` — use streaming dataset (tokenize on-the-fly, no pickle cache)

Training logs to `training_log.txt`; checkpoints named `ckpt_v2_XXXXX.pt`. Validation loss and perplexity are printed every `eval_every` steps (default 1000).

**Run with streaming dataset** (memory-efficient, tokenizes on-the-fly):

```
python riemannian_ode.py --streaming
```

**Visualize a checkpoint** (2×2 figure: metric curvature surface, flow quiver, real trajectories, linearity histogram):

```
python visualize_metric.py --checkpoint 64/ckpt_v2_12000.pt --alpha 0.05 --dt 0.1 --ode_steps 8
```

The visualizer imports model classes from the shared `riemannian_model.py` module. Default checkpoint is `riemannian_ode_v2.pt`.

**Generate text from a checkpoint**: use `model.generate(...)` (nucleus sampling) or `model.generate_beam(...)` (beam search), both defined in `riemannian_model.py`; no separate CLI entry point.

**Configuration** (`config.json`): all hyperparameters live in one JSON file. Override individual values by editing the file or passing a different `--config`. Supported keys:

```json
{
  "model": { "d_model": 384, "n_heads": 4, "n_enc_layers": 4, "seq_len": 192,
             "metric_type": "learned", "metric_rank": 64, "metric_alpha": 0.05,
             "epsilon": 0.1, "vocab_size": 4096,
             "horizon_radius": 1.0, "bump_strength": 5.0, "bump_width": 0.5,
             "rotation": 0.3 },
  "training": { "batch": 32, "lr": 3e-4, "steps": 40000, "log_every": 50,
                "gen_every": 500, "eval_every": 1000, "ode_steps_train": 6,
                "ode_steps_infer": 8, "dt": 0.1, "lambda_field": 1e-4,
                "lambda_metric": 1e-4, "streaming": false, "val_split": 0.1 }
}
```

**Metric geometry** (`model.metric_type` in config): four geometries are available, selectable via `metric_type`:

- **`learned`** (default): $g(z) = \epsilon I + \alpha U(z)^T U(z)$ — fully learned low-rank perturbation. The MLP shapes the topography through the volume-preservation + field penalty tug-of-war.
- **`finsler`**: $g(z, v) = \epsilon I + \alpha U(z, v)^T U(z, v)$ — direction-dependent (Finsler) metric. The MLP takes $[z; v]$ as input, so the effective geometry changes with the direction of travel. This creates direction-sensitive friction — moving "downhill" vs "uphill" from the same point feels different.
- **`schwarzschild`**: radial metric with a horizon bump at radius $r_h$. $g(z) = a(r) \hat{z}\hat{z}^T + b(r)(I - \hat{z}\hat{z}^T)$ where $a(r) = 1 + c \exp(-((r-r_h)/w)^2)$. Creates a topological barrier/basin at the horizon radius — analogous to the Schwarzschild horizon.
- **`kerr`**: like Schwarzschild but with an additional antisymmetric rotation term. Introduces frame-dragging — trajectories spiral around the horizon rather than crossing it straight.

The metric type is chosen at model construction; all other code (training loop, evaluation, visualization) works unchanged thanks to the shared `RiemannianMetric` interface.

**Data directories**:
- `24/` — rank-24 checkpoints (steps 2000, 3000) from the restricted "terraforming phase"
- `64/` — rank-64 checkpoints (steps 2000, 3000, 12000, 15000) from the converged "equilibrium phase", plus the semantic map renders

**Data tracking**: `.pt` checkpoints are tracked via Git LFS (see `.gitattributes`).

## Architecture

The model is split across three files:

- **`riemannian_model.py`** — shared model definitions: `RiemannianMetric` base class + four metric implementations (`LearnedMetric`, `FinslerMetric`, `SchwarzschildMetric`, `KerrMetric`), `RiemannianODECell`, `TransformerEncoder`, `RiemannianODEModel`. Both training and visualization import from here, so any architecture change is made in one place.
- **`riemannian_ode.py`** — training pipeline: dataset (`TinyStoriesDataset` + `TinyStoriesStreamingDataset`), training loop with AdamW + cosine schedule + gradient clipping, checkpoint save/resume, held-out evaluation with perplexity, and generation routines.
- **`visualize_metric.py`** — standalone visualizer; imports model classes from `riemannian_model.py` to load a checkpoint and render metric/flow/trajectory/linearity figures plus a dedicated semantic map.

The model has three phases:

**1. Encoding** (`TransformerEncoder` in `riemannian_model.py`): standard Transformer encoder (4 layers, 4 heads, norm-first) maps token ids → starting latent $z_0$.

**2. Integration** (`RiemannianODECell` + pluggable `RiemannianMetric` in `riemannian_model.py`): state evolves under the metric-weighted flow $dz/dt = g^{-1}(z) \cdot f_\theta(z)$. Two integrators are available:

- **RK4** (default, 4th-order Runge-Kutta): more accurate trajectory integration, better for visualization and generation. Each step computes 4 intermediate slopes.
- **Forward Euler** (1st-order): simpler, faster per step. Set `integrator="euler"` on `RiemannianODECell` to use.

The inverse and log-determinant use the Woodbury identity; batched solves fall back to CPU on MPS/Metal.

- **Learned**: $g(z) = \epsilon I + \alpha U(z)^T U(z)$ — fully learned low-rank perturbation via MLP. The topography emerges from the volume-preservation + field penalty tug-of-war.
- **Finsler**: $g(z, v) = \epsilon I + \alpha U(z, v)^T U(z, v)$ — direction-dependent metric. The MLP takes $[z; v]$ as input, so friction depends on direction of travel.
- **Schwarzschild**: radial metric with horizon bump $a(r) = 1 + c \exp(-((r-r_h)/w)^2)$. Creates a topological barrier at radius $r_h$.
- **Kerr**: Schwarzschild + antisymmetric rotation term. Trajectories spiral around the horizon (frame-dragging).

The inverse and log-determinant use the Woodbury identity; batched solves fall back to CPU on MPS/Metal.

The vector field $f_\theta$ is zero-initialized at its output layer, so the ODE starts as the identity map and must actively learn to flow.

**3. Decoding** (`RiemannianODEModel.forward` in `riemannian_model.py`): the final integrated state $z_T$ is projected through a tied output layer to vocabulary logits; cross-entropy is applied only at $z_T$, not inside the ODE loop.

**Regularization (the "tug-of-war")**:
- Field penalty $\lambda_{field} \|f(z_T)\|^2$ — pushes the flow to settle into deep attractor basins (settling story).
- Metric penalty $\lambda_{metric} (\log \det g)^2$ — enforces average volume preservation; for every low-friction valley dug to save fuel, a corresponding high-friction hill must be built to balance $\log \det \approx 0$.

**Held-out evaluation**: every `eval_every` steps (default 1000), the model is evaluated on a held-out split (default 10% of data). The script reports validation cross-entropy loss and perplexity ($\exp(\text{loss})$), computed with `n_steps=ode_steps_infer` ODE steps and no field/metric penalties.

**Two experimental regimes** (reflected in the `24/` and `64/` directories):
- Rank-24 ("terraforming phase"): restricted geometric capacity produces a single "friction cliff" — chaotic, high detour tax (~50%), plunging linearity.
- Rank-64 ("equilibrium phase"): expanded capacity resolves into a smooth saddle with volume equilibrium ($\log \det \approx 0.003$), deep basins ($f_{decay} \approx 0.02$), and linearity ~0.80.

**Generation** uses nucleus sampling with repetition penalty (`generate`) or beam search (`generate_beam`), both running the ODE at each token step with `ODE_STEPS_INFER = 8`.

## Key files

- `riemannian_model.py` — shared model definitions: `RiemannianMetric` base class + four metric implementations (`LearnedMetric`, `FinslerMetric`, `SchwarzschildMetric`, `KerrMetric`), `RiemannianODECell`, `TransformerEncoder`, `RiemannianODEModel`; imported by both training and visualization.
- `config.py` / `config.json` — configuration system: `ModelConfig` and `TrainingConfig` dataclasses with all hyperparameters as defaults; loadable from JSON. Includes `metric_type` to select geometry.
- `riemannian_ode.py` — full training pipeline: `TinyStoriesDataset` (pre-tokenized, cached) and `TinyStoriesStreamingDataset` (tokenize on-the-fly), `evaluate()` for held-out perplexity, training loop with checkpoint save/resume, and generation routines.
- `visualize_metric.py` — standalone visualizer; imports model classes from `riemannian_model.py` to load a checkpoint and render metric/flow/trajectory/linearity figures plus a dedicated semantic map.
- `Riemannian_Neural_ODEs.tex` / `Riemannian_Neural_ODEs.pdf` — the research paper documenting the method, the terraforming/equilibrium phases, and the semantic cartography.
- `README.md` — extended narrative of the research (abstract, methodology, phases, results, future work).

## Foreign-agent configs

I found OpenAI Codex and Gemini CLI config directories at `~/.codex` and `~/.gemini`. If you'd like to import their settings, slash commands, or agents into this session, reply `/import` to scan and list what's importable, then `/import --yes=<digest>` to apply the user-level items (the scan output names the digest). I will not read or write those configs directly.