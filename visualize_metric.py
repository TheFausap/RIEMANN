#!/usr/bin/env python3
"""
Metric + Flow Visualizer  (v2)
==============================
Loads a trained RiemannianODEModel checkpoint and visualises BOTH the
learned metric tensor AND the actual flow it induces.

What you see (2×2 grid):
  1. 3D surface of log det g(z) — manifold curvature in the PCA plane
  2. Top-down heatmap + flow quiver — arrows show g⁻¹(z)·f(z) direction,
     coloured by magnitude
  3. Real trajectories — integrate real latents and project the paths
     onto the same plane. Blue dots = z_0, pink dots = z_final.
  4. Linearity histogram — ||z_T-z_0|| / Σ||z_{t+1}-z_t|| per trajectory,
     measured in the full d-dim space (not the 2D projection).
     1.0 = straight line; <1.0 = curved.

The latent space is 384-dim — we project to 2D via PCA on real latents.
The metric and flow are evaluated in 384-dim and then projected.

Usage:
  python visualize_metric.py --checkpoint ckpt_v2_03000.pt \\
         --alpha 0.05 --dt 0.1 --ode_steps 8
"""

import argparse
import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LightSource

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()          else
    "cpu"
)

# ── Defaults (override via CLI) ──────────────────────────────────────────────
D_MODEL_DEFAULT = 384
RANK_DEFAULT    = 64
ALPHA_DEFAULT   = 0.05
DT_DEFAULT      = 0.1
STEPS_DEFAULT   = 8
N_HEADS         = 4
N_ENC_LAYERS    = 4
SEQ_LEN         = 192
METRIC_RANK     = 64
METRIC_ALPHA    = 0.05    # softer than v1 (0.5) — prevents g⁻¹ from collapsing the flow
EPSILON         = 0.1


# ── Minimal re-definition of the model (mirrors riemannian_ode.py) ───────────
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

        # Force contiguous memory to prevent MPS kernel panic
        Uv  = torch.einsum("nrd,nd->nr",  U, v_flat).contiguous()
        UUt = torch.einsum("nrd,nsd->nrs", U, U).contiguous()
        
        M = self.epsilon * torch.eye(self.rank, device=z.device).unsqueeze(0) + self.alpha * UUt
        M = M.contiguous()
        
        # MPS fallback for batched linear algebra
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
        
        # MPS fallback for determinant
        if M.device.type == 'mps':
            ld = torch.linalg.slogdet(M.cpu())[1].to(z.device)
        else:
            ld = torch.linalg.slogdet(M)[1]   
        
        ld = ld + (self.dim - self.rank) * math.log(self.epsilon)
        
        if reduce == 'mean':
            return ld.mean()
        return ld


class RiemannianODECell(nn.Module):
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


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_len=SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos   = nn.Embedding(max_len, d_model)
        enc_layer  = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm    = nn.LayerNorm(d_model)

    def forward(self, x):
        B, T = x.shape
        pos  = torch.arange(T, device=x.device).unsqueeze(0)
        h    = self.embed(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h    = self.encoder(h, mask=mask, is_causal=True)
        return self.norm(h)


class RiemannianODEModel(nn.Module):
    def __init__(self, vocab_size, d_model, rank, alpha):
        super().__init__()
        self.d_model  = d_model
        self.encoder  = TransformerEncoder(vocab_size, d_model, N_HEADS, N_ENC_LAYERS)
        self.metric   = LearnedMetric(d_model, rank=rank, alpha=alpha)
        self.ode      = RiemannianODECell(d_model, self.metric)
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.out_proj.weight = self.encoder.embed.weight


# ── Data collection ──────────────────────────────────────────────────────────
@torch.no_grad()
def collect_latents(model, tokenizer, n_samples):
    """Encode n_samples stories, return all latent vectors stacked."""
    from datasets import load_dataset
    print(f"Collecting latents from {n_samples} samples…")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    zs = []
    for i, row in enumerate(ds):
        if i >= n_samples:
            break
        ids = tokenizer.encode(
            row["text"], truncation=True, max_length=SEQ_LEN,
            padding="max_length", return_tensors="pt"
        )[0].unsqueeze(0).to(DEVICE)
        z = model.encoder(ids)
        zs.append(z[0].cpu())
    zs = torch.cat(zs, dim=0)
    print(f"  Collected {zs.shape[0]} vectors in R^{zs.shape[1]}")
    return zs


def pca_project(zs, n_components=2):
    """PCA via SVD. Returns mean, components, explained_pct, proj_std, projections."""
    zs_np  = zs.numpy().astype(np.float32)
    mean   = zs_np.mean(axis=0)
    zs_c   = zs_np - mean
    U, S, Vt = np.linalg.svd(zs_c, full_matrices=False)
    components = Vt[:n_components]                    # (k, d)
    variance   = (S[:n_components] ** 2) / (len(zs_np) - 1)
    total_var  = (S ** 2).sum() / (len(zs_np) - 1)
    explained  = variance.sum() / total_var * 100
    projections = zs_c @ components.T                 # (N, k)
    proj_std   = projections.std(axis=0)              # (k,)
    print(f"  PCA: top 2 components explain {explained:.1f}% of variance")
    print(f"  Projection std: PC1={proj_std[0]:.2f}, PC2={proj_std[1]:.2f}")
    return mean, components, explained, proj_std, projections


# ── Build a grid in the PCA plane ────────────────────────────────────────────
def _build_pca_grid(mean, components, proj_std, grid_size, scale):
    """Construct a (grid_size × grid_size) grid in the PCA plane, in std-dev units.
    Returns (XX, YY, z_grid) where z_grid is the d-dim reconstruction."""
    xs = np.linspace(-scale * proj_std[0], scale * proj_std[0], grid_size)
    ys = np.linspace(-scale * proj_std[1], scale * proj_std[1], grid_size)
    XX, YY = np.meshgrid(xs, ys)

    mean_t = torch.tensor(mean,          dtype=torch.float32, device=DEVICE)
    pc1    = torch.tensor(components[0], dtype=torch.float32, device=DEVICE)
    pc2    = torch.tensor(components[1], dtype=torch.float32, device=DEVICE)
    xx_flat = torch.tensor(XX.ravel(), dtype=torch.float32, device=DEVICE)
    yy_flat = torch.tensor(YY.ravel(), dtype=torch.float32, device=DEVICE)

    z_grid = (mean_t.unsqueeze(0)
              + xx_flat.unsqueeze(1) * pc1.unsqueeze(0)
              + yy_flat.unsqueeze(1) * pc2.unsqueeze(0))
    return XX, YY, z_grid, pc1, pc2


@torch.no_grad()
def evaluate_metric_on_grid(model, mean, components, proj_std, grid_size, scale):
    print(f"  Evaluating metric on {grid_size}×{grid_size} grid…")
    XX, YY, z_grid, _, _ = _build_pca_grid(
        mean, components, proj_std, grid_size, scale
    )
    batch   = 512
    logdets = []
    for i in range(0, len(z_grid), batch):
        ld = model.metric.log_det(z_grid[i:i+batch], reduce='none')
        logdets.append(ld.cpu())
    ZZ = torch.cat(logdets).numpy().reshape(grid_size, grid_size)
    return XX, YY, ZZ, z_grid


@torch.no_grad()
def evaluate_flow_on_grid(model, mean, components, proj_std, grid_size, scale):
    """Evaluate dz/dt = g⁻¹(z)·f(z) on the PCA grid and project back to 2D."""
    print(f"  Evaluating flow   on {grid_size}×{grid_size} grid…")
    XX, YY, z_grid, pc1, pc2 = _build_pca_grid(
        mean, components, proj_std, grid_size, scale
    )
    v   = model.ode.f(z_grid)
    dz  = model.metric.metric_grad(z_grid, v)
    DX  = (dz @ pc1).cpu().numpy().reshape(grid_size, grid_size)
    DY  = (dz @ pc2).cpu().numpy().reshape(grid_size, grid_size)
    return XX, YY, DX, DY


# ── Real trajectories ────────────────────────────────────────────────────────
@torch.no_grad()
def integrate_real_trajectories(model, z0_real, n_steps, dt):
    """Integrate real latents through the ODE, record full trajectory.
    Returns (n_steps+1, N, d)."""
    print(f"  Integrating {z0_real.shape[0]} trajectories for {n_steps} steps…")
    z = z0_real.to(DEVICE)
    traj = [z.clone()]
    for _ in range(n_steps):
        v  = model.ode.f(z)
        dz = model.metric.metric_grad(z, v)
        z  = z + dt * dz
        traj.append(z.clone())
    return torch.stack(traj, dim=0)


def project_trajectories(trajectories, mean, components):
    """Project (T+1, N, d) → (T+1, N, 2) onto the PCA plane."""
    mean_t = torch.tensor(mean,       dtype=torch.float32, device=trajectories.device)
    comps  = torch.tensor(components, dtype=torch.float32, device=trajectories.device)
    centered = trajectories - mean_t
    return (centered @ comps.T).cpu().numpy()


def per_trajectory_linearity(trajectories):
    """Compute displacement / path_length per trajectory in original d-dim space.
    Returns (linearity, displacement, path_length) — all numpy arrays of shape (N,)."""
    displacements = (trajectories[-1] - trajectories[0]).norm(dim=-1)
    steps         = trajectories[1:] - trajectories[:-1]
    path_lengths  = steps.norm(dim=-1).sum(dim=0)
    linearity     = (displacements / (path_lengths + 1e-8)).cpu().numpy()
    return linearity, displacements.cpu().numpy(), path_lengths.cpu().numpy()

@torch.no_grad()
def overlay_token_map(model, tokenizer, XX, YY, z_grid, ax, grid_size, skip=4):
    """Samples points across the grid and overlays the predicted token."""
    print("  Mapping vocabulary to topography...")
    
    # Evaluate logits for the entire grid
    logits = model.out_proj(z_grid.to(DEVICE))
    top_tokens = logits.argmax(dim=-1).cpu().numpy()
    
    # Reshape back to 2D grid
    top_tokens_2d = top_tokens.reshape(grid_size, grid_size)
    
    # We don't want a word on every single pixel, so we skip every N points
    for i in range(0, grid_size, skip):
        for j in range(0, grid_size, skip):
            token_id = top_tokens_2d[i, j]
            word = tokenizer.decode([token_id]).strip()
            
            # Clean up empty or weird tokens
            if not word or word in ["<|endoftext|>", ",", ".", '"']:
                continue
                
            x, y = XX[i, j], YY[i, j]
            
            # Plot the word!
            ax.text(x, y, word, color="white", fontsize=6, alpha=0.6, 
                    ha="center", va="center", family="monospace",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#000000", alpha=0.3, edgecolor="none"))

# ── Plotting ─────────────────────────────────────────────────────────────────
def plot_everything(model, tok, z_grid, 
                    XX, YY, ZZ,
                    FXX, FYY, DX, DY,
                    traj_proj, linearity, displacements, path_lengths,
                    explained, args, output_path):

    fig = plt.figure(figsize=(14, 12), facecolor="#0f0f0f")

    # ── Panel 1: 3D surface ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1, projection="3d", facecolor="#0f0f0f")
    ls   = LightSource(azdeg=225, altdeg=45)
    zn   = (ZZ - ZZ.min()) / (ZZ.max() - ZZ.min() + 1e-8)
    rgb  = ls.shade(zn, cmap=cm.plasma, vert_exag=1.5, blend_mode="soft")
    ax1.plot_surface(XX, YY, ZZ, facecolors=rgb, antialiased=True,
                     linewidth=0, shade=False)
    ax1.set_xlabel("PC1", color="#aaa", fontsize=9)
    ax1.set_ylabel("PC2", color="#aaa", fontsize=9)
    ax1.set_zlabel("log det g(z)", color="#aaa", fontsize=9)
    ax1.set_title(f"metric curvature\n({explained:.1f}% var explained)",
                  color="white", fontsize=10, pad=10)
    ax1.tick_params(colors="#666", labelsize=7)
    for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#222")
    ax1.grid(True, color="#222", linewidth=0.4)

    # ── Panel 2: heatmap + flow quiver ──────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2, facecolor="#0f0f0f")
    im  = ax2.contourf(XX, YY, ZZ, levels=40, cmap="plasma")
    ax2.contour(XX, YY, ZZ, levels=10, colors="white",
                linewidths=0.2, alpha=0.3)

    # Unit-length arrows, coloured by magnitude — keeps direction readable
    # regardless of how fast or slow the flow is in any region.
    mag      = np.sqrt(DX ** 2 + DY ** 2)
    mag_safe = np.where(mag > 1e-8, mag, 1.0)
    DXn      = DX / mag_safe
    DYn      = DY / mag_safe
    ax2.quiver(FXX, FYY, DXn, DYn, mag,
               cmap="cool", scale=28, width=0.0028,
               headwidth=4, headlength=5, alpha=0.9)

    cb = plt.colorbar(im, ax=ax2, label="log det g(z)", shrink=0.8)
    cb.ax.yaxis.label.set_color("#aaa")
    cb.ax.tick_params(colors="#666", labelsize=7)
    ax2.set_xlabel("PC1", color="#aaa", fontsize=9)
    ax2.set_ylabel("PC2", color="#aaa", fontsize=9)
    ax2.set_title("metric + flow\n"
                  "arrows = g⁻¹(z)·f(z) direction, colour = magnitude",
                  color="white", fontsize=10)
    ax2.tick_params(colors="#666", labelsize=7)

    # ── Panel 3: real trajectories ──────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3, facecolor="#0f0f0f")
    ax3.contourf(XX, YY, ZZ, levels=40, cmap="plasma", alpha=0.4)

    T_plus_1, N_traj, _ = traj_proj.shape
    cmap_t = cm.cool

    # Plot each trajectory as a sequence of coloured segments (cyan→magenta)
    for n in range(N_traj):
        path = traj_proj[:, n, :]
        for t in range(T_plus_1 - 1):
            c = cmap_t(t / max(T_plus_1 - 1, 1))
            ax3.plot(path[t:t+2, 0], path[t:t+2, 1], color=c,
                     linewidth=0.7, alpha=0.7)

    # Start / end markers (all at once for speed)
    starts = traj_proj[0]
    ends   = traj_proj[-1]
    ax3.scatter(starts[:, 0], starts[:, 1], s=12, c="#60a5fa",
                edgecolors="white", linewidths=0.4, zorder=5, label="z_0")
    ax3.scatter(ends[:, 0],   ends[:, 1],   s=12, c="#f472b6",
                edgecolors="white", linewidths=0.4, zorder=5, label="z_T")

    overlay_token_map(model, tok, XX, YY, z_grid, ax3, grid_size=args.grid, skip=6)

    ax3.set_xlabel("PC1", color="#aaa", fontsize=9)
    ax3.set_ylabel("PC2", color="#aaa", fontsize=9)
    ax3.set_title(f"real trajectories ({N_traj} samples, "
                  f"{T_plus_1-1} ODE steps)",
                  color="white", fontsize=10)
    ax3.tick_params(colors="#666", labelsize=7)
    ax3.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
               edgecolor="#333", loc="upper right")

    # Keep axes aligned with panels 1 & 2; some trajectories may run off,
    # which is itself informative.
    ax3.set_xlim(XX.min(), XX.max())
    ax3.set_ylim(YY.min(), YY.max())

    # ── Panel 4: linearity histogram + stats ───────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4, facecolor="#0f0f0f")
    ax4.hist(linearity, bins=30, color="#f472b6", edgecolor="white",
             linewidth=0.5, alpha=0.85, range=(0, 1))
    ax4.axvline(linearity.mean(), color="#60a5fa", linewidth=2,
                linestyle="--", label=f"mean = {linearity.mean():.3f}")
    ax4.set_xlim(0, 1)
    ax4.set_xlabel("linearity  =  ||z_T − z_0||  /  Σ ||z_{t+1} − z_t||",
                   color="#aaa", fontsize=9)
    ax4.set_ylabel("count", color="#aaa", fontsize=9)
    ax4.set_title("trajectory linearity (d-dim, not projected)\n"
                  "1.0 = straight, lower = curved",
                  color="white", fontsize=10)
    ax4.tick_params(colors="#666", labelsize=7)
    ax4.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
               edgecolor="#333", loc="upper left")
    ax4.grid(True, color="#222", linewidth=0.4)

    # Stats box (top-right of histogram panel — usually empty space there)
    stats_text = (
        f"checkpoint : {os.path.basename(args.checkpoint)}\n"
        f"α = {args.alpha}   rank = {args.rank}\n"
        f"ODE: {args.ode_steps} steps × dt={args.dt}\n"
        f"\n"
        f"log det g(z):\n"
        f"  range : [{ZZ.min():.2f}, {ZZ.max():.2f}]\n"
        f"  μ ± σ : {ZZ.mean():.2f} ± {ZZ.std():.2f}\n"
        f"\n"
        f"trajectories ({len(linearity)}):\n"
        f"  ‖z_T−z_0‖   μ={displacements.mean():.2f}\n"
        f"  path length μ={path_lengths.mean():.2f}\n"
        f"  linearity   μ={linearity.mean():.3f}\n"
        f"              σ={linearity.std():.3f}"
    )
    ax4.text(0.97, 0.97, stats_text, transform=ax4.transAxes,
             fontsize=7, color="#bbb", verticalalignment="top",
             horizontalalignment="right", family="monospace", zorder=10,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1a1a",
                       edgecolor="#333", alpha=0.92))

    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    print(f"\nSaved → {output_path}")
    plt.close()

def plot_dedicated_token_map(model, tokenizer, XX, YY, ZZ, trajectories, traj_proj, output_path="semantic_map_hr.png"):
    """Generates a high-res map of the trajectory destinations and their words."""
    fig, ax = plt.subplots(figsize=(16, 16), facecolor="#0f0f0f")
    
    # Draw the topography
    ax.contourf(XX, YY, ZZ, levels=40, cmap="plasma", alpha=0.3)
    
    print("  Mapping vocabulary to trajectory endpoints...")
    
    # 1. Get the final vectors (z_T) for all trajectories
    z_T = trajectories[-1].to(DEVICE)
    
    # 2. Ask the output projection what word these vectors represent
    logits = model.out_proj(z_T)
    top_tokens = logits.argmax(dim=-1).cpu().numpy()
    
    # 3. Draw the trajectories so we see the flow paths
    T_plus_1, N_traj, _ = traj_proj.shape
    cmap_t = cm.cool
    for n in range(N_traj):
        path = traj_proj[:, n, :]
        for t in range(T_plus_1 - 1):
            c = cmap_t(t / max(T_plus_1 - 1, 1))
            ax.plot(path[t:t+2, 0], path[t:t+2, 1], color=c, linewidth=0.8, alpha=0.5)
        
        # Start marker (cyan)
        ax.scatter(path[0, 0], path[0, 1], s=15, c="#60a5fa", edgecolors="white", linewidths=0.5, zorder=5)

    # 4. Label the final destinations (magenta bounding boxes)
    for n in range(N_traj):
        word = tokenizer.decode([top_tokens[n]]).strip()
        x, y = traj_proj[-1, n, 0], traj_proj[-1, n, 1]
        
        # Give a fallback for completely empty tokens
        if not word:
            word = "␣"
            
        ax.text(x, y, word, color="white", fontsize=11, alpha=1.0, 
                ha="center", va="center", family="monospace", zorder=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#111111", alpha=0.8, edgecolor="#f472b6", linewidth=1.0))

    ax.set_xlabel("PC1", color="#aaa", fontsize=12)
    ax.set_ylabel("PC2", color="#aaa", fontsize=12)
    ax.set_title("Semantic Topography: Trajectory Destinations (Step 12000)", color="white", fontsize=16, pad=20)
    ax.tick_params(colors="#666")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="#0f0f0f")
    print(f"Saved dedicated semantic map → {output_path}")
    plt.close()

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",     default="riemannian_ode_v2.pt")
    p.add_argument("--samples",        type=int,   default=200,
                   help="how many TinyStories sequences to encode for PCA")
    p.add_argument("--n_trajectories", type=int,   default=40,
                   help="how many real latents to integrate as trajectories")
    p.add_argument("--grid",           type=int,   default=48,
                   help="grid resolution for log_det heatmap & surface")
    p.add_argument("--flow_grid",      type=int,   default=20,
                   help="grid resolution for flow quiver (coarser is clearer)")
    p.add_argument("--scale",          type=float, default=3.0,
                   help="grid extent in units of projection std-dev")
    p.add_argument("--alpha",          type=float, default=ALPHA_DEFAULT)
    p.add_argument("--rank",           type=int,   default=RANK_DEFAULT)
    p.add_argument("--dim",            type=int,   default=D_MODEL_DEFAULT)
    p.add_argument("--dt",             type=float, default=DT_DEFAULT)
    p.add_argument("--ode_steps",      type=int,   default=STEPS_DEFAULT)
    p.add_argument("--output",         default="metric_flow.png")
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token

    # ── Load model ─────────────────────────────────────────────────────────
    print(f"Loading checkpoint: {args.checkpoint}")
    model = RiemannianODEModel(
        vocab_size=tok.vocab_size, d_model=args.dim,
        rank=args.rank, alpha=args.alpha,
    ).to(DEVICE)

    ckpt  = torch.load(args.checkpoint, map_location=DEVICE)
    state = ckpt["model"] if "model" in ckpt else ckpt

    # Use checkpoint config if present
    if isinstance(ckpt, dict) and "config" in ckpt:
        cfg = ckpt["config"]
        if "alpha" in cfg and cfg["alpha"] != args.alpha:
            print(f"  WARNING: checkpoint α={cfg['alpha']} ≠ CLI α={args.alpha}; "
                  f"using checkpoint value")
            model.metric.alpha = cfg["alpha"]
            args.alpha         = cfg["alpha"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"  Ignored {len(unexpected)} unexpected keys "
              f"(first 3: {unexpected[:3]})")
    if missing:
        crit = [k for k in missing if not k.endswith("log_scale")]
        if crit:
            print(f"  WARNING: {len(crit)} weight keys missing from checkpoint:")
            for k in crit[:8]:
                print(f"    - {k}")
            print(f"  Visualisation may not reflect a properly trained model.")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters: {n_params:.2f}M")

    # ── Pipeline ───────────────────────────────────────────────────────────
    zs = collect_latents(model, tok, n_samples=args.samples)

    mean, components, explained, proj_std, projections = pca_project(zs)
    if explained < 30:
        print(f"  WARNING: only {explained:.1f}% variance explained — "
              f"the 2D slice may miss most of the geometry.")

    XX, YY, ZZ, z_grid  = evaluate_metric_on_grid(
        model, mean, components, proj_std,
        grid_size=args.grid, scale=args.scale)
    FXX, FYY, DX, DY    = evaluate_flow_on_grid(
        model, mean, components, proj_std,
        grid_size=args.flow_grid, scale=args.scale)

    # Subsample real latents for trajectory traces
    n_traj    = min(args.n_trajectories, zs.shape[0])
    idx       = torch.randperm(zs.shape[0])[:n_traj]
    z0_sample = zs[idx]
    trajectories = integrate_real_trajectories(
        model, z0_sample, n_steps=args.ode_steps, dt=args.dt)
    traj_proj    = project_trajectories(trajectories, mean, components)
    linearity, displacements, path_lengths = per_trajectory_linearity(trajectories)
    
    # ── Console summary ────────────────────────────────────────────────────
    print(f"\nMetric surface:")
    print(f"  log det range : [{ZZ.min():.3f}, {ZZ.max():.3f}]")
    print(f"  μ / σ         : {ZZ.mean():.3f} / {ZZ.std():.3f}")
    print(f"\nFlow magnitude on grid:")
    flow_mag = np.sqrt(DX ** 2 + DY ** 2)
    print(f"  range         : [{flow_mag.min():.3f}, {flow_mag.max():.3f}]")
    print(f"  μ / σ         : {flow_mag.mean():.3f} / {flow_mag.std():.3f}")
    print(f"\nTrajectory geometry (full d={args.dim} dim, not projected):")
    print(f"  displacement  : μ={displacements.mean():.3f}  σ={displacements.std():.3f}")
    print(f"  path length   : μ={path_lengths.mean():.3f}  σ={path_lengths.std():.3f}")
    print(f"  linearity     : μ={linearity.mean():.3f}  σ={linearity.std():.3f}")
    print(f"  (1.0 = straight line, lower = curved)")

    # ── Render ─────────────────────────────────────────────────────────────
    print("\nRendering…")
    plot_everything(model, tok, z_grid, 
        XX, YY, ZZ,
        FXX, FYY, DX, DY,
        traj_proj, linearity, displacements, path_lengths,
        explained, args, args.output,
    )

    plot_dedicated_token_map(model, tok, XX, YY, ZZ, trajectories, traj_proj, "semantic_map_hr.png")
    
if __name__ == "__main__":
    main()
