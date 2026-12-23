#!/usr/bin/env python3
"""
Shared model definitions for the Riemannian Neural ODE project.

Both training (train_babylm.py / riemannian_ode.py), the Hugging Face wrapper
(hf_riemann.py), benchmarking (bench_cuda.py), and visualization
(visualize_metric.py) import from here.

Pluggable metric geometries:
  - none            : plain causal Transformer baseline (no ODE cell)
  - euclidean       : g(z) = I  (Euclidean Neural ODE ablation)
  - diagonal        : g(z) = diag(exp(s(z)))  (O(d) ablation, valleys + hills)
  - diag_low_rank   : g(z) = diag(exp(s(z))) + α U(z)ᵀ U(z)  (primary BabyLM metric)
  - learned         : g(z) = εI + α U(z)ᵀ U(z)  (legacy v2 checkpoint compat)
  - finsler         : g(z, v) = εI + α U(z, v)ᵀ U(z, v)  (direction-dependent)
  - schwarzschild   : radial metric with horizon bump
  - kerr            : radial metric with horizon bump + frame-dragging term

Numerical precision:
  The Transformer backbone and metric MLPs run cleanly in bf16/fp16 under
  torch.amp.autocast, while the Woodbury + Matrix Determinant Lemma solve
  is explicitly promoted to float32 (with autocast disabled) using a single
  torch.linalg.cholesky_ex + torch.cholesky_solve on the r×r SPD matrix:

      M = I_r + α · Ũ Ũᵀ,   Ũ = U · D^{-1/2},   D = diag(exp(s))

  so that:
      g⁻¹ v      = D^{-1/2} (ṽ - α · Ũᵀ M⁻¹ (Ũ ṽ)),   ṽ = D^{-1/2} v
      log det g  = Σ_i s_i + 2 · Σ_j log L_{jj}
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def get_device() -> str:
    """Pick the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _autocast_disabled(device: torch.device):
    """Disable autocast for the given device so Cholesky always runs in fp32."""
    device_type = device.type if device.type in ("cuda", "cpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=device_type, enabled=False)


# ── Shared fp32 Cholesky Woodbury core ──────────────────────────────────────
def _cholesky_woodbury(
    U: torch.Tensor,
    inv_sqrt_d: torch.Tensor,
    log_d_sum: torch.Tensor,
    v_flat: Optional[torch.Tensor],
    alpha: float,
    eye_r: Optional[torch.Tensor] = None,
    jitter: float = 1e-6,
    need_log_det: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Exact Woodbury solve and/or Matrix Determinant Lemma in float32 using a
    single Cholesky factorization of the r×r SPD matrix M = I_r + α Ũ Ũᵀ.

    Args:
        U          : (N, r, d) low-rank factor
        inv_sqrt_d : (N, d) or (1, 1)  entries of D^{-1/2}
        log_d_sum  : (N,) or scalar    Σ_i log d_i
        v_flat     : (N, d) or None    RHS vector; if None only log_det is computed
        alpha      : scalar > 0
        eye_r      : optional (r, r) identity tensor; created fresh if None to
                     stay immune to HF meta/to_empty uninitialized buffers
        jitter     : tiny diagonal stabilizer on I_r (avoids host sync on info)
        need_log_det: whether to compute log det g

    Returns:
        (g_inv_v, log_det_g) — g_inv_v cast back to v_flat.dtype, log_det_g in fp32.
    """
    orig_dtype = v_flat.dtype if v_flat is not None else U.dtype
    dev = U.device

    with _autocast_disabled(dev):
        U_f = U.float()
        isd = inv_sqrt_d.float()
        # Scale U by D^{-1/2}: Ũ = U · D^{-1/2}  -> (N, r, d)
        U_tilde = U_f * isd.unsqueeze(1) if isd.dim() == 2 else U_f * isd

        # M = (1 + jitter) I_r + α · Ũ Ũᵀ  -> (N, r, r), guaranteed SPD with λ_min >= 1
        UUt = torch.bmm(U_tilde, U_tilde.transpose(1, 2))
        if eye_r is None:
            eye = torch.eye(U_f.shape[1], device=dev, dtype=torch.float32)
        else:
            eye = eye_r.to(device=dev, dtype=torch.float32)
        M = (1.0 + jitter) * eye.unsqueeze(0) + alpha * UUt
        M = 0.5 * (M + M.transpose(1, 2))

        if M.device.type == "mps":
            # MPS/Metal still struggles with batched small Cholesky/solves.
            M_cpu = M.cpu()
            L_cpu, _ = torch.linalg.cholesky_ex(M_cpu)
            g_inv_v = None
            if v_flat is not None:
                v_tilde = v_flat.float() * isd
                Uv = torch.bmm(U_tilde, v_tilde.unsqueeze(-1))  # (N, r, 1)
                x = torch.cholesky_solve(Uv.cpu(), L_cpu).to(dev)
                rhs = v_tilde - alpha * torch.bmm(U_tilde.transpose(1, 2), x).squeeze(-1)
                g_inv_v = (rhs * isd).to(orig_dtype)
            log_det_g = None
            if need_log_det:
                diag_L = L_cpu.diagonal(dim1=-2, dim2=-1)
                ld_M = 2.0 * diag_L.clamp_min(1e-12).log().sum(dim=-1).to(dev)
                log_det_g = ld_M + log_d_sum.float()
        else:
            L, _ = torch.linalg.cholesky_ex(M)
            g_inv_v = None
            if v_flat is not None:
                v_tilde = v_flat.float() * isd
                Uv = torch.bmm(U_tilde, v_tilde.unsqueeze(-1))  # (N, r, 1)
                x = torch.cholesky_solve(Uv, L)
                rhs = v_tilde - alpha * torch.bmm(U_tilde.transpose(1, 2), x).squeeze(-1)
                g_inv_v = (rhs * isd).to(orig_dtype)
            log_det_g = None
            if need_log_det:
                diag_L = L.diagonal(dim1=-2, dim2=-1)
                ld_M = 2.0 * diag_L.clamp_min(1e-12).log().sum(dim=-1)
                log_det_g = ld_M + log_d_sum.float()

    return g_inv_v, log_det_g


def _woodbury_solve(U, v_flat, epsilon, alpha, rank, device):
    """Backward-compatible wrapper for g = εI + α Uᵀ U using fp32 Cholesky."""
    eye_r = torch.eye(rank, device=device, dtype=torch.float32)
    inv_sqrt_d = torch.tensor(1.0 / math.sqrt(epsilon), device=device, dtype=torch.float32)
    log_d_sum = torch.tensor(U.shape[-1] * math.log(epsilon), device=device, dtype=torch.float32)
    g_inv_v, _ = _cholesky_woodbury(
        U, inv_sqrt_d, log_d_sum, v_flat, alpha, eye_r, need_log_det=False
    )
    return g_inv_v


def _woodbury_log_det(U, epsilon, alpha, rank, dim, device):
    """Backward-compatible wrapper for log det(εI + α Uᵀ U) using fp32 Cholesky."""
    eye_r = torch.eye(rank, device=device, dtype=torch.float32)
    inv_sqrt_d = torch.tensor(1.0 / math.sqrt(epsilon), device=device, dtype=torch.float32)
    log_d_sum = torch.tensor(dim * math.log(epsilon), device=device, dtype=torch.float32)
    _, ld = _cholesky_woodbury(
        U, inv_sqrt_d, log_d_sum, None, alpha, eye_r, need_log_det=True
    )
    return ld


# ══════════════════════════════════════════════════════════════════════════
# Base metric class
# ══════════════════════════════════════════════════════════════════════════
class RiemannianMetric(nn.Module):
    """
    Base class for Riemannian metrics on the latent space.

    Subclasses implement:
      - metric_grad(z, v) -> g⁻¹(z, v) · v
      - log_det(z, v=None, reduce='mean') -> log det g(z, v)
      - solve_and_log_det(z, v) -> (g⁻¹(z, v) · v, per-position log det g)
    """
    def __init__(self, dim: int, epsilon: float = 0.1):
        super().__init__()
        self.dim = dim
        self.epsilon = epsilon

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        raise NotImplementedError

    def solve_and_log_det(
        self, z: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_inv_v = self.metric_grad(z, v)
        ld = self.log_det(z, v, reduce=None)
        return g_inv_v, ld


# ══════════════════════════════════════════════════════════════════════════
# 0. Euclidean metric: g(z) = I  (ablation baseline)
# ══════════════════════════════════════════════════════════════════════════
class EuclideanMetric(RiemannianMetric):
    """Flat Euclidean latent space: g(z) = I, log det g(z) = 0."""
    def __init__(self, dim: int, epsilon: float = 1.0):
        super().__init__(dim, epsilon)

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return v

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        ld = torch.zeros(z.shape[:-1], device=z.device, dtype=torch.float32)
        return ld.mean() if reduce == "mean" else ld

    def solve_and_log_det(
        self, z: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return v, torch.zeros(z.shape[:-1], device=z.device, dtype=torch.float32)


# ══════════════════════════════════════════════════════════════════════════
# 1. Diagonal metric: g(z) = diag(exp(s(z)))  (O(d) ablation)
# ══════════════════════════════════════════════════════════════════════════
class DiagonalMetric(RiemannianMetric):
    """
    Position-dependent diagonal metric:
        g(z) = diag(exp(s(z))),   s(z) = bound · tanh(MLP(z))

    Supports both acceleration valleys (s_i < 0) and friction hills (s_i > 0)
    across all d dimensions with zero matrix solves (exact O(d)).
    Output layer is zero-initialized so training starts Euclidean (g = I).
    """
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        log_scale_bound: float = 2.0,
        epsilon: float = 1.0,
    ):
        super().__init__(dim, epsilon)
        h = hidden_dim or max(dim // 2, 64)
        self.log_scale_bound = float(log_scale_bound)
        self.net = nn.Sequential(
            nn.Linear(dim, h),
            nn.SiLU(),
            nn.Linear(h, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _log_diag(self, z: torch.Tensor) -> torch.Tensor:
        return self.log_scale_bound * torch.tanh(self.net(z))

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        s = self._log_diag(z)
        with _autocast_disabled(z.device):
            out = torch.exp(-s.float()) * v.float()
        return out.to(v.dtype)

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        s = self._log_diag(z)
        ld = s.float().sum(dim=-1)
        return ld.mean() if reduce == "mean" else ld

    def solve_and_log_det(
        self, z: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self._log_diag(z)
        with _autocast_disabled(z.device):
            s_f = s.float()
            out = (torch.exp(-s_f) * v.float()).to(v.dtype)
            ld = s_f.sum(dim=-1)
        return out, ld


# ══════════════════════════════════════════════════════════════════════════
# 2. Diagonal + Low-Rank metric: g(z) = diag(exp(s(z))) + α U(z)ᵀ U(z)
# ══════════════════════════════════════════════════════════════════════════
class DiagLowRankMetric(RiemannianMetric):
    """
    Primary BabyLM metric combining an unconstrained-sign diagonal base with an
    anisotropic low-rank perturbation:

        g(z) = D(z) + α · U(z)ᵀ U(z),   D(z) = diag(exp(s(z)))
        s(z) = bound · tanh(s_head(h(z)))

    Eliminates the ε^{d-r} "friction cliff" caused by pinning d-r eigenvalues
    at ε < 1: both valleys (s_i < 0) and hills (s_i > 0) are available at every
    rank r (including r=16, r=64) with well-conditioned float32 Cholesky solves.

    - s_head is zero-initialized so D(z) = I at step 0.
    - u_head uses small random init so U(z) receives non-zero gradient immediately
      (zero-init on U would sit at a dead saddle point of UᵀU).
    """
    def __init__(
        self,
        dim: int,
        rank: int = 64,
        alpha: float = 0.05,
        hidden_dim: Optional[int] = None,
        log_scale_bound: float = 2.0,
        epsilon: float = 1.0,
    ):
        super().__init__(dim, epsilon)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.log_scale_bound = float(log_scale_bound)
        h = hidden_dim or max(dim // 2, 64)

        self.trunk = nn.Sequential(
            nn.Linear(dim, h),
            nn.SiLU(),
        )
        self.s_head = nn.Linear(h, dim)
        self.u_head = nn.Linear(h, self.rank * dim)

        nn.init.zeros_(self.s_head.weight)
        nn.init.zeros_(self.s_head.bias)
        nn.init.normal_(self.u_head.weight, mean=0.0, std=0.02 / math.sqrt(h))
        nn.init.zeros_(self.u_head.bias)

    def _factors(self, z_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(z_flat)
        s = self.log_scale_bound * torch.tanh(self.s_head(h))  # (N, d)
        U = self.u_head(h).reshape(-1, self.rank, self.dim)    # (N, r, d)
        with _autocast_disabled(z_flat.device):
            s_f = s.float()
            inv_sqrt_d = torch.exp(-0.5 * s_f)                 # (N, d)
            log_d_sum = s_f.sum(dim=-1)                        # (N,)
        return U, inv_sqrt_d, log_d_sum

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        shape = z.shape
        z_flat = z.reshape(-1, self.dim)
        v_flat = v.reshape(-1, self.dim)
        U, inv_sqrt_d, log_d_sum = self._factors(z_flat)
        g_inv_v, _ = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, v_flat, self.alpha, need_log_det=False
        )
        return g_inv_v.reshape(shape)

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        shape = z.shape[:-1]
        z_flat = z.reshape(-1, self.dim)
        U, inv_sqrt_d, log_d_sum = self._factors(z_flat)
        _, ld = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, None, self.alpha, need_log_det=True
        )
        ld = ld.reshape(shape)
        return ld.mean() if reduce == "mean" else ld

    def solve_and_log_det(
        self, z: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = z.shape
        z_flat = z.reshape(-1, self.dim)
        v_flat = v.reshape(-1, self.dim)
        U, inv_sqrt_d, log_d_sum = self._factors(z_flat)
        g_inv_v, ld = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, v_flat, self.alpha, need_log_det=True
        )
        return g_inv_v.reshape(shape), ld.reshape(shape[:-1])


# ══════════════════════════════════════════════════════════════════════════
# 3. Legacy learned metric: g(z) = εI + α U(z)ᵀ U(z)
# ══════════════════════════════════════════════════════════════════════════
class LearnedMetric(RiemannianMetric):
    """
    Legacy position-dependent metric:
        g(z) = εI + α U(z)ᵀ U(z)

    Preserved for loading historical TinyStories v2 checkpoints, now backed
    by the single float32 Cholesky Woodbury solver.
    """
    def __init__(self, dim: int, rank: int = 64, alpha: float = 0.05, epsilon: float = 0.1):
        super().__init__(dim, epsilon)
        self.rank = int(rank)
        self.alpha = float(alpha)

        self.net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, self.rank * dim),
        )

    def _const_diag(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_sqrt_d = torch.tensor(1.0 / math.sqrt(self.epsilon), device=device, dtype=torch.float32)
        log_d_sum = torch.tensor(self.dim * math.log(self.epsilon), device=device, dtype=torch.float32)
        return inv_sqrt_d, log_d_sum

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        shape = z.shape
        z_flat = z.reshape(-1, self.dim)
        v_flat = v.reshape(-1, self.dim)
        U = self.net(z_flat).reshape(-1, self.rank, self.dim)
        inv_sqrt_d, log_d_sum = self._const_diag(z.device)
        result, _ = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, v_flat, self.alpha, need_log_det=False
        )
        return result.reshape(shape)

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        shape = z.shape[:-1]
        z_flat = z.reshape(-1, self.dim)
        U = self.net(z_flat).reshape(-1, self.rank, self.dim)
        inv_sqrt_d, log_d_sum = self._const_diag(z.device)
        _, ld = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, None, self.alpha, need_log_det=True
        )
        ld = ld.reshape(shape)
        return ld.mean() if reduce == "mean" else ld

    def solve_and_log_det(
        self, z: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = z.shape
        z_flat = z.reshape(-1, self.dim)
        v_flat = v.reshape(-1, self.dim)
        U = self.net(z_flat).reshape(-1, self.rank, self.dim)
        inv_sqrt_d, log_d_sum = self._const_diag(z.device)
        result, ld = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, v_flat, self.alpha, need_log_det=True
        )
        return result.reshape(shape), ld.reshape(shape[:-1])


# ══════════════════════════════════════════════════════════════════════════
# 4. Finsler metric: g(z, v) = εI + α U(z, v)ᵀ U(z, v)
# ══════════════════════════════════════════════════════════════════════════
class FinslerMetric(RiemannianMetric):
    """Direction-dependent metric g(z, v) = εI + α U(z, v)ᵀ U(z, v)."""
    def __init__(self, dim: int, rank: int = 64, alpha: float = 0.05, epsilon: float = 0.1):
        super().__init__(dim, epsilon)
        self.rank = int(rank)
        self.alpha = float(alpha)

        self.net = nn.Sequential(
            nn.Linear(dim * 2, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, self.rank * dim),
        )

    def _build_U(self, z: torch.Tensor, v: torch.Tensor):
        z_flat = z.reshape(-1, self.dim)
        v_flat = v.reshape(-1, self.dim)
        zv = torch.cat([z_flat, v_flat], dim=-1)
        U = self.net(zv).reshape(-1, self.rank, self.dim)
        return U, z_flat, v_flat

    def _const_diag(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_sqrt_d = torch.tensor(1.0 / math.sqrt(self.epsilon), device=device, dtype=torch.float32)
        log_d_sum = torch.tensor(self.dim * math.log(self.epsilon), device=device, dtype=torch.float32)
        return inv_sqrt_d, log_d_sum

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        U, _, v_flat = self._build_U(z, v)
        inv_sqrt_d, log_d_sum = self._const_diag(z.device)
        result, _ = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, v_flat, self.alpha, need_log_det=False
        )
        return result.reshape(z.shape)

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        if v is None:
            v = torch.zeros_like(z)
        U, _, _ = self._build_U(z, v)
        inv_sqrt_d, log_d_sum = self._const_diag(z.device)
        _, ld = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, None, self.alpha, need_log_det=True
        )
        ld = ld.reshape(z.shape[:-1])
        return ld.mean() if reduce == "mean" else ld

    def solve_and_log_det(
        self, z: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        U, _, v_flat = self._build_U(z, v)
        inv_sqrt_d, log_d_sum = self._const_diag(z.device)
        result, ld = _cholesky_woodbury(
            U, inv_sqrt_d, log_d_sum, v_flat, self.alpha, need_log_det=True
        )
        return result.reshape(z.shape), ld.reshape(z.shape[:-1])


# ══════════════════════════════════════════════════════════════════════════
# 5. Radial metrics (Schwarzschild & Kerr)
# ══════════════════════════════════════════════════════════════════════════
class RadialMetric(RiemannianMetric):
    """g(z) = a(r) ẑ ẑᵀ + b(r) (I − ẑ ẑᵀ)."""
    def __init__(self, dim: int, epsilon: float = 0.1):
        super().__init__(dim, epsilon)

    def _radial_functions(self, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        r = z.norm(dim=-1, keepdim=True) + 1e-8
        z_hat = z / r
        a, b = self._radial_functions(r)
        zhat_dot_v = torch.sum(z_hat * v, dim=-1, keepdim=True)
        radial = (1.0 / (a + 1e-8)) * z_hat * zhat_dot_v
        tangential = (1.0 / (b + 1e-8)) * (v - z_hat * zhat_dot_v)
        return (radial + tangential).reshape(z.shape)

    def log_det(
        self, z: torch.Tensor, v: Optional[torch.Tensor] = None, reduce: Optional[str] = "mean"
    ) -> torch.Tensor:
        r = z.norm(dim=-1, keepdim=True) + 1e-8
        a, b = self._radial_functions(r)
        ld = (torch.log(a + 1e-8) + (self.dim - 1) * torch.log(b + 1e-8)).squeeze(-1)
        return ld.mean() if reduce == "mean" else ld


class SchwarzschildMetric(RadialMetric):
    """Radial metric with a Gaussian horizon bump at r = r_h."""
    def __init__(
        self,
        dim: int,
        horizon_radius: float = 1.0,
        bump_strength: float = 5.0,
        bump_width: float = 0.5,
        epsilon: float = 0.1,
    ):
        super().__init__(dim, epsilon)
        self.horizon_radius = horizon_radius
        self.bump_strength = bump_strength
        self.bump_width = bump_width

    def _radial_functions(self, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bump = self.bump_strength * torch.exp(-((r - self.horizon_radius) / self.bump_width) ** 2)
        return 1.0 + bump, torch.ones_like(r)


class KerrMetric(RadialMetric):
    """Schwarzschild-inspired radial metric plus a fixed skew-symmetric rotation term."""
    def __init__(
        self,
        dim: int,
        horizon_radius: float = 1.0,
        bump_strength: float = 5.0,
        bump_width: float = 0.5,
        rotation: float = 0.3,
        epsilon: float = 0.1,
    ):
        super().__init__(dim, epsilon)
        self.horizon_radius = horizon_radius
        self.bump_strength = bump_strength
        self.bump_width = bump_width
        self.rotation = rotation
        self._k_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _get_K(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        K = self._k_cache.get(key)
        if K is None:
            idx = torch.arange(self.dim, device=device)
            K = ((idx.unsqueeze(1) < idx.unsqueeze(0)).float() - (idx.unsqueeze(1) > idx.unsqueeze(0)).float()).to(dtype)
            self._k_cache[key] = K
        return K

    def _radial_functions(self, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bump = self.bump_strength * torch.exp(-((r - self.horizon_radius) / self.bump_width) ** 2)
        return 1.0 + bump, torch.ones_like(r)

    def metric_grad(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        r = z.norm(dim=-1, keepdim=True) + 1e-8
        z_hat = z / r
        a, b = self._radial_functions(r)

        zhat_dot_v = torch.sum(z_hat * v, dim=-1, keepdim=True)
        radial = (1.0 / (a + 1e-8)) * z_hat * zhat_dot_v
        tangential = (1.0 / (b + 1e-8)) * (v - z_hat * zhat_dot_v)
        result = radial + tangential

        rot_strength = self.rotation * torch.exp(-((r - self.horizon_radius) / self.bump_width) ** 2)
        K = self._get_K(z_hat.device, z_hat.dtype)
        Kz_hat = F.linear(z_hat, K)
        rot_term = rot_strength * Kz_hat
        rot_term = rot_term - z_hat * torch.sum(rot_term * z_hat, dim=-1, keepdim=True)
        return (result + rot_term).reshape(z.shape)


def build_metric(
    metric_type: str,
    dim: int,
    metric_rank: int = 64,
    metric_alpha: float = 0.05,
    epsilon: float = 0.1,
    log_scale_bound: float = 2.0,
    metric_hidden_dim: Optional[int] = None,
    **metric_kwargs,
) -> Optional[RiemannianMetric]:
    """Factory constructing a pluggable metric by name."""
    if metric_type == "none":
        return None
    if metric_type == "euclidean":
        return EuclideanMetric(dim, epsilon=1.0)
    if metric_type == "diagonal":
        return DiagonalMetric(
            dim, hidden_dim=metric_hidden_dim, log_scale_bound=log_scale_bound, epsilon=1.0
        )
    if metric_type == "diag_low_rank":
        return DiagLowRankMetric(
            dim,
            rank=metric_rank,
            alpha=metric_alpha,
            hidden_dim=metric_hidden_dim,
            log_scale_bound=log_scale_bound,
            epsilon=1.0,
        )
    if metric_type == "learned":
        return LearnedMetric(dim, rank=metric_rank, alpha=metric_alpha, epsilon=epsilon)
    if metric_type == "finsler":
        return FinslerMetric(dim, rank=metric_rank, alpha=metric_alpha, epsilon=epsilon)
    if metric_type == "schwarzschild":
        radial_keys = ("horizon_radius", "bump_strength", "bump_width")
        kw = {k: metric_kwargs[k] for k in radial_keys if k in metric_kwargs}
        return SchwarzschildMetric(dim, epsilon=epsilon, **kw)
    if metric_type == "kerr":
        kerr_keys = ("horizon_radius", "bump_strength", "bump_width", "rotation")
        kw = {k: metric_kwargs[k] for k in kerr_keys if k in metric_kwargs}
        return KerrMetric(dim, epsilon=epsilon, **kw)
    raise ValueError(f"Unknown metric_type: {metric_type}")


# ══════════════════════════════════════════════════════════════════════════
# Riemannian ODE cell
# ══════════════════════════════════════════════════════════════════════════
class RiemannianODECell(nn.Module):
    """
    Evolves each token state independently under:
        dz/dt = g⁻¹(z) · f_θ(z)

    Strictly token-wise (no cross-token mixing), preserving causal masking.
    The final layer of f_θ is zero-initialized so the ODE starts as identity.
    """
    def __init__(
        self,
        dim: int,
        metric: RiemannianMetric,
        hidden_mult: int = 2,
        integrator: str = "rk4",
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.metric = metric
        if integrator not in ("rk4", "euler"):
            raise ValueError(f"Unknown integrator: {integrator}")
        self.integrator = integrator
        self.use_checkpoint = bool(use_checkpoint)
        self.f = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * hidden_mult),
            nn.SiLU(),
            nn.Linear(dim * hidden_mult, dim * hidden_mult),
            nn.SiLU(),
            nn.Linear(dim * hidden_mult, dim),
        )
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def _rhs(self, z: torch.Tensor) -> torch.Tensor:
        v = self.f(z)
        return self.metric.metric_grad(z, v)

    def _euler_step(self, z: torch.Tensor, dt: float) -> torch.Tensor:
        return z + dt * self._rhs(z)

    def _rk4_step(self, z: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self._rhs(z)
        k2 = self._rhs(z + 0.5 * dt * k1)
        k3 = self._rhs(z + 0.5 * dt * k2)
        k4 = self._rhs(z + dt * k3)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def integrate(
        self,
        z0: torch.Tensor,
        n_steps: int,
        dt: float = 0.1,
        return_token_stats: bool = False,
    ):
        """
        Integrate dz/dt = g⁻¹(z) · f(z) from z0 for n_steps with step dt.

        Returns:
            z_final      : (B, T, d)
            f_final      : (B, T, d)
            f0_norm      : scalar mean ||f(z0)||
            displacement : scalar mean ||z_T - z_0||
            linearity    : float mean displacement / path_length
            token_stats  : dict of (B, T) float32 tensors if return_token_stats else None
        """
        z = z0
        with torch.no_grad():
            f0_norm_tok = self.f(z0).float().norm(dim=-1)
            if return_token_stats:
                path_tok = torch.zeros(z0.shape[:-1], device=z0.device, dtype=torch.float32)
            else:
                total_path = torch.zeros((), device=z0.device, dtype=torch.float32)
            z_prev = z0

        def _step_fn(z_in: torch.Tensor) -> torch.Tensor:
            if self.integrator == "rk4":
                return self._rk4_step(z_in, dt)
            return self._euler_step(z_in, dt)

        do_ckpt = self.use_checkpoint and self.training and z.requires_grad
        for _ in range(n_steps):
            if do_ckpt:
                z = grad_checkpoint(_step_fn, z, use_reentrant=False)
            else:
                z = _step_fn(z)
            with torch.no_grad():
                step_norm = (z - z_prev).float().norm(dim=-1)
                if return_token_stats:
                    path_tok = path_tok + step_norm
                else:
                    total_path = total_path + step_norm.mean()
                z_prev = z

        f_final = self.f(z)

        with torch.no_grad():
            disp_tok = (z - z0).float().norm(dim=-1)
            displacement = disp_tok.mean()
            if return_token_stats:
                f_fin_norm_tok = f_final.float().norm(dim=-1)
                lin_tok = disp_tok / (path_tok + 1e-8)
                detour_tok = (path_tok / (disp_tok + 1e-8)) - 1.0
                f_decay_tok = f_fin_norm_tok / (f0_norm_tok + 1e-8)
                linearity = lin_tok.mean().item()
                token_stats: Optional[Dict[str, torch.Tensor]] = {
                    "displacement": disp_tok,
                    "path_length": path_tok,
                    "linearity": lin_tok,
                    "detour_tax": detour_tok,
                    "f0_norm": f0_norm_tok,
                    "f_final_norm": f_fin_norm_tok,
                    "f_decay": f_decay_tok,
                }
            else:
                linearity = (displacement / (total_path + 1e-8)).item()
                token_stats = None

        return z, f_final, f0_norm_tok.mean(), displacement, linearity, token_stats


# ══════════════════════════════════════════════════════════════════════════
# Causal Transformer Backbones
# ══════════════════════════════════════════════════════════════════════════
class _CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True)
        y = y.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.resid_drop(self.proj(y))


class _CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        hidden = d_model * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class CausalTransformerBackbone(nn.Module):
    """Fast pre-norm strictly causal Transformer using Flash/SDPA kernels."""
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_len: int = 256,
        dropout: float = 0.1,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_CausalTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        if T > self.pos.num_embeddings:
            raise ValueError(f"Sequence length {T} exceeds max_len {self.pos.num_embeddings}")
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.drop(self.embed(x) + self.pos(pos))
        for block in self.blocks:
            h = block(h)
        return self.norm(h)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with _autocast_disabled(x.device):
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            out = xf * rms * self.weight.float()
        return out.to(x.dtype)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotary Position Embeddings (dynamic, no persistent=False buffer)."""
    T = q.shape[2]
    hd = q.shape[3]
    half = hd // 2
    with _autocast_disabled(q.device):
        inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=q.device, dtype=torch.float32) / hd))
        pos = torch.arange(T, device=q.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]

        def _rot(t: torch.Tensor) -> torch.Tensor:
            tf = t.float()
            t1, t2 = tf[..., :half], tf[..., half:]
            out = torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
            return out.to(t.dtype)

        return _rot(q), _rot(k)


class _ModernCausalSelfAttention(nn.Module):
    """Causal self-attention with per-head QK-Norm and RoPE."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, rope_theta: float = 10000.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        self.dropout = dropout
        self.rope_theta = float(rope_theta)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _apply_rope(q, k, theta=self.rope_theta)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True)
        y = y.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.resid_drop(self.proj(y))


class _SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        # Param-matched to 4*d GELU FFN: ~ (8/3)*d rounded to multiple of 64
        hidden = int(math.ceil((8.0 * d_model / 3.0) / 64.0) * 64)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class _ModernTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = _RMSNorm(d_model)
        self.attn = _ModernCausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = _RMSNorm(d_model)
        self.ffn = _SwiGLUFFN(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ModernCausalTransformerBackbone(nn.Module):
    """
    Modern pre-norm causal Transformer: RoPE + QK-Norm + RMSNorm + SwiGLU,
    initialized with std=0.02 (GPT/Llama standard). Supports optional mid-stack
    split for placing a Riemannian ODE between attention layers.
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        mid_split: Optional[int] = None,
    ):
        super().__init__()
        self.max_len = int(max_len)
        self.mid_split = mid_split
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_ModernTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.mid_norm = _RMSNorm(d_model) if mid_split is not None else None
        self.norm = _RMSNorm(d_model)
        self.apply(self._init_weights)
        if pad_token_id is not None and 0 <= pad_token_id < vocab_size:
            with torch.no_grad():
                self.embed.weight[pad_token_id].zero_()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_prefix(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.embed(x))
        end = len(self.blocks) if self.mid_split is None else self.mid_split
        for block in self.blocks[:end]:
            h = block(h)
        if self.mid_norm is not None:
            return self.mid_norm(h)
        return self.norm(h)

    def forward_suffix(self, h: torch.Tensor) -> torch.Tensor:
        if self.mid_split is None:
            return h
        for block in self.blocks[self.mid_split:]:
            h = block(h)
        return self.norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_prefix(x)
        return self.forward_suffix(h)


class TransformerEncoder(nn.Module):
    """Legacy causal Transformer encoder kept for loading old v2 checkpoints."""
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, max_len: int = 192, dropout: float = 0.1, pad_token_id: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.embed(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.encoder(h, mask=mask, is_causal=True)
        return self.norm(h)


# ══════════════════════════════════════════════════════════════════════════
# Full model
# ══════════════════════════════════════════════════════════════════════════
class RiemannianODEModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 4,
        max_len: int = 256,
        dropout: float = 0.1,
        backbone: str = "sdpa",
        metric_type: str = "diag_low_rank",
        metric_rank: int = 64,
        metric_alpha: float = 0.05,
        metric_hidden_dim: Optional[int] = None,
        epsilon: float = 0.1,
        log_scale_bound: float = 2.0,
        integrator: str = "rk4",
        ode_hidden_mult: int = 2,
        ode_checkpoint: bool = False,
        ode_position: str = "end",
        post_ode_norm: bool = False,
        scale_logits: bool = True,
        dt: float = 0.1,
        ode_steps_min: Optional[int] = None,
        ode_steps_max: Optional[int] = None,
        detach_log_det: bool = True,
        pad_token_id: int = 0,
        eos_token_id: int = 2,
        **metric_kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.metric_type = metric_type
        self.backbone_name = backbone
        self.ode_position = ode_position
        self.scale_logits = bool(scale_logits)
        self.dt = float(dt)
        self.ode_steps_min = ode_steps_min
        self.ode_steps_max = ode_steps_max
        self.detach_log_det = bool(detach_log_det)
        self.pad_token_id = int(pad_token_id)
        self.eos_token_id = int(eos_token_id)

        if ode_position not in ("end", "mid"):
            raise ValueError(f"Unknown ode_position: {ode_position}")
        use_mid = (ode_position == "mid") and (metric_type != "none") and (n_layers >= 2)
        mid_split = (n_layers // 2) if use_mid else None

        if backbone == "sdpa":
            self.encoder = CausalTransformerBackbone(
                vocab_size, d_model, n_heads, n_layers,
                max_len=max_len, dropout=dropout, pad_token_id=pad_token_id,
            )
        elif backbone == "modern":
            self.encoder = ModernCausalTransformerBackbone(
                vocab_size, d_model, n_heads, n_layers,
                max_len=max_len, dropout=dropout, pad_token_id=pad_token_id,
                mid_split=mid_split,
            )
        elif backbone == "legacy":
            self.encoder = TransformerEncoder(
                vocab_size, d_model, n_heads, n_layers,
                max_len=max_len, dropout=dropout, pad_token_id=pad_token_id,
            )
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.use_mid_ode = use_mid and (backbone == "modern")
        self.metric = build_metric(
            metric_type=metric_type,
            dim=d_model,
            metric_rank=metric_rank,
            metric_alpha=metric_alpha,
            epsilon=epsilon,
            log_scale_bound=log_scale_bound,
            metric_hidden_dim=metric_hidden_dim,
            **metric_kwargs,
        )

        if self.metric is not None:
            self.ode: Optional[RiemannianODECell] = RiemannianODECell(
                d_model,
                self.metric,
                hidden_mult=ode_hidden_mult,
                integrator=integrator,
                use_checkpoint=ode_checkpoint,
            )
        else:
            self.ode = None

        # Post-ODE normalization prevents ||z_T|| drift when logits are unscaled.
        if post_ode_norm and self.ode is not None and not self.use_mid_ode:
            self.post_norm: Optional[nn.Module] = _RMSNorm(d_model) if backbone == "modern" else nn.LayerNorm(d_model)
        else:
            self.post_norm = None

        # Tied embedding <-> output projection
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.out_proj.weight = self.encoder.embed.weight

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.out_proj(h)
        if self.scale_logits:
            logits = logits / math.sqrt(self.d_model)
        return logits

    def _resolve_n_steps(self, n_steps: int) -> int:
        if self.training and self.ode_steps_min is not None and self.ode_steps_max is not None:
            return int(torch.randint(self.ode_steps_min, self.ode_steps_max + 1, (1,)).item())
        return int(n_steps)

    def forward_logits(
        self,
        x: torch.Tensor,
        n_steps: int = 6,
        dt: Optional[float] = None,
        return_telemetry: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Compute causal vocabulary logits and optional per-token geometry telemetry."""
        if self.ode is None or self.metric is None:
            h = self.encoder(x)
            return self._project_logits(h), None

        steps = self._resolve_n_steps(n_steps)
        step_dt = self.dt if dt is None else float(dt)

        if self.use_mid_ode:
            z0 = self.encoder.forward_prefix(x)
            z_final, f_final, _, _, _, token_stats = self.ode.integrate(
                z0, steps, dt=step_dt, return_token_stats=return_telemetry
            )
            h_out = self.encoder.forward_suffix(z_final)
        else:
            z0 = self.encoder(x)
            z_final, f_final, _, _, _, token_stats = self.ode.integrate(
                z0, steps, dt=step_dt, return_token_stats=return_telemetry
            )
            h_out = self.post_norm(z_final) if self.post_norm is not None else z_final

        logits = self._project_logits(h_out)

        if not return_telemetry:
            return logits, None

        with torch.no_grad():
            ld_tok = self.metric.log_det(z_final, f_final, reduce=None)
        assert token_stats is not None
        token_stats["log_det_g"] = ld_tok
        token_stats["n_steps"] = torch.tensor(steps, device=x.device)
        return logits, token_stats

    def compute_losses(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        n_steps: int = 6,
        dt: Optional[float] = None,
        need_z_loss: bool = False,
    ):
        """Returns (final_loss, field_loss, metric_loss, z_loss, diag)."""
        B, T = x.shape

        if self.ode is None or self.metric is None:
            h = self.encoder(x)
            logits = self._project_logits(h)
            final_loss = F.cross_entropy(
                logits.reshape(B * T, self.vocab_size),
                targets.reshape(B * T),
                ignore_index=self.pad_token_id,
            )
            zero = logits.new_zeros((), dtype=torch.float32)
            z_loss = (
                torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
                if need_z_loss else zero
            )
            diag = {
                "traj_norm": 0.0,
                "f_decay": 0.0,
                "log_det": 0.0,
                "linearity": 1.0,
                "detour_tax": 0.0,
            }
            return final_loss, zero, zero, z_loss, diag

        steps = self._resolve_n_steps(n_steps)
        step_dt = self.dt if dt is None else float(dt)

        if self.use_mid_ode:
            z0 = self.encoder.forward_prefix(x)
            z_final, f_final, f0_norm, displacement, linearity, _ = self.ode.integrate(
                z0, steps, dt=step_dt, return_token_stats=False
            )
            h_out = self.encoder.forward_suffix(z_final)
        else:
            z0 = self.encoder(x)
            z_final, f_final, f0_norm, displacement, linearity, _ = self.ode.integrate(
                z0, steps, dt=step_dt, return_token_stats=False
            )
            h_out = self.post_norm(z_final) if self.post_norm is not None else z_final

        logits = self._project_logits(h_out)
        final_loss = F.cross_entropy(
            logits.reshape(B * T, self.vocab_size),
            targets.reshape(B * T),
            ignore_index=self.pad_token_id,
        )
        z_loss = (
            torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
            if need_z_loss else logits.new_zeros((), dtype=torch.float32)
        )

        # Penalty 1: vector field at z_final should settle into a basin.
        field_loss = f_final.float().pow(2).sum(-1).mean()

        # Penalty 2: volume preservation (log det g)^2.
        z_ld = z_final.detach() if self.detach_log_det else z_final
        f_ld = f_final.detach() if self.detach_log_det else f_final
        log_det_per = self.metric.log_det(z_ld, f_ld, reduce=None)
        metric_loss = log_det_per.pow(2).mean()

        with torch.no_grad():
            traj_norm = displacement.item()
            f_fin_norm = f_final.float().norm(dim=-1).mean().item()
            f_decay = f_fin_norm / (f0_norm.item() + 1e-8)
            log_det_v = log_det_per.mean().item()
            detour_tax = (1.0 / max(linearity, 1e-8)) - 1.0

        diag = {
            "traj_norm": traj_norm,
            "f_decay": f_decay,
            "log_det": log_det_v,
            "linearity": linearity,
            "detour_tax": detour_tax,
        }
        return final_loss, field_loss, metric_loss, z_loss, diag

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        n_steps: int = 6,
        dt: Optional[float] = None,
    ):
        """
        Returns:
            final_loss  : scalar cross-entropy at z_final
            field_loss  : scalar mean ||f(z_final)||²  (0 for plain Transformer)
            metric_loss : scalar mean (log det g)²     (0 for plain/Euclidean)
            diag        : dict   traj_norm, f_decay, log_det, linearity, detour_tax
        """
        final_loss, field_loss, metric_loss, _, diag = self.compute_losses(
            x, targets, n_steps=n_steps, dt=dt, need_z_loss=False
        )
        return final_loss, field_loss, metric_loss, diag

    # ── Generation ───────────────────────────────────────────────────────────
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new: int = 80,
        n_steps: int = 8,
        temperature: float = 0.9,
        top_p: float = 0.92,
        rep_penalty: float = 1.3,
        rep_window: int = 16,
        eos_token_id: Optional[int] = None,
    ):
        """Nucleus sampling + repetition penalty."""
        was_training = self.training
        self.eval()
        eos = self.eos_token_id if eos_token_id is None else eos_token_id
        ids = prompt_ids.tolist()
        device = next(self.parameters()).device

        with torch.no_grad():
            for _ in range(max_new):
                ctx = torch.tensor(
                    ids[-self.max_len:], device=device, dtype=torch.long
                ).unsqueeze(0)
                logits, _ = self.forward_logits(ctx, n_steps=n_steps, return_telemetry=False)
                logits = logits[:, -1, :].squeeze(0).float()

                for tok in set(ids[-rep_window:]):
                    logits[tok] = logits[tok] / rep_penalty if logits[tok] > 0 else logits[tok] * rep_penalty

                logits = logits / temperature
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(sorted_probs, dim=-1)
                sorted_logits[cumprobs - sorted_probs > top_p] = -float("inf")
                logits = torch.full_like(logits, -float("inf"))
                logits[sorted_idx] = sorted_logits

                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).item()
                ids.append(next_id)
                if next_id == eos:
                    break

        if was_training:
            self.train()
        return ids

    def generate_beam(
        self,
        prompt_ids: torch.Tensor,
        max_new: int = 60,
        n_steps: int = 8,
        beam_width: int = 4,
        rep_penalty: float = 1.3,
        rep_window: int = 12,
        eos_token_id: Optional[int] = None,
    ):
        """Beam search with repetition penalty."""
        was_training = self.training
        self.eval()
        eos = self.eos_token_id if eos_token_id is None else eos_token_id
        beams = [(prompt_ids.tolist(), 0.0)]
        device = next(self.parameters()).device

        with torch.no_grad():
            for _ in range(max_new):
                candidates = []
                for ids, score in beams:
                    ctx = torch.tensor(
                        ids[-self.max_len:], device=device, dtype=torch.long
                    ).unsqueeze(0)
                    logits, _ = self.forward_logits(ctx, n_steps=n_steps, return_telemetry=False)
                    logits = logits[:, -1, :].squeeze(0).float()

                    for tok in set(ids[-rep_window:]):
                        logits[tok] = logits[tok] / rep_penalty if logits[tok] > 0 else logits[tok] * rep_penalty

                    log_probs = F.log_softmax(logits, dim=-1)
                    top_lp, top_ids = log_probs.topk(beam_width)
                    for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                        candidates.append((ids + [tid], score + lp))

                beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]
                if all(b[0][-1] == eos for b in beams):
                    break

        if was_training:
            self.train()
        return beams[0][0]
