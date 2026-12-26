"""
Deep-to-Shallow Temporal Recirculation (Mozer et al., 2026, arXiv:2608.17981v3).

Unrolls recurrence in both depth and step by leaking normalized representations from a deep
source layer s (at step t-1) down to a shallow destination layer d < s (at step t):
    z_{t+1, t, d} = beta * z_{t, t, d} + alpha * f(z_{t, t, s} | z_{t, t, d})
Supports:
- adaptive_vector: token-conditional 2-layer GELU MLP outputting vector (alpha_t, beta_t) (Sec 4.6, Fig D.3)
- slerp: geodesic spherical interpolation preserving residual norm identically (Table B.4 Row 8)
- norm_match: non-convex magnitude-ratio update d + alpha * rho * s (Eq. 1-2 & Table B.4 Row 3)
- orthogonal: novelty-only orthogonal projection s_perp = s - proj_d(s) (Table B.4 Row 6)
"""

from typing import Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RecirculationConfig


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class RecirculationGate(nn.Module):
    """Adaptive conditional and geometric recirculation coupler."""

    def __init__(self, d_model: int, cfg: RecirculationConfig, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.cfg = cfg
        self.eps = eps
        self.regulator = None

        if cfg.mode == "adaptive_vector":
            self.ln_in = nn.LayerNorm(2 * d_model)
            self.mlp = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 2 * d_model),
            )
            # Initialize output biases to match init_alpha and init_beta (App. D.5)
            with torch.no_grad():
                nn.init.zeros_(self.mlp[-1].weight)
                bias = self.mlp[-1].bias
                bias[:d_model].fill_(_logit(cfg.init_alpha))
                bias[d_model:].fill_(_logit(cfg.init_beta))
        else:
            # Learnable scalar logits for non-MLP geometric modes
            self.alpha_logit = nn.Parameter(torch.tensor(_logit(cfg.init_alpha)))
            self.beta_logit = nn.Parameter(torch.tensor(_logit(cfg.init_beta)))

    def _norm_ratio_rescale(
        self, source: torch.Tensor, dest: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_norm = torch.linalg.vector_norm(dest, dim=-1, keepdim=True)
        s_norm = torch.linalg.vector_norm(source, dim=-1, keepdim=True)
        rho = d_norm / (s_norm + self.eps)
        return source * rho, d_norm

    def forward(
        self,
        dest: torch.Tensor,
        source_prev: torch.Tensor,
        step_idx: int | torch.Tensor = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Mix delayed deep source activation `source_prev` into shallow `dest`.
        Shapes: dest, source_prev: [B, D] or [B, T, D].
        Returns: (mixed_dest, mean_effective_alpha_tensor)
        """
        ramp = 1.0
        if self.cfg.ramp_steps > 0:
            if torch.is_tensor(step_idx):
                ramp = ((step_idx + 1) / self.cfg.ramp_steps).clamp_max(1).to(dest)
            else:
                ramp = min((step_idx + 1) / self.cfg.ramp_steps, 1.0)
        s_scaled, d_norm = self._norm_ratio_rescale(source_prev, dest)

        if self.cfg.mode == "adaptive_vector":
            feat = self.ln_in(torch.cat([source_prev, dest], dim=-1))
            alpha_raw, beta_raw = self.mlp(feat).chunk(2, dim=-1)
            alpha = torch.clamp(torch.sigmoid(alpha_raw), max=self.cfg.max_alpha) * ramp
            if self.regulator is not None:
                alpha = self.regulator.distribute(alpha)
            beta = torch.sigmoid(beta_raw)
            mixed = beta * dest + alpha * s_scaled
            if self.cfg.norm_preserve:
                m_norm = torch.linalg.vector_norm(mixed, dim=-1, keepdim=True)
                mixed = mixed * (d_norm / (m_norm + self.eps))
            if self.regulator is not None:
                mixed = self.regulator(dest, mixed)
            return mixed, alpha.mean()

        alpha = torch.clamp(torch.sigmoid(self.alpha_logit), max=self.cfg.max_alpha) * ramp
        beta = torch.sigmoid(self.beta_logit)

        if self.cfg.mode == "norm_match":
            mixed = dest + alpha * s_scaled
            if self.cfg.norm_preserve:
                m_norm = torch.linalg.vector_norm(mixed, dim=-1, keepdim=True)
                mixed = mixed * (d_norm / (m_norm + self.eps))
            return mixed, alpha

        if self.cfg.mode == "orthogonal":
            # Table B.4 Row 6: s_perp = s - (s^T d / d^T d) d, scaled by magnitude ratio
            dot = (source_prev * dest).sum(dim=-1, keepdim=True)
            d_sq = (dest * dest).sum(dim=-1, keepdim=True) + self.eps
            s_perp = source_prev - (dot / d_sq) * dest
            s_norm = torch.linalg.vector_norm(source_prev, dim=-1, keepdim=True)
            rho = d_norm / (s_norm + self.eps)
            mixed = dest + alpha * rho * s_perp
            if self.cfg.norm_preserve:
                m_norm = torch.linalg.vector_norm(mixed, dim=-1, keepdim=True)
                mixed = mixed * (d_norm / (m_norm + self.eps))
            return mixed, alpha

        if self.cfg.mode == "slerp":
            # Table B.4 Row 8: geodesic rotation on the hypersphere
            d_unit = dest / (d_norm + self.eps)
            s_norm = torch.linalg.vector_norm(source_prev, dim=-1, keepdim=True)
            s_unit = source_prev / (s_norm + self.eps)
            cos_theta = torch.clamp((d_unit * s_unit).sum(dim=-1, keepdim=True), -1.0 + 1e-5, 1.0 - 1e-5)
            theta = torch.acos(cos_theta)
            sin_theta = torch.sin(theta)
            small = theta < 1e-3
            safe_sin = torch.where(small, torch.ones_like(sin_theta), sin_theta)
            w_d = torch.where(small, 1.0 - alpha, torch.sin((1.0 - alpha) * theta) / safe_sin)
            w_s = torch.where(small, alpha, torch.sin(alpha * theta) / safe_sin)
            mixed = d_norm * (w_d * d_unit + w_s * s_unit)
            return mixed, alpha

        raise ValueError(f"Unknown recirculation mode: {self.cfg.mode}")
