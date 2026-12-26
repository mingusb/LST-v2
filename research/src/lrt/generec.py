"""
GeneRec Bidirectional Predictive Settling & Temporal-Derivative Learning (O'Reilly, 1996).

Reference: https://compcogneuro.org/generec
Implements:
1. Reciprocal top-down outcome projection (attenuated by topdown_gain < 1 to prevent
   excessive attractor hallucination, per GeneRec / Leabra principles).
2. Minus-phase (expectation) vs. Plus-phase (outcome-clamped bidirectional settling)
   producing temporal-derivative hidden activation differences (y^+ - y^-).
3. Contrastive activation-alignment loss (backprop-to-activations) + weight-symmetry
   monitoring + Midpoint CHL diagnostic alignment.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeneRecConfig


class GeneRecCoupler(nn.Module):
    """
    Couples the Transformer's deep source layer s and output space via bidirectional
    top-down feedback for minus/plus phase settling during training.
    """

    def __init__(self, out_dim: int, d_model: int, cfg: GeneRecConfig, eps: float = 1e-6):
        super().__init__()
        self.out_dim = out_dim
        self.d_model = d_model
        self.cfg = cfg
        self.eps = eps

        # Reciprocal top-down feedback from output prediction error / outcome into deep source layer s
        self.topdown_proj = nn.Linear(out_dim, d_model, bias=False)
        self.td_norm = nn.LayerNorm(d_model)

    def init_symmetric_to(self, bottom_up_weight: torch.Tensor) -> None:
        """Initialize top-down weights near transpose of bottom-up readout (O'Reilly 1996)."""
        # bottom_up_weight: [out_dim, d_model] -> topdown_proj.weight: [d_model, out_dim]
        with torch.no_grad():
            if bottom_up_weight.shape == (self.out_dim, self.d_model):
                self.topdown_proj.weight.copy_(bottom_up_weight.t() * 0.5)

    def clamp_plus_source(
        self,
        h_s_minus: torch.Tensor,
        outcome_delta: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute plus-phase source activation h_s^+ by injecting attenuated top-down
        outcome signal into the minus-phase deep representation while preserving norm.
        """
        td_signal = self.td_norm(self.topdown_proj(outcome_delta))
        s_norm = torch.linalg.vector_norm(h_s_minus, dim=-1, keepdim=True)
        td_norm = torch.linalg.vector_norm(td_signal, dim=-1, keepdim=True)
        td_matched = td_signal * (s_norm / (td_norm + self.eps))

        gamma = self.cfg.topdown_gain
        if self.out_dim == 1:
            # A unit-normalized scalar error only carries its sign. Keep its
            # magnitude as well, with zero feedback for an accurate prediction.
            gamma = gamma * torch.tanh(outcome_delta.abs())
        h_s_plus = h_s_minus + gamma * td_matched
        p_norm = torch.linalg.vector_norm(h_s_plus, dim=-1, keepdim=True)
        return h_s_plus * (s_norm / p_norm.clamp_min(self.eps))

    def compute_losses_and_diagnostics(
        self,
        h_d_minus: torch.Tensor,
        h_s_minus: torch.Tensor,
        h_d_plus: torch.Tensor,
        h_s_plus: torch.Tensor,
        bottom_up_weight: Optional[torch.Tensor] = None,
        diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute GeneRec temporal-derivative alignment loss and diagnostics:
        - Activation difference loss (delta_j ~ y^+ - y^-) pulling minus-phase toward
          outcome-settled plus-phase activations (stop-grad on plus target or symmetric pull).
        - Weight symmetry cosine between W_td and W_bu^T.
        - Midpoint CHL Hebbian alignment norm.
        """
        # Minus phase learns to anticipate settled plus-phase attractor states
        loss_d = F.mse_loss(h_d_minus, h_d_plus.detach())
        loss_s = F.mse_loss(h_s_minus, h_s_plus.detach())
        loss_align = self.cfg.alignment_weight * 0.5 * (loss_d + loss_s)

        sym_cos = 0.0
        loss_sym = h_d_minus.new_zeros(())
        if bottom_up_weight is not None and bottom_up_weight.shape == (self.out_dim, self.d_model):
            w_td = self.topdown_proj.weight.flatten()
            w_bu_t = bottom_up_weight.t().detach().flatten()
            cos = F.cosine_similarity(w_td.unsqueeze(0), w_bu_t.unsqueeze(0)).squeeze(0)
            if diagnostics:
                sym_cos = float(cos.detach().item())
            if self.cfg.symmetry_weight > 0.0:
                loss_sym = self.cfg.symmetry_weight * (1.0 - cos)

        total_loss = loss_align + loss_sym
        if not diagnostics:
            return total_loss, {}

        with torch.no_grad():
            delta_d = (h_d_plus - h_d_minus).pow(2).mean().sqrt().item()
            delta_s = (h_s_plus - h_s_minus).pow(2).mean().sqrt().item()
            # Midpoint rule magnitude (Eq. 2 of GeneRec: 0.5 * (x^- + x^+) * (y^+ - y^-))
            x_mid = 0.5 * (h_d_minus + h_d_plus)
            y_diff = h_s_plus - h_s_minus
            chl_norm = (x_mid.pow(2).mean().sqrt() * y_diff.pow(2).mean().sqrt()).item()

        diag = {
            "generec_align_loss": float(loss_align.detach().item()),
            "generec_delta_d": delta_d,
            "generec_delta_s": delta_s,
            "generec_sym_cos": sym_cos,
            "generec_midpoint_mag": chl_norm,
        }
        return total_loss, diag
