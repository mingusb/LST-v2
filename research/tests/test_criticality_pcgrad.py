"""Tests for Symmetric Eigvalsh SVD Bypass, O(1) Adjoint PCGrad, and Non-Divergent Metrics."""

import math
import torch
import pytest

from lrt.config import LRTConfig, TransformerConfig, RecirculationConfig, GeneRecConfig
from lrt.model import LiquidRecirculatingTransformer
from lrt.criticality import (
    symmetric_singular_spectrum,
    SymmetricCriticalityMetrics,
    PCGradAdjointOptimizer,
    CriticalityEngine,
)


def test_symmetric_eigvalsh_bypass_matches_svdvals_and_survives_rank_deficiency():
    torch.manual_seed(0)
    J = torch.randn(32, 32, requires_grad=True)
    sigma_sym, log_sigma_sym, _ = symmetric_singular_spectrum(J, eps=1e-10)
    sigma_svd = torch.linalg.svdvals(J)
    assert torch.allclose(sigma_sym, sigma_svd, atol=1e-4)

    # Rank-deficient matrix with duplicate singular values (classic svdvals NaN failure case!)
    u = torch.randn(16, 4)
    J_deg = (u @ u.T).clone().detach().requires_grad_(True)
    sigma_deg, log_deg, _ = symmetric_singular_spectrum(J_deg, eps=1e-5)
    loss = (log_deg ** 2).sum()
    loss.backward()
    assert torch.isfinite(J_deg.grad).all()


def test_pcgrad_adjoint_matches_direct_autograd_for_single_loss():
    torch.manual_seed(3)
    w = torch.randn(16, 16, requires_grad=True)
    x = torch.randn(16, 16)
    b_direct = w @ x
    loss_direct = (b_direct ** 2).sum()
    grad_direct = torch.autograd.grad(loss_direct, w)[0]

    w2 = w.detach().clone().requires_grad_(True)
    b_adj = w2 @ x
    pcgrad = PCGradAdjointOptimizer()
    _, loss_adj = pcgrad.step_backward(
        [b_adj],
        lambda bl: (torch.zeros(1), [(bl ** 2).sum()]),
        weight=1.0,
    )
    assert torch.allclose(w2.grad, grad_direct, atol=1e-5)
    assert abs(loss_adj.item() - loss_direct.item()) < 1e-5


def test_pcgrad_resolves_conflicting_gradients():
    pcgrad = PCGradAdjointOptimizer()
    g1 = torch.tensor([1.0, 1.0])
    g2 = torch.tensor([-1.0, 0.5])  # dot = -0.5 < 0
    merged = pcgrad.project_and_merge([g1, g2])
    # After conflict removal, merged gradient must have non-negative inner product with both
    assert torch.dot(merged, g1).item() >= -1e-5
    assert torch.dot(merged, g2).item() >= -1e-5


def test_criticality_metrics_finite_on_zero_velocity_states():
    """Verify fixed Koopman-Fisher Velocity and Ricci Complexity do NOT blow up when states freeze."""
    calc = SymmetricCriticalityMetrics(d_model=32, eps=1e-5)
    J = torch.eye(32)
    a = torch.ones(16) / 16.0
    h = torch.randn(32) * 2.0
    h_identical = h.clone()  # zero change -> old metric blew up to 1/sqrt(eps) = 1000+!
    h_var = torch.ones(32) * 4.0

    ms = calc.compute(J, J, a, h, h_identical, h_var)
    assert ms.shape == (50,)
    assert torch.isfinite(ms).all()
    assert ms[9].item() < 0.05  # velocity goes cleanly toward 0 instead of exploding!
    assert 0.0 <= ms[4].item() <= 2.0  # Fisher-Shannon stays bounded!


def test_criticality_engine_end_to_end_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = LRTConfig(
        transformer=TransformerConfig(
            mode="continuous", input_dim=16, n_fourier_features=16,
            d_model=32, n_heads=4, d_mlp=64, n_layers=4,
        ),
        recirculation=RecirculationConfig(enabled=True, source_layer=2, dest_layer=1),
        generec=GeneRecConfig(enabled=True),
    )
    model = LiquidRecirculatingTransformer(cfg).to(device)
    engine = CriticalityEngine(d_model=32)
    x = torch.randn(1, 10, 16, device=device)

    ms, loss_val = engine.backward_pcgrad_criticality(model, x, weight=1.0)
    assert ms.shape == (50,)
    assert torch.isfinite(ms).all()
    assert math.isfinite(loss_val)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
