"""Tests for Mozer Recirculation geometry and O'Reilly GeneRec homeostasis & settling."""

import math
import torch
import pytest

from lrt.config import LRTConfig, TransformerConfig, RecirculationConfig, GeneRecConfig
from lrt.recirculation import RecirculationGate
from lrt.layers import PooledDivisiveInhibition
from lrt.model import LiquidRecirculatingTransformer


@pytest.mark.parametrize("mode", ["adaptive_vector", "slerp", "norm_match", "orthogonal"])
def test_recirculation_norm_preservation_and_gain_bounds(mode: str):
    cfg = RecirculationConfig(
        enabled=True, mode=mode, init_alpha=0.12, init_beta=0.88,
        max_alpha=0.35, ramp_steps=8, norm_preserve=True,
    )
    gate = RecirculationGate(d_model=64, cfg=cfg)
    dest = torch.randn(4, 64) * 3.0
    src_prev = torch.randn(4, 64) * 15.0  # different magnitude

    mixed, alpha = gate(dest, src_prev, step_idx=20)
    d_norm = torch.linalg.vector_norm(dest, dim=-1)
    m_norm = torch.linalg.vector_norm(mixed, dim=-1)
    assert torch.allclose(d_norm, m_norm, atol=1e-4), f"Norm drift in mode {mode}"
    assert alpha.item() <= cfg.max_alpha + 1e-6

    # Ramping at step 0 attenuates alpha
    _, alpha_step0 = gate(dest, src_prev, step_idx=0)
    assert alpha_step0.item() < alpha.item()


def test_generec_pooled_divisive_inhibition_stabilizes_variance():
    D = 64
    target_var = D / (2.0 * math.pi * math.e)
    inh = PooledDivisiveInhibition(d_model=D, target_var=target_var, strength=1.0)
    # Collapsed variance input & exploded variance input
    h_small = torch.randn(8, D) * 0.05
    h_large = torch.randn(8, D) * 20.0
    v_small = inh(h_small).var(dim=-1, unbiased=False).mean().item()
    v_large = inh(h_large).var(dim=-1, unbiased=False).mean().item()
    assert abs(v_small - target_var) < 0.05
    assert abs(v_large - target_var) < 0.05


def test_generec_minus_plus_settling_gradients():
    cfg = LRTConfig(
        transformer=TransformerConfig(
            mode="continuous", input_dim=16, n_fourier_features=16,
            d_model=32, n_heads=4, d_mlp=64, n_layers=4,
        ),
        recirculation=RecirculationConfig(enabled=True, source_layer=2, dest_layer=1),
        generec=GeneRecConfig(enabled=True, topdown_gain=0.20, alignment_weight=0.1, symmetry_weight=0.05),
    )
    model = LiquidRecirculatingTransformer(cfg)
    x = torch.randn(4, 10, 16)
    tgt = torch.randn(4, 10, 16)
    preds, traces = model(x, return_traces=True)
    loss_g, diag = model.compute_generec_settling_loss(traces, preds, tgt)
    assert torch.isfinite(loss_g)
    assert "generec_sym_cos" in diag
    loss_g.backward()
    assert model.generec_coupler.topdown_proj.weight.grad is not None
    assert torch.isfinite(model.generec_coupler.topdown_proj.weight.grad).all()
