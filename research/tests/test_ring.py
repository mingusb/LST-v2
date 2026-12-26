"""Regression checks for independent trajectories, causal windows and ring tokens."""

import pytest
import torch

from lrt import (CriticalityEngine, GeneRecConfig, LiquidRecirculatingTransformer,
                 LRTConfig, RecirculationConfig, TransformerConfig)
from lrt.attention import FormalCausalMHAttention
from lrt.physics import SobolevAttractorLoss
from lrt.trainer import calibrate_continuous_model, sample_windows


def ring_model(feedback=True, window=4, quadratic=True):
    torch.manual_seed(59)
    return LiquidRecirculatingTransformer(LRTConfig(
        TransformerConfig(d_model=16, n_heads=2, d_mlp=32, n_layers=2,
                          input_dim=10, n_fourier_features=0, ring_radius=2,
                          quadratic_features=quadratic, max_cache_len=window),
        RecirculationConfig(enabled=feedback, source_layer=1, dest_layer=0, ramp_steps=4),
        GeneRecConfig(enabled=feedback)
    )).eval()


def test_no_derivatives_or_windows_across_independent_paths():
    m = ring_model()
    base = torch.tensor([0., 1., 3., 2., 4.])
    x = (base[None, :, None] + torch.arange(12)[:, None, None] * 1000).expand(-1, -1, 10)
    _, _, dx_std = calibrate_continuous_model(m, x)
    torch.testing.assert_close(dx_std, (base.diff() / 0.02).std(unbiased=False).expand(10))
    batch = sample_windows(x, 100, 5)
    torch.testing.assert_close(batch.remainder(1000), base[None, :, None].expand_as(batch))
    with pytest.raises(ValueError):
        sample_windows(x, 3, 6)


def test_velocity_loss_uses_each_trajectory_own_predecessors():
    x = torch.rand(2, 4, 10)
    y = x.clone() + 0.7
    obj = SobolevAttractorLoss(torch.ones(10), torch.ones(10))
    _, stats = obj(y[:, 1:], x[:, 1:], prev_x=y[:, :-1], target_prev=x[:, :-1])
    assert stats["vf_mse"] < 1e-9
    assert stats["pos_mse"] > 0.1


@pytest.mark.parametrize("window", [1, 3, 5])
@pytest.mark.parametrize("feedback", [False, True])
@torch.no_grad()
def test_ring_equivariance_and_cache_rollover(window, feedback):
    model = ring_model(feedback=feedback, window=window)
    x = torch.randn(2, 13, 10)
    x[:, :, 0] *= 1.7
    calibrate_continuous_model(model, x)
    forecast, traces = model(x, return_traces=True)
    for attn in traces.last_attns:
        assert attn.shape == (20, 2, window)
        torch.testing.assert_close(attn.sum(-1), torch.ones_like(attn.sum(-1)))
    shifted, _ = model(x.roll(3, dims=-1))
    torch.testing.assert_close(shifted, forecast.roll(3, dims=-1), atol=3e-6, rtol=1e-5)
    altered = x.clone()
    altered[:, 7:] += 100.0
    torch.testing.assert_close(model(altered)[0][:, :7], forecast[:, :7])
    state = model.init_state()
    outputs = []
    for t, xt in enumerate(x.split(1, dim=1)):
        y, state, info = model.step(xt, state, return_attn=True)
        assert all(a.shape[-1] == min(window, t + 1) for a in info["attns"])
        assert all(k.shape[2] <= window for k, v in state.kv_caches)
        outputs.append(y)
    torch.testing.assert_close(torch.cat(outputs, dim=1), forecast, atol=3e-6, rtol=1e-5)
    prefix, _, state = model(x[:, :10], return_state=True)
    y, _, _ = model.step(x[:, 10:11], state)
    torch.testing.assert_close(prefix, forecast[:, :10], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(y, forecast[:, 10:11], atol=3e-6, rtol=1e-5)


@torch.no_grad()
def test_long_parallel_attention_window_and_singleton_control():
    a = FormalCausalMHAttention(16, 2).eval()
    x = torch.randn(1, 301, 16)
    y, _, _ = a(x, max_cache_len=4)
    expected, _, _ = a(x, max_cache_len=4, return_attn=True)
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)
    tail, _, _ = a(x[:, -4:], max_cache_len=4, pos_offset=297)
    torch.testing.assert_close(y[:, -1], tail[:, -1])
    y1, _, _ = a(x, max_cache_len=1)
    torch.testing.assert_close(y1, a.W_O(a.W_V(x)), atol=1e-6, rtol=1e-5)


def test_exact_scalar_prediction_produces_no_settling_error():
    m = ring_model()
    x = torch.randn(3, 7, 10)
    pred, trace = m(x, return_traces=True)
    _, diag = m.compute_generec_settling_loss(trace, pred, pred.detach())
    assert diag["generec_delta_s"] < 1e-6
    assert diag["generec_delta_d"] < 1e-6


@pytest.mark.parametrize("feedback", [False, True])
def test_ring_criticality_gradients(feedback):
    m = ring_model(feedback, window=6)
    x = torch.randn(1, 6, 10)
    calibrate_continuous_model(m, x)
    engine = CriticalityEngine(m.d_model)
    metrics, _ = engine.backward_pcgrad_criticality(m, x)
    assert metrics.shape == (50,)
    assert torch.isfinite(metrics).all()
    if feedback:
        assert metrics[39] > 0 and metrics[42] > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
