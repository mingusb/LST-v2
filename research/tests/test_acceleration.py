"""Optional CUDA graph execution must match ordinary PyTorch."""

from copy import deepcopy

import pytest
import torch

from lrt.accelerate import CachedStep
from lrt.criticality import CriticalityEngine
from lrt.physics import lorenz96_rhs, rk4_step
from lrt.trainer import (calibrate_continuous_model, perturbed_windows,
                         run_phase2_training)
from test_ring import ring_model


def test_perturbed_starts_have_matched_futures():
    def advance(x):
        return 1.05 * x + 0.3
    original = torch.randn(3, 10, 10)
    result = perturbed_windows(original, 4, torch.ones(10), 0.2, advance)
    torch.testing.assert_close(result[:, :3], original[:, :3])
    assert not torch.equal(result[:, 3], original[:, 3])
    torch.testing.assert_close(result[:, 4:], advance(result[:, 3:-1]))
    with pytest.raises(ValueError, match="advance"):
        perturbed_windows(original, 4, torch.ones(10), 0.5, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("feedback", [True, False])
def test_cuda_graph_training_matches_eager(feedback):
    a = ring_model(feedback).cuda()
    data = torch.randn(4, 16, 10, device="cuda")
    calibrate_continuous_model(a, data)
    b = deepcopy(a)
    runs = []
    for model, capture in [(a, False), (b, True)]:
        torch.manual_seed(4)
        logs = run_phase2_training(
            model, CriticalityEngine(16), data, warmup_steps=4, n_steps=4,
            context_len=5, rollout_steps=3, batch_size=3, crit_every=2, log_every=1,
            capture=capture, perturb_std=0.05, advance=lambda x: rk4_step(lorenz96_rhs, x, 0.02),
        )
        runs.append(torch.tensor(logs.warmup_loss + logs.train_task_loss))
    torch.testing.assert_close(runs[0], runs[1], rtol=1e-4, atol=2e-5)
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("feedback", [True, False])
@torch.no_grad()
def test_cuda_graph_step_matches_eager_including_positions_and_attention(feedback):
    model = ring_model(feedback, window=4).cuda()
    xs = torch.randn(3, 31, 10, device="cuda")
    _, _, state = model(xs[:, :6], return_state=True)
    src = state
    fast = CachedStep(model, xs[:, 6:7], state)
    for j, x in enumerate(xs[:, 6:].split(1, dim=1)):
        y, state, _ = model.step(x, state)
        if j % 6 == 0:
            actual, src, _ = model.step(x, src, return_attn=True)
        else:
            actual, src, _ = fast(x, src)
        assert state.step_idx == src.step_idx
        torch.testing.assert_close(y, actual)
        for (k, v), (ks, vs) in zip(state.kv_caches, src.kv_caches):
            torch.testing.assert_close(k, ks)
            torch.testing.assert_close(v, vs)
