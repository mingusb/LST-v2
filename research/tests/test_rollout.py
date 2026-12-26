"""An inference probe must measure the actual step without changing it."""

import numpy as np
import pytest
import torch

from lrt import CriticalityEngine
from lrt.physics import lorenz96_rhs, rk4_step
from lrt.trainer import (closed_loop, score_snapshots, run_phase3_autoregressive_inference,
                         calibrate_continuous_model)
from test_ring import ring_model


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_observing_the_rollout_does_not_change_it(device, feedback):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    m = ring_model(feedback).to(device)
    seed = torch.randn(3, 8, 10, device=device)
    calibrate_continuous_model(m, seed)
    fast = device == "cuda"
    forecast, snapshots = closed_loop(m, seed, 31, probe_every=7, capture=fast)
    ordinary, empty = closed_loop(m, seed, 31)
    assert not empty
    torch.testing.assert_close(forecast, ordinary, atol=3e-5, rtol=5e-5)
    assert [snap.step for snap in snapshots] == [1, 7, 14, 21, 28, 31]
    torch.testing.assert_close(snapshots[1].x[0, 0], forecast[0, 5])
    torch.testing.assert_close(snapshots[1].prediction[0, 0], forecast[0, 6])
    assert snapshots[1].position == 13
    assert snapshots[2].attention.shape == (2, 2, 4)
    logs = score_snapshots(
        m, CriticalityEngine(16), snapshots,
        diagnostic_advance=lambda x: rk4_step(lorenz96_rhs, x, 0.02),
    )
    assert max(logs.replay_max_abs_errors) < 3e-5
    metrics = np.array(logs.inference_metrics)
    assert metrics.shape == (6, 50)
    assert np.isfinite(metrics).all()
    if feedback:
        assert (metrics[:, 42] > 0).all()
    else:
        assert (metrics[:, 39:44] == 0).all()
    torch.testing.assert_close(forecast, ordinary, atol=3e-5, rtol=5e-5)


def test_prediction_is_independent_of_future_reference():
    model = ring_model()
    test = torch.randn(45, 10)
    a, ta, _ = run_phase3_autoregressive_inference(model, None, test, 8, 36)
    altered = test.clone()
    altered[8:] += 1000.
    b, tb, _ = run_phase3_autoregressive_inference(model, None, altered, 8, 36)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(ta, tb)
    with pytest.raises(ValueError):
        run_phase3_autoregressive_inference(model, None, test, 8, 38)


def test_missing_outcome_does_not_fabricate_saturated_generec_surprise():
    m = ring_model()
    x = torch.randn(1, 7, 10)
    _, snapshots = closed_loop(m, x, 5, probe_every=3)
    logs = score_snapshots(m, CriticalityEngine(16), snapshots)
    assert np.isnan(np.asarray(logs.inference_metrics)[:, 42]).all()
