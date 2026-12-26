"""Unit tests for Lorenz96 physics, Sobolev attractor loss, fidelity diagnostics, and discrete benchmarks."""

import numpy as np
import torch

from lrt.physics import (
    generate_lorenz96,
    estimate_true_lorenz96_lyapunov,
    SobolevAttractorLoss,
    evaluate_attractor_fidelity,
)
from lrt.benchmarks import (
    S3_CAYLEY,
    generate_s3_batch,
    generate_contextualization_batch,
)


def test_lorenz96_equilibrated_chaotic_and_positive_lyapunov():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    traj = generate_lorenz96(n_steps=400, dim=64, forcing=8.0, dt=0.02, burn_steps=800, seed=7, device=device)
    assert traj.shape == (400, 64)
    assert torch.isfinite(traj).all()
    # Mature Lorenz96 (F=8) fluctuates around ~2.3 with std ~3.5
    assert 1.5 < traj.mean().item() < 3.5
    assert 2.5 < traj.std().item() < 5.0

    lyap = estimate_true_lorenz96_lyapunov(dim=64, forcing=8.0, dt=0.02, n_steps=400, seed=11, device=device)
    assert 0.8 < lyap < 3.0


def test_sobolev_attractor_loss_and_fidelity_metrics():
    state_std = torch.ones(16) * 3.5
    dx_std = torch.ones(16) * 8.0
    loss_fn = SobolevAttractorLoss(state_std=state_std, dx_std=dx_std)

    true_t = torch.sin(torch.linspace(0, 6, 40)).unsqueeze(-1) * torch.ones(1, 16) * 3.5
    pred_good = (true_t + 0.05 * torch.randn_like(true_t)).unsqueeze(0).requires_grad_(True)
    pred_collapsed = torch.zeros_like(true_t).unsqueeze(0)

    loss_good, stats_good = loss_fn(pred_good, true_t.unsqueeze(0))
    loss_bad, _ = loss_fn(pred_collapsed, true_t.unsqueeze(0))
    assert loss_good.item() < loss_bad.item()
    assert set(stats_good.keys()) == {"pos_mse", "vf_mse", "vel_mse", "acc_mse", "energy_loss", "moments_loss", "corr_loss"}
    loss_good.backward()
    assert torch.isfinite(pred_good.grad).all()

    fid_good = evaluate_attractor_fidelity(pred_good[0].detach().numpy(), true_t.numpy(), dt=0.02, lyapunov_gt=1.6)
    fid_bad = evaluate_attractor_fidelity(pred_collapsed[0].numpy(), true_t.numpy(), dt=0.02, lyapunov_gt=1.6)
    assert fid_good["ke_ratio_all"] > 0.8
    assert fid_bad["ke_ratio_all"] < 0.05


def test_s3_cayley_associativity_and_contextualization_shapes():
    # S3 is non-abelian and associative: (a * b) * c == a * (b * c)
    for a in range(6):
        for b in range(6):
            for c in range(6):
                assert S3_CAYLEY[S3_CAYLEY[a, b], c] == S3_CAYLEY[a, S3_CAYLEY[b, c]]
    # Verify non-commutativity exists
    assert S3_CAYLEY[1, 2] != S3_CAYLEY[2, 1]

    tok, tgt = generate_s3_batch(batch_size=8, seq_len=12, device=torch.device("cpu"), seed=42)
    assert tok.shape == (8, 12)
    assert tgt.shape == (8, 12)
    assert tok.min().item() >= 0 and tok.max().item() < 6

    seq, ctx_tgt, state_seq = generate_contextualization_batch(
        batch_size=8, n_distractors=10, vocab_size=32, n_updates=4, seed=42
    )
    assert seq.shape == (8, 12)
    assert ctx_tgt.shape == (8,)
    assert state_seq.shape == (8, 12)
    assert ctx_tgt.min().item() >= 0 and ctx_tgt.max().item() < 8
