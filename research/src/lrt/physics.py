"""
Continuous Chaotic Physics Primitives (Lorenz96),
2nd-Order Sobolev + Invariant-Measure Attractor Loss, and Macroscopic Attractor Diagnostics.
"""

from typing import Dict, Optional, Tuple
import math
import numpy as np
from scipy.signal import welch
import torch
import torch.nn as nn
import torch.nn.functional as F


def lorenz96_rhs(x: torch.Tensor, forcing: float = 8.0) -> torch.Tensor:
    """
    Vectorized Lorenz96 ODE right-hand side:
        dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F
    Supports arbitrary trailing dimension D (last axis).
    """
    x_p1 = torch.roll(x, shifts=-1, dims=-1)
    x_m1 = torch.roll(x, shifts=1, dims=-1)
    x_m2 = torch.roll(x, shifts=2, dims=-1)
    return (x_p1 - x_m2) * x_m1 - x + forcing


def rk4_step(rhs_fn, x: torch.Tensor, dt: float) -> torch.Tensor:
    k1 = rhs_fn(x)
    k2 = rhs_fn(x + 0.5 * dt * k1)
    k3 = rhs_fn(x + 0.5 * dt * k2)
    k4 = rhs_fn(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@torch.no_grad()
def generate_lorenz96(
    n_steps: int = 50000,
    dim: int = 64,
    forcing: float = 8.0,
    dt: float = 0.02,
    burn_steps: int = 1500,
    batch_size: int = 1,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Generate equilibrated chaotic Lorenz96 trajectories on GPU/CPU via RK4.
    Discards `burn_steps` transient spin-up so all samples lie on the mature strange attractor.
    Returns tensor of shape [batch_size, n_steps, dim] (or [n_steps, dim] if batch_size == 1).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = 0.1 * torch.randn(batch_size, dim, generator=gen)
    x = torch.full((batch_size, dim), forcing, dtype=torch.float32) + noise
    x = x.to(device)

    rhs = lambda state: lorenz96_rhs(state, forcing=forcing)
    for _ in range(burn_steps):
        x = rk4_step(rhs, x, dt)

    traj = torch.empty((batch_size, n_steps, dim), device=device, dtype=torch.float32)
    for t in range(n_steps):
        traj[:, t, :] = x
        x = rk4_step(rhs, x, dt)

    return traj.squeeze(0) if batch_size == 1 else traj


def estimate_true_lorenz96_lyapunov(
    dim: int = 64,
    forcing: float = 8.0,
    dt: float = 0.02,
    n_steps: int = 2000,
    seed: int = 123,
    device: Optional[torch.device] = None,
) -> float:
    """Benettin/Wolf tangent-space finite-time maximal Lyapunov exponent of true Lorenz96."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    traj = generate_lorenz96(n_steps=200, dim=dim, forcing=forcing, dt=dt, burn_steps=1500, seed=seed, device=device)
    x = traj[-1:].double()
    eps = 1e-7
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    delta = torch.randn(x.shape, generator=gen, dtype=x.dtype).to(device)
    delta = eps * delta / torch.linalg.vector_norm(delta)
    x_pert = x + delta
    rhs = lambda s: lorenz96_rhs(s, forcing=forcing)

    log_growth = x.new_zeros(())
    for _ in range(n_steps):
        x = rk4_step(rhs, x, dt)
        x_pert = rk4_step(rhs, x_pert, dt)
        diff = x_pert - x
        norm = torch.linalg.vector_norm(diff)
        log_growth += torch.log(norm / eps)
        x_pert = x + eps * diff / norm

    return float(log_growth.item()) / (n_steps * dt)


class SobolevAttractorLoss(nn.Module):
    """
    2nd-Order Sobolev + Invariant-Measure Attractor Loss:
    1. Normalized position MSE
    2. 1st-order temporal derivative (velocity) MSE
    3. 2nd-order temporal derivative (acceleration) MSE
    4. Invariant-measure kinetic energy, spatial mean/std, and cyclic spatial lag correlation
       matching, explicitly forbidding orbital decay / radial shrinkage.
    """

    def __init__(
        self,
        state_std: torch.Tensor,
        dx_std: torch.Tensor,
        dt: float = 0.02,
        w_vf: float = 1.0,
        w_pos: float = 10.0,
        w_vel: float = 0.5,
        w_acc: float = 0.25,
        w_energy: float = 0.25,
        w_moments: float = 0.20,
        w_spatial_corr: float = 0.20,
    ):
        super().__init__()
        self.register_buffer("state_std", torch.clamp(state_std, min=1e-4))
        self.register_buffer("dx_std", torch.clamp(dx_std, min=1e-4))
        self.dt = dt
        self.w_vf = w_vf
        self.w_pos = w_pos
        self.w_vel = w_vel
        self.w_acc = w_acc
        self.w_energy = w_energy
        self.w_moments = w_moments
        self.w_spatial_corr = w_spatial_corr

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        prev_x: Optional[torch.Tensor] = None,
        target_prev: Optional[torch.Tensor] = None,
        diagnostics: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred, target: [B, K, D] predicted and ground-truth trajectories
            prev_x: inputs preceding each forecast.
            target_prev: true predecessors for multistep supervision. In
                teacher forcing both paths have the same preceding states.
        """
        pos_mse = F.mse_loss(pred / self.state_std, target / self.state_std)
        loss = self.w_pos * pos_mse

        vf_mse = pred.new_zeros(())
        if prev_x is not None:
            step_scale = self.dt * self.dx_std
            vf_pred = (pred - prev_x) / step_scale
            vf_tgt = (target - (prev_x if target_prev is None else target_prev)) / step_scale
            vf_mse = F.mse_loss(vf_pred, vf_tgt)
            loss = loss + self.w_vf * vf_mse

        vel_mse = pred.new_zeros(())
        acc_mse = pred.new_zeros(())

        if pred.size(1) >= 2:
            step_scale = self.dt * self.dx_std
            d1_pred = (pred[:, 1:] - pred[:, :-1]) / step_scale
            d1_tgt = (target[:, 1:] - target[:, :-1]) / step_scale
            vel_mse = F.mse_loss(d1_pred, d1_tgt)
            loss = loss + self.w_vel * vel_mse

        if pred.size(1) >= 3:
            # 2nd finite difference in normalized velocity units (already scaled by dt * dx_std)
            d2_pred = d1_pred[:, 1:] - d1_pred[:, :-1]
            d2_tgt = d1_tgt[:, 1:] - d1_tgt[:, :-1]
            acc_mse = F.mse_loss(d2_pred, d2_tgt)
            loss = loss + self.w_acc * acc_mse

        # Invariant-measure kinetic energy & spatial moments across rollout
        p_norm = pred / self.state_std
        t_norm = target / self.state_std
        e_pred = (p_norm ** 2).mean(dim=(1, 2))
        e_tgt = (t_norm ** 2).mean(dim=(1, 2))
        energy_loss = F.mse_loss(e_pred, e_tgt)

        # Match per-step variance across spatial dimensions (forbids radial decay)
        var_pred = p_norm.var(dim=-1, unbiased=False)
        var_tgt = t_norm.var(dim=-1, unbiased=False)
        mean_pred = p_norm.mean(dim=-1)
        mean_tgt = t_norm.mean(dim=-1)
        moments_loss = F.mse_loss(var_pred, var_tgt) + F.mse_loss(mean_pred, mean_tgt)

        # Cyclic spatial lag-1 and lag-2 covariance matching (Lorenz96 Rossby wave coupling)
        c1_pred = (p_norm * torch.roll(p_norm, -1, dims=-1)).mean(dim=-1)
        c1_tgt = (t_norm * torch.roll(t_norm, -1, dims=-1)).mean(dim=-1)
        c2_pred = (p_norm * torch.roll(p_norm, -2, dims=-1)).mean(dim=-1)
        c2_tgt = (t_norm * torch.roll(t_norm, -2, dims=-1)).mean(dim=-1)
        corr_loss = F.mse_loss(c1_pred, c1_tgt) + F.mse_loss(c2_pred, c2_tgt)

        loss = (
            loss
            + self.w_energy * energy_loss
            + self.w_moments * moments_loss
            + self.w_spatial_corr * corr_loss
        )

        if not diagnostics:
            return loss, {}
        stats = {
            "pos_mse": float(pos_mse.detach().item()),
            "vf_mse": float(vf_mse.detach().item()),
            "vel_mse": float(vel_mse.detach().item()),
            "acc_mse": float(acc_mse.detach().item()),
            "energy_loss": float(energy_loss.detach().item()),
            "moments_loss": float(moments_loss.detach().item()),
            "corr_loss": float(corr_loss.detach().item()),
        }
        return loss, stats


def evaluate_attractor_fidelity(
    pred_traj: np.ndarray,
    true_traj: np.ndarray,
    dt: float = 0.02,
    lyapunov_gt: float = 1.67,
) -> Dict[str, float]:
    """
    Evaluate long-horizon attractor fidelity of a [T, D] autoregressive rollout against ground truth [T, D].
    Measures:
    - VPT (Valid Prediction Time, steps & Lyapunov times until normalized RMSE > 0.5)
    - Overall, early (first 1/3), and late (last 1/3) Kinetic Energy & Variance ratios
    - Spatial Power Spectrum (FFT wavenumber) L1 error
    - Temporal lag-1 & lag-5 autocorrelation match
    - Mean channel-wise Wasserstein-1 invariant-measure distance
    """
    pred_traj = np.asarray(pred_traj, dtype=np.float64)
    true_traj = np.asarray(true_traj, dtype=np.float64)
    if pred_traj.ndim != 2 or pred_traj.shape != true_traj.shape:
        raise ValueError("Predictions and references must have equal shape [time, sites]")
    if not (np.isfinite(pred_traj).all() and np.isfinite(true_traj).all()):
        raise ValueError("A non-finite forecast cannot be counted as a valid prediction")
    T, D = true_traj.shape
    if T < 6 or D < 1:
        raise ValueError("At least six samples are needed for lag-5 correlation")
    true_std = np.std(true_traj) + 1e-6
    step_rmse = np.sqrt(np.mean((pred_traj - true_traj) ** 2, axis=-1)) / true_std
    bad = np.where(step_rmse > 0.5)[0]
    vpt_steps = int(bad[0]) if len(bad) > 0 else T
    vpt_lyap = (vpt_steps * dt) * lyapunov_gt

    # Both series use the reference time mean for each individual site.
    gt_fluct = true_traj - np.mean(true_traj, axis=0, keepdims=True)
    pr_fluct = pred_traj - np.mean(true_traj, axis=0, keepdims=True)
    ke_gt = np.mean(gt_fluct ** 2, axis=-1)
    ke_pr = np.mean(pr_fluct ** 2, axis=-1)

    third = max(1, T // 3)
    ke_ratio_all = float(np.mean(ke_pr) / (np.mean(ke_gt) + 1e-8))
    ke_ratio_early = float(np.mean(ke_pr[:third]) / (np.mean(ke_gt[:third]) + 1e-8))
    ke_ratio_late = float(np.mean(ke_pr[-third:]) / (np.mean(ke_gt[-third:]) + 1e-8))
    # Retention ratio: late kinetic energy relative to early kinetic energy (>0.8 = non-collapsing)
    ke_retention = float(np.mean(ke_pr[-third:]) / (np.mean(ke_pr[:third]) + 1e-8))

    var_ratio = float(np.mean(np.var(pred_traj, axis=0)) / (np.mean(np.var(true_traj, axis=0)) + 1e-8))

    # Spatial power spectral density (over spatial sites D)
    psd_gt = np.mean(np.abs(np.fft.rfft(true_traj - np.mean(true_traj), axis=-1)) ** 2, axis=0)
    psd_pr = np.mean(np.abs(np.fft.rfft(pred_traj - np.mean(pred_traj), axis=-1)) ** 2, axis=0)
    psd_gt_norm = psd_gt / (np.sum(psd_gt) + 1e-8)
    psd_pr_norm = psd_pr / (np.sum(psd_pr) + 1e-8)
    psd_l1 = float(np.sum(np.abs(psd_pr_norm - psd_gt_norm)))

    # For equal-sized empirical samples this is exactly the 1-D Wasserstein
    # distance at each site. Include every site, including the second half.
    w1_mean = float(np.mean(abs(np.sort(pred_traj, axis=0) - np.sort(true_traj, axis=0))))
    w1_global = float(np.mean(abs(np.sort(pred_traj.ravel()) - np.sort(true_traj.ravel()))))

    # Temporal lag-1 and lag-5 autocorrelation averaged across channels
    def mean_autocorr(arr: np.ndarray, lag: int) -> float:
        a = arr[:-lag] - np.mean(arr[:-lag], axis=0, keepdims=True)
        b = arr[lag:] - np.mean(arr[lag:], axis=0, keepdims=True)
        num = np.mean(a * b, axis=0)
        den = np.sqrt(np.mean(a ** 2, axis=0) * np.mean(b ** 2, axis=0)) + 1e-8
        return float(np.mean(num / den))

    ac1_err = abs(mean_autocorr(pred_traj, 1) - mean_autocorr(true_traj, 1))
    ac5_err = abs(mean_autocorr(pred_traj, 5) - mean_autocorr(true_traj, 5))
    def temporal_spectrum(arr):
        _, p = welch(arr, fs=1/dt, axis=0, nperseg=min(512, len(arr)))
        p = p.mean(axis=-1)
        return p / max(p.sum(), 1e-20)
    temp_err = np.abs(temporal_spectrum(pred_traj) - temporal_spectrum(true_traj)).sum()
    duration = min(T, 100)
    lags = [i for i in (1, 5, 10, 20, 30, 50, 80, 100) if i < T]
    ac_mae = np.mean([abs(mean_autocorr(pred_traj, i) - mean_autocorr(true_traj, i)) for i in lags])

    return {
        "vpt_steps": vpt_steps,
        "vpt_lyap_times": float(vpt_lyap),
        "ke_ratio_all": ke_ratio_all,
        "ke_ratio_early": ke_ratio_early,
        "ke_ratio_late": ke_ratio_late,
        "ke_retention_late_vs_early": ke_retention,
        "var_ratio": var_ratio,
        "spatial_psd_l1": psd_l1,
        "temporal_psd_l1": float(temp_err),
        "wasserstein_1": w1_mean,
        "pooled_wasserstein_1": w1_global,
        "mean_error": float(pred_traj.mean() - true_traj.mean()),
        "autocorr_mae": float(ac_mae),
        "nrmse_first": float(step_rmse[0]),
        "nrmse_first_100_mean": float(step_rmse[:duration].mean()),
        "autocorr_lag1_err": float(ac1_err),
        "autocorr_lag5_err": float(ac5_err),
    }
