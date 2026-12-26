"""
50 criticality diagnostics, symmetric spectrum calculation and bottleneck PCGrad.

Several names are inherited research labels. In particular one-token singular
values are local diagnostics, not the Lyapunov spectrum of the physical system.

Includes:
- 0..16: All 17 original Liquid State Transformer metrics (with the 3 inference-divergence
  bugs in Fisher-Shannon Attention Complexity, Koopman-Fisher Velocity, and Manifold Ricci
  Complexity + the 2 duplicate Jacobian metrics fixed).
- 17..22: Rotational, Non-Normal & Chaotic Attractor Dynamics (Numerical Abscissa via eigvalsh,
  Skew-Symmetry Flow, Henrici Non-Normality, Kaplan-Yorke Dimension, Signed Trace^2, Depth-Temp Align).
- 23..30: Continuous Phase-Space & Attractor Energy Geometry (Hidden Kinetic Energy Ratio,
  Beggs-Plenz Branching Ratio, Autocorrelation Decay, Excess Kurtosis, Spatial Spectral Entropy,
  Shell Radius Stability, Trajectory Smoothness, Active Information Storage R^2).
- 31..38: Transformer Attention & Signal-Flow Criticality (Head Specialization JSD, Horizon Balance,
  Renyi-2 Collision Entropy, Residual Update Ratio, Cross-Layer Blackboard Alignment,
  Bulk Spectral Gap, Schatten-4 Dispersion, Dynamical Isometry Deviation).
- 39..44: Mozer Recirculation & GeneRec Plasticity (Effective Alpha Gate, BU/TD Orthogonality,
  Innovation Norm Ratio, GeneRec Surprise, GeneRec Weight Symmetry, Pooled Inhibition Error).
- 45..49: Higher-Order Invariants (Tsallis-2 Spectral Diversity, Trajectory Tortuosity,
  Channel Usage Isotropy, Symmetric Divergence Rate, Depth-Temporal Leading Stretching Gap).
"""

from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev

from .model import LiquidRecirculatingTransformer


METRIC_NAMES: List[str] = [
    # 0..16: Original 17 metrics (fixed & non-divergent)
    "01 Oseledets Spectrum Sum",
    "02 Finite-Time Lyapunov Exponent",
    "03 Weighted Birkhoff Average",
    "04 Trace of Fisher Metric",
    "05 Fisher-Shannon Attention Complexity",
    "06 Local Learning Coefficient Density",
    "07 Higham Stable Rank",
    "08 Temporal Derrida-Operator Trace",
    "09 Oseledets Deviation",
    "10 Koopman-Fisher Information Velocity",
    "11 Manifold Ricci Complexity",
    "12 Log-Determinant Fisher Volume",
    "13 Spectral Anisotropy Index",
    "14 Riemannian Information Volume",
    "15 Roy-Vetterli Effective Rank",
    "16 Logarithmic Connectivity Potential",
    "17 Power-Law Hill MLE Scaling",
    # 17..22: Rotational, Non-Normal & Chaotic Attractor Dynamics
    "18 Numerical Abscissa (Log-Norm)",
    "19 Skew-Symmetry Rotational Flow",
    "20 Non-Normality Henrici Departure",
    "21 Kaplan-Yorke Attractor Dimension",
    "22 Signed Temporal Trace-Square",
    "23 Depth-Temporal Jacobian Alignment",
    # 23..30: Phase-Space & Attractor Energy Geometry
    "24 Hidden Kinetic Energy Ratio",
    "25 Neural Avalanche Branching Ratio",
    "26 Multi-Step Autocorrelation Decay",
    "27 Hidden-State Excess Kurtosis",
    "28 Spatial Feature Spectral Entropy",
    "29 Phase-Space Shell Stability",
    "30 Trajectory Smoothness / Jerk Ratio",
    "31 Active Information Storage R^2",
    # 31..38: Transformer Attention & Signal-Flow Criticality
    "32 Attention Head Specialization JSD",
    "33 Causal Attention Horizon Balance",
    "34 Attention Renyi-2 Collision Entropy",
    "35 Residual Block Update Ratio",
    "36 Cross-Layer Blackboard Alignment",
    "37 Bulk Spectral Gap Ratio",
    "38 Schatten-4 Spectral Dispersion",
    "39 Dynamical Isometry Deviation",
    # 39..44: Mozer Recirculation & GeneRec Plasticity
    "40 Effective Recirculation Gate Alpha",
    "41 Bottom-Up / Top-Down Orthogonality",
    "42 Recirculation Innovation Ratio",
    "43 GeneRec Temporal-Deriv Surprise",
    "44 GeneRec Weight Symmetry Cosine",
    "45 Pooled Inhibition Homeostasis Err",
    # 45..49: Higher-Order Dynamical & Info-Geometric Invariants
    "46 Spectral Tsallis-2 Diversity",
    "47 Trajectory Turning Tortuosity",
    "48 Neuron Channel Usage Isotropy",
    "49 Symmetric Divergence Rate",
    "50 Depth-Temporal Stretching Gap",
]


def symmetric_singular_spectrum(J: torch.Tensor, eps: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Symmetric SVD Bypass (Liquid Criticality Eq. 2):
        sigma_i(J) = sqrt(lambda_i(J^T J + eps I))
    Returns descending (sigma, log_sigma, sigma_sq), avoiding complex Sylvester NaNs in svdvals backward.
    """
    D = J.shape[-1]
    eye = torch.eye(D, device=J.device, dtype=J.dtype)
    gram = J.transpose(-2, -1) @ J + eps * eye
    gram = 0.5 * (gram + gram.transpose(-2, -1))
    eigvals = torch.linalg.eigvalsh(gram)  # ascending
    sigma_sq = torch.clamp(eigvals, min=eps).flip(-1)
    sigma = torch.sqrt(sigma_sq)
    log_sigma = 0.5 * torch.log(sigma_sq)
    return sigma, log_sigma, sigma_sq


class SymmetricCriticalityMetrics:
    """Computes all 50 mathematically consistent criticality metrics from bottleneck tensors."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        self.D = d_model
        self.eps = eps

    def default_targets(self, device: torch.device) -> torch.Tensor:
        D = float(self.D)
        return torch.tensor(
            [
                # 0..16: Original 17 criticality targets (calibrated for continuous edge-of-chaos)
                0.0,   # 01 Oseledets Spectrum Sum
                0.0,   # 02 Finite-Time Lyapunov Exponent (depth)
                1.0,   # 03 Weighted Birkhoff Average
                1.0,   # 04 Trace of Fisher Metric
                0.85,  # 05 Fisher-Shannon Attention Complexity (H_norm ~ 0.72)
                1.0,   # 06 Local Learning Coefficient Density
                D,     # 07 Higham Stable Rank
                0.04,  # 08 Temporal Derrida-Operator Trace (closed-loop contraction bound)
                0.0,   # 09 Oseledets Deviation
                0.30,  # 10 Koopman-Fisher Information Velocity
                1.0,   # 11 Manifold Ricci Complexity
                0.0,   # 12 Log-Determinant Fisher Volume
                0.0,   # 13 Spectral Anisotropy Index
                0.0,   # 14 Riemannian Information Volume (alpha-normalized bulk)
                D,     # 15 Roy-Vetterli Effective Rank
                1.0,   # 16 Logarithmic Connectivity Potential
                1.5,   # 17 Power-Law Hill MLE Scaling
                # 17..22: Rotational, Non-Normal & Chaotic Attractor Dynamics
                0.25,  # 18 Numerical Abscissa (Log-Norm of alpha-normalized J_temp)
                0.55,  # 19 Skew-Symmetry Rotational Flow
                0.25,  # 20 Non-Normality Henrici Departure
                0.30 * D,  # 21 Kaplan-Yorke Attractor Dimension
                0.15,  # 22 Signed Temporal Trace-Square
                0.25,  # 23 Depth-Temporal Jacobian Alignment
                # 23..30: Phase-Space & Attractor Energy Geometry (dt=0.02 continuous flow)
                0.008, # 24 Hidden Kinetic Energy Ratio
                1.0,   # 25 Neural Avalanche Branching Ratio
                0.85,  # 26 Multi-Step Autocorrelation Ratio (c4 / |c1|)
                0.0,   # 27 Hidden-State Excess Kurtosis
                0.85,  # 28 Spatial Feature Spectral Entropy
                0.15,  # 29 Phase-Space Shell Stability
                0.65,  # 30 Trajectory Smoothness / Jerk Ratio
                0.94,  # 31 Active Information Storage R^2
                # 31..38: Transformer Attention & Signal-Flow Criticality
                0.06,  # 32 Attention Head Specialization JSD
                1.0,   # 33 Causal Attention Horizon Balance (past 3/4 vs recent 1/4)
                0.65,  # 34 Attention Renyi-2 Collision Entropy
                0.35,  # 35 Residual Block Update Ratio
                0.45,  # 36 Cross-Layer Blackboard Alignment
                0.08,  # 37 Bulk Spectral Gap Ratio
                1.0,   # 38 Schatten-4 Spectral Dispersion
                0.05,  # 39 Dynamical Isometry Deviation
                # 39..44: Mozer Recirculation & GeneRec Plasticity
                0.15,  # 40 Effective Recirculation Gate Alpha
                0.15,  # 41 Bottom-Up / Top-Down Orthogonality
                0.18,  # 42 Recirculation Innovation Ratio
                0.15,  # 43 GeneRec Temporal-Deriv Surprise
                0.70,  # 44 GeneRec Weight Symmetry Cosine
                0.0,   # 45 Pooled Inhibition Homeostasis Err
                # 45..49: Higher-Order Dynamical & Info-Geometric Invariants
                1.0,   # 46 Spectral Tsallis-2 Diversity
                0.20,  # 47 Trajectory Turning Tortuosity
                0.40,  # 48 Neuron Channel Usage Isotropy
                0.10,  # 49 Symmetric Divergence Rate
                0.10,  # 50 Depth-Temporal Stretching Gap
            ],
            device=device,
            dtype=torch.float32,
        )

    def metric_scales(self, device: torch.device) -> torch.Tensor:
        """Natural normalization scale per metric so MSE across all 50 metrics is balanced."""
        D = float(self.D)
        return torch.tensor(
            [
                # 0..16
                D, 1.0, 1.0, 1.0, 0.5,
                1.0, D, 0.05, 1.0, 0.30,
                1.0, 2.0 * D, 1.0, D, D,
                1.0, 1.0,
                # 17..22
                0.5, 0.5, 0.5, 0.30 * D, 0.5, 0.5,
                # 23..30
                0.02, 0.5, 0.5, 1.5, 0.5, 0.25, 0.5, 0.5,
                # 31..38
                0.15, 1.0, 0.5, 0.5, 0.5, 0.25, 0.5, 0.5,
                # 39..44
                0.20, 0.5, 0.25, 0.25, 0.5, 0.5,
                # 45..49
                0.5, 0.25, 0.5, 0.5, 0.5,
            ],
            device=device,
            dtype=torch.float32,
        )

    def compute(
        self,
        J_depth: torch.Tensor,                      # [D, D]
        J_temp: torch.Tensor,                       # [D, D]
        a_i: torch.Tensor,                          # [T_ctx] or [H, T_ctx]
        h_t: torch.Tensor,                          # [D]
        h_prev_time: torch.Tensor,                  # [D]
        h_ref_var: torch.Tensor,                    # [D]
        running_log_sigma1: Optional[torch.Tensor] = None,
        n_accum: int = 1,
        a_heads: Optional[torch.Tensor] = None,     # [H, T_ctx]
        h_seq: Optional[torch.Tensor] = None,       # [T_win, D]
        h_bu_d: Optional[torch.Tensor] = None,      # [D]
        h_dest_mixed: Optional[torch.Tensor] = None,# [D]
        z_prev_s: Optional[torch.Tensor] = None,    # [D]
        h_in_layer_t: Optional[torch.Tensor] = None,# [D]
        h_out_layer_t: Optional[torch.Tensor] = None,# [D]
        alpha_eff: Optional[torch.Tensor] = None,   # scalar
        generec_surprise: Optional[torch.Tensor] = None, # scalar
        generec_sym: Optional[torch.Tensor] = None, # scalar
        quantile_floor: Optional[torch.Tensor] = None,
        preceding_log_stretch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        D, eps = self.D, self.eps
        dev, dt = h_t.device, h_t.dtype

        if a_heads is None:
            if a_i.dim() == 2:
                a_heads = a_i
                a_mean_raw = a_i.mean(dim=0)
            else:
                a_heads = a_i.unsqueeze(0)
                a_mean_raw = a_i
        else:
            a_mean_raw = a_heads.mean(dim=0)

        if h_seq is None:
            h_seq = torch.stack([h_prev_time, h_t], dim=0)
        T_seq = h_seq.size(0)
        h_prev2 = h_seq[-3] if T_seq >= 3 else h_prev_time

        sigma, log_sigma, sigma_sq = symmetric_singular_spectrum(J_depth, eps=eps)
        sigma_temp, log_sigma_temp, sigma_sq_temp = symmetric_singular_spectrum(J_temp, eps=eps)

        sigma_1 = sigma[0]
        sigma_2 = sigma[1] if D > 1 else sigma_1
        trace_J_sq = torch.sum(sigma_sq)
        geom_mean_sigma = torch.exp(torch.mean(log_sigma))

        # --- Attention metrics (4, 31, 32, 33) ---
        a_safe = torch.clamp(a_mean_raw, min=eps)
        a_safe = a_safe / a_safe.sum()
        T_ctx = a_safe.numel()
        if T_ctx > 1:
            log_T = math.log(float(T_ctx))
            attn_H = -torch.sum(a_safe * torch.log(a_safe)) / log_T
            renyi2 = -torch.log(torch.sum(a_safe ** 2).clamp_min(eps)) / log_T
        else:
            attn_H = h_t.new_zeros(())
            renyi2 = h_t.new_zeros(())

        a_h = torch.clamp(a_heads, min=eps)
        a_h = a_h / a_h.sum(dim=-1, keepdim=True)
        H_num = a_h.size(0)
        if H_num > 1:
            m_mix = 0.5 * (a_h.unsqueeze(1) + a_h.unsqueeze(0))  # [H, H, T]
            kl1 = (a_h.unsqueeze(1) * (torch.log(a_h.unsqueeze(1)) - torch.log(m_mix))).sum(dim=-1)
            kl2 = (a_h.unsqueeze(0) * (torch.log(a_h.unsqueeze(0)) - torch.log(m_mix))).sum(dim=-1)
            jsd_mat = 0.5 * (kl1 + kl2)
            head_jsd = jsd_mat.sum().clamp_min(0) / float(H_num * (H_num - 1))
        else:
            head_jsd = torch.tensor(0.0, device=dev, dtype=dt)

        recent_k = max(1, T_ctx // 4)
        if T_ctx > recent_k:
            horizon_bal = a_safe[:-recent_k].sum() / (a_safe[-recent_k:].sum() + eps)
            horizon_bal = torch.clamp(horizon_bal, max=5.0)
        else:
            horizon_bal = torch.tensor(0.5, device=dev, dtype=dt)

        # --- Original 17 core state & spectral metrics ---
        v_t = torch.var(h_t, unbiased=False) + eps
        v_prev = torch.var(h_prev_time, unbiased=False) + eps
        spatial_vel = torch.mean(((h_t - h_prev_time) ** 2) / (h_ref_var + eps))
        var_vel = 0.5 * ((v_t - v_prev) / (v_t + eps)) ** 2
        v_kf = torch.sqrt(spatial_vel + var_vel + eps)

        S_hat = 0.5 * torch.log(2.0 * math.pi * math.e * torch.clamp(v_t, min=eps)) / math.log(float(D))
        ricci = 4.0 * S_hat * (1.0 - S_hat) * torch.exp(-torch.mean(log_sigma))

        sigma_bar = sigma / (torch.sum(sigma) + eps)
        eff_rank = torch.exp(-torch.sum(sigma_bar * torch.log(sigma_bar + eps)))

        h_centered = h_t - torch.mean(h_t)
        lcp_log = torch.mean(torch.log((h_centered ** 2) / (v_t + eps) + 1e-3)) + 1.27036
        lcp = torch.exp(torch.clamp(lcp_log, min=-3.0, max=3.0))

        h_abs = torch.abs(h_centered)
        x_floor = quantile_floor if quantile_floor is not None else (torch.quantile(h_abs.detach(), 0.10) + 1e-3)
        log_ratios = torch.clamp(torch.log((h_abs + eps) / x_floor), min=0.0)
        hill_mle = 1.0 + 1.0 / (torch.mean(log_ratios) + 0.1)

        if preceding_log_stretch is not None:
            # Triangular weights on two consecutive depth stretches.
            # The historical one-query version was simply exp(metric 02).
            birkhoff = torch.exp((preceding_log_stretch + 2 * log_sigma[0]) / 3.)
        elif running_log_sigma1 is None:
            birkhoff = torch.exp(log_sigma[0])
        else:
            birkhoff = torch.exp((running_log_sigma1 + log_sigma[0]) / float(max(n_accum, 1)))

        # Alpha-normalized temporal Jacobian reflects intrinsic recurrent trunk geometry
        alpha_norm = torch.clamp(alpha_eff.detach() if alpha_eff is not None else torch.tensor(0.20, device=dev, dtype=dt), min=0.05)
        J_temp_eff = J_temp / alpha_norm
        _, log_sigma_teff, _ = symmetric_singular_spectrum(J_temp_eff, eps=eps)

        # Riemannian Info Vol on alpha-normalized temporal bulk (exclude 1 norm-preserving projection mode)
        bulk_temp = log_sigma_teff[:-1] if D > 1 else log_sigma_teff
        riem_vol_temp = torch.sum(bulk_temp)

        # --- 17..22: Rotational, Non-Normal & Chaotic Attractor Dynamics ---
        J_sym = 0.5 * (J_temp_eff + J_temp_eff.T)
        J_skew = 0.5 * (J_temp_eff - J_temp_eff.T)
        sym_eigs = torch.linalg.eigvalsh(J_sym)
        num_abscissa = sym_eigs[-1]
        norm_Jteff_sq = torch.sum(J_temp_eff ** 2) + eps
        skew_ratio = torch.sqrt(torch.sum(J_skew ** 2) / norm_Jteff_sq + eps)
        comm = J_temp_eff.T @ J_temp_eff - J_temp_eff @ J_temp_eff.T
        henrici = torch.linalg.vector_norm(comm) / norm_Jteff_sq

        # Smooth Kaplan-Yorke Attractor Dimension over alpha-normalized temporal spectrum
        cum_lam = torch.cumsum(log_sigma_teff, dim=0)
        ky_weights = torch.sigmoid(4.0 * cum_lam)
        d_ky = torch.sum(ky_weights)

        signed_tr2 = torch.trace(J_temp_eff @ J_temp_eff) / (norm_Jteff_sq)
        jt_jd_align = torch.sum(J_depth * J_temp_eff) / (
            torch.sqrt(torch.sum(J_depth ** 2) * norm_Jteff_sq + eps ** 2)
        )

        # --- 23..30: Phase-Space & Attractor Energy Geometry ---
        ke_ratio = torch.sum((h_t - h_prev_time) ** 2) / (2.0 * float(D) * v_t + eps)
        mu_win = h_seq.mean(dim=0)
        h_rel_t = h_t - mu_win
        h_rel_prev = h_prev_time - mu_win
        norm_rel_t = torch.sqrt(torch.sum(h_rel_t ** 2) + eps)
        norm_rel_prev = torch.sqrt(torch.sum(h_rel_prev ** 2) + eps)
        branching = norm_rel_t / (norm_rel_prev + eps)

        if T_seq >= 5:
            h_rel_all = h_seq - mu_win.unsqueeze(0)
            c1 = F.cosine_similarity(h_rel_all[1:], h_rel_all[:-1], dim=-1).mean()
            c4 = F.cosine_similarity(h_rel_all[4:], h_rel_all[:-4], dim=-1).mean()
            ac_decay = c4 / (torch.abs(c1) + 0.10)
        else:
            ac_decay = torch.tensor(0.92, device=dev, dtype=dt)

        kurtosis = torch.mean((h_centered ** 4) / (v_t ** 2 + eps)) - 3.0
        kurtosis = torch.clamp(kurtosis, min=-3.0, max=20.0)

        fft_pow = torch.abs(torch.fft.rfft(h_centered)) ** 2 + eps
        fft_p = fft_pow / (fft_pow.sum() + eps)
        spatial_spec_ent = -torch.sum(fft_p * torch.log(fft_p)) / math.log(float(max(fft_p.numel(), 2)))

        radii = torch.sqrt(torch.sum((h_seq - mu_win.unsqueeze(0)) ** 2, dim=-1) + eps)
        if T_seq >= 2:
            shell_stab = torch.std(radii, unbiased=False) / (torch.mean(radii) + eps)
        else:
            shell_stab = torch.tensor(0.0, device=dev, dtype=dt)

        d1 = h_t - h_prev_time
        d2 = h_t - 2.0 * h_prev_time + h_prev2
        smooth_jerk = torch.sqrt(torch.sum(d2 ** 2) + eps) / (torch.sqrt(torch.sum(d1 ** 2) + eps) + 1e-3)

        ais_cos = torch.sum(h_rel_t * h_rel_prev) / (norm_rel_t * norm_rel_prev + eps)
        ais_r2 = ais_cos ** 2

        # --- 34..38: Transformer Signal Flow & Isometry ---
        if h_in_layer_t is not None and h_out_layer_t is not None:
            res_upd_ratio = torch.sqrt(torch.sum((h_out_layer_t - h_in_layer_t) ** 2) + eps) / (
                torch.sqrt(torch.sum(h_in_layer_t ** 2) + eps)
            )
        else:
            res_upd_ratio = torch.tensor(0.35, device=dev, dtype=dt)

        if h_bu_d is not None:
            blackboard_cos = F.cosine_similarity(h_bu_d.unsqueeze(0), h_t.unsqueeze(0)).squeeze(0)
        else:
            blackboard_cos = torch.tensor(0.45, device=dev, dtype=dt)

        bulk_gap = log_sigma[0] - log_sigma[D // 2]
        schatten4 = torch.mean(sigma_sq ** 2) / (torch.mean(sigma_sq) ** 2 + eps)
        eye_D = torch.eye(D, device=dev, dtype=dt)
        isometry_dev = torch.sum((J_depth.T @ J_depth - eye_D) ** 2) / float(D)

        # --- 39..44: Mozer Recirculation & GeneRec Plasticity ---
        m_alpha = alpha_eff if alpha_eff is not None else torch.tensor(0.15, device=dev, dtype=dt)
        if h_bu_d is not None and z_prev_s is not None:
            bu_td_ortho = torch.abs(F.cosine_similarity(h_bu_d.unsqueeze(0), z_prev_s.unsqueeze(0)).squeeze(0))
        else:
            bu_td_ortho = torch.tensor(0.15, device=dev, dtype=dt)

        if h_bu_d is not None and h_dest_mixed is not None:
            recirc_innov = torch.linalg.vector_norm(h_dest_mixed - h_bu_d) / (
                torch.sqrt(torch.sum(h_bu_d ** 2) + eps)
            )
        else:
            recirc_innov = torch.tensor(0.15, device=dev, dtype=dt)

        g_surp = generec_surprise if generec_surprise is not None else torch.tensor(0.15, device=dev, dtype=dt)
        g_sym = generec_sym if generec_sym is not None else torch.tensor(0.70, device=dev, dtype=dt)
        v_crit = float(D) / (2.0 * math.pi * math.e)
        inh_err = torch.abs(v_t - v_crit) / v_crit

        # --- 45..49: Higher-Order Invariants ---
        tsallis2 = (1.0 - torch.sum(sigma_bar ** 2)) / max(1.0 - 1.0 / float(D), eps)
        v1 = h_t - h_prev_time
        v2 = h_prev_time - h_prev2
        turn_cos = torch.sum(v1 * v2) / torch.sqrt(torch.sum(v1 ** 2) * torch.sum(v2 ** 2) + eps ** 2)
        tortuosity = torch.acos(torch.clamp(turn_cos, -0.999, 0.999)) / math.pi

        if T_seq >= 2:
            chan_var = torch.var(h_seq, dim=0, unbiased=False) + eps
            chan_iso = torch.std(chan_var, unbiased=False) / (torch.mean(chan_var) + eps)
        else:
            chan_iso = torch.tensor(0.35, device=dev, dtype=dt)

        sym_div_rate = torch.trace(J_temp_eff) / float(D)
        depth_temp_gap = torch.abs(log_sigma[0] - log_sigma_teff[0])

        metrics = torch.stack([
            # 0..16
            torch.sum(log_sigma),
            log_sigma[0],
            birkhoff,
            trace_J_sq / float(D),
            4.0 * attn_H * (1.0 - attn_H) * geom_mean_sigma,
            torch.mean(1.0 / sigma_sq),
            trace_J_sq / (sigma_1 ** 2 + eps),
            torch.mean(sigma_sq_temp),
            torch.mean((log_sigma - log_sigma[0]) ** 2),
            v_kf,
            ricci,
            2.0 * torch.sum(log_sigma),
            (sigma_1 - sigma_2) / (sigma_1 + eps),
            riem_vol_temp,
            eff_rank,
            lcp,
            hill_mle,
            # 17..22
            num_abscissa,
            skew_ratio,
            henrici,
            d_ky,
            signed_tr2,
            jt_jd_align,
            # 23..30
            ke_ratio,
            branching,
            ac_decay,
            kurtosis,
            spatial_spec_ent,
            shell_stab,
            smooth_jerk,
            ais_r2,
            # 31..38
            head_jsd,
            horizon_bal,
            renyi2,
            res_upd_ratio,
            blackboard_cos,
            bulk_gap,
            schatten4,
            isometry_dev,
            # 39..44
            m_alpha,
            bu_td_ortho,
            recirc_innov,
            g_surp,
            g_sym,
            inh_err,
            # 45..49
            tsallis2,
            tortuosity,
            chan_iso,
            sym_div_rate,
            depth_temp_gap,
        ])
        return metrics


class PCGradAdjointOptimizer:
    """
    Vectorized bottleneck PCGrad:
    1. Detach bottleneck tensors from the Transformer computational graph.
    2. Differentiate K objectives on the smaller bottleneck subgraph.
    3. Apply vectorized PCGrad orthogonal conflict projection on GPU.
    4. Execute ONE unified backward pass through the Transformer graph.
    """

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def project_and_merge(self, task_grads: List[torch.Tensor]) -> torch.Tensor:
        """Vectorized PCGrad conflict removal across K flattened gradient vectors."""
        K = len(task_grads)
        if K == 1:
            return task_grads[0]
        G = torch.stack(task_grads, dim=0)  # [K, M]
        proj = G.clone()
        norms_sq = (G * G).sum(dim=1) + self.eps
        order = torch.randperm(K, device=G.device).tolist()
        arange_k = torch.arange(K, device=G.device)

        for j in order:
            gj = G[j]
            denom = norms_sq[j]
            dots = proj @ gj
            mask = (dots < 0.0) & (arange_k != j) & (denom > 2.0 * self.eps)
            coeff = (mask.to(G.dtype) * (dots / denom)).unsqueeze(1)
            proj = proj - coeff * gj.unsqueeze(0)

        return proj.sum(dim=0)

    def step_backward(
        self,
        bottlenecks: List[torch.Tensor],
        compute_per_metric_losses,
        weight: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute criticality metrics & PCGrad-projected adjoint backward pass.
        Uses vectorized jacrev over the detached bottleneck subgraph when supported,
        with clean fallback to per-loss autograd.grad.
        Returns: (metrics_detached [50], total_crit_loss_scalar_detached)
        """
        leaves = [b.detach().requires_grad_(True) for b in bottlenecks]
        shapes = [l.shape for l in leaves]
        numels = [l.numel() for l in leaves]

        # Compute metrics once for logging + loss scalar sum
        metrics, per_metric_losses = compute_per_metric_losses(*leaves)
        K = len(per_metric_losses)

        if K > 1:
            try:
                def loss_vec_fn(*xs):
                    _, ls = compute_per_metric_losses(*xs)
                    return torch.stack(ls)

                # jacrev computes [K, *shape_i] in a single vectorized reverse-mode pass
                jac_tuple = jacrev(loss_vec_fn, argnums=tuple(range(len(leaves))))(*leaves)
                flat_grads = list(torch.cat([j.reshape(K, -1) for j in jac_tuple], dim=1).unbind(0))
            except (RuntimeError, NotImplementedError):
                flat_grads = []
        else:
            flat_grads = []

        if not flat_grads:
            for k in range(K):
                grads_k = torch.autograd.grad(
                    per_metric_losses[k],
                    leaves,
                    retain_graph=(k < K - 1),
                    allow_unused=True,
                )
                flat_k = torch.cat([
                    (g if g is not None else torch.zeros(shapes[idx], device=leaves[idx].device, dtype=leaves[idx].dtype)).reshape(-1)
                    for idx, g in enumerate(grads_k)
                ])
                flat_grads.append(flat_k)

        merged_flat = self.project_and_merge(flat_grads) * weight

        out_grads: List[torch.Tensor] = []
        offset = 0
        for b, n, shp in zip(bottlenecks, numels, shapes):
            g_slice = merged_flat[offset : offset + n].view(shp)
            out_grads.append(g_slice)
            offset += n

        active_tensors = [b for b in bottlenecks if b.requires_grad]
        active_grads = [g for b, g in zip(bottlenecks, out_grads) if b.requires_grad]
        if active_tensors:
            torch.autograd.backward(active_tensors, active_grads)

        total_loss = sum(l.detach() for l in per_metric_losses)
        return metrics.detach(), total_loss


class CriticalityEngine:
    """
    Extracts exact depth-wise & temporal-recurrent Jacobians, per-head attention maps,
    hidden-state trajectories, and Recirculation/GeneRec state tensors for all 50 metrics.
    """

    def __init__(self, d_model: int, eps: float = 1e-5, *, targets=None, objectives: int = 50,
                 aligned=False, profile=None, carry_history=False, objective_set="all50"):
        self.d_model = d_model
        self.eps = eps
        self.calc = SymmetricCriticalityMetrics(d_model=d_model, eps=eps)
        self.pcgrad = PCGradAdjointOptimizer(eps=eps)
        if objectives not in (17, 50):
            raise ValueError("Expected 17 or 50 objectives")
        from .objectives import objective_indices
        self.objectives = objectives
        self.objective_set = objective_set
        self.training_indices = objective_indices(objective_set,objectives)
        self.aligned = aligned or profile is not None
        if carry_history and not self.aligned:
            raise ValueError("A carried prefix requires matched probes")
        self.carry_history = carry_history
        self.profile = profile
        if profile is not None:
            if targets is not None or objectives != 50:
                raise ValueError("The calibration profile already defines all 50 targets")
            profile.validate(d_model)
            targets = profile.center
        self.targets = None
        if targets is not None:
            vector = torch.as_tensor(targets, dtype=torch.float32)
            if vector.shape != (len(METRIC_NAMES),) or not torch.isfinite(vector).all():
                raise ValueError("Expected exactly 50 finite targets")
            self.targets = vector.detach().clone()

    def extract_bottlenecks(
        self,
        model: LiquidRecirculatingTransformer,
        x: torch.Tensor,
        layer_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = x.shape[:2]
        assert T >= 2, "Need T >= 2 to compute temporal Jacobian & Koopman-Fisher velocity"
        r = model.cfg.recirculation
        if layer_idx is None:
            layer_idx = r.source_layer if r.enabled else model.n_layers - 1

        if self.carry_history:
            if layer_idx!=r.source_layer:
                raise ValueError("Held-prefix probes must score the recurrent source")
            from .monitor import causal_bottlenecks
            return causal_bottlenecks(model,self,x)

        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            return self._extract_bottlenecks_impl(model, x, layer_idx=layer_idx)

    def _extract_bottlenecks_impl(
        self,
        model: LiquidRecirculatingTransformer,
        x: torch.Tensor,
        layer_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = x.shape[:2]
        r = model.cfg.recirculation
        if layer_idx is None:
            layer_idx = r.source_layer if r.enabled else model.n_layers - 1

        outcome = None
        if self.aligned:
            if T != 9:
                raise ValueError("Matched probes require 8 inputs plus the observed next exposure")
            outcome, x = x[:1, -1:], x[:, :-1]
            T -= 1
        preds, traces = model(x[:1], return_traces=True)
        with torch.no_grad():
            if len(traces.h_layers) > 0:
                h_seq_ref = traces.h_layers[-1][0]
            else:
                h_seq_ref = model.encode_inputs(x[:1])[0]
            h_ref_var = torch.var(h_seq_ref, dim=0, unbiased=False) + self.eps

        h_all = model.encode_inputs(x[:1])[:1]
        pos_p = T - 1
        window = model.cfg.transformer.max_cache_len

        if not r.enabled:
            h_cur = h_all
            for idx in range(layer_idx):
                h_cur, _, _ = model.layers[idx](h_cur, pos_offset=0, max_cache_len=window)
            h_in_layer = h_cur
        else:
            d, s = r.dest_layer, r.source_layer
            if layer_idx < d:
                h_cur = h_all
                for idx in range(layer_idx):
                    h_cur, _, _ = model.layers[idx](h_cur, pos_offset=0, max_cache_len=window)
                h_in_layer = h_cur
            elif layer_idx <= s:
                h_cur = traces.h_dest_mixed[:1]
                for idx in range(d, layer_idx):
                    h_cur, _, _ = model.layers[idx](h_cur, pos_offset=0, max_cache_len=window)
                h_in_layer = h_cur
            else:
                h_cur = traces.h_src[:1]
                for idx in range(s + 1, layer_idx):
                    h_cur, _, _ = model.layers[idx](h_cur, pos_offset=0, max_cache_len=window)
                h_in_layer = h_cur

        target_layer = model.layers[min(layer_idx, model.n_layers - 1)]
        _, kv_depth_pref, _ = target_layer(
            h_in_layer[:, :pos_p, :], past_kv=None, pos_offset=0, max_cache_len=window
        )

        def depth_map(x_p: torch.Tensor) -> torch.Tensor:
            out_mod, _, _ = target_layer(
                x_p.view(1, 1, self.d_model), past_kv=kv_depth_pref,
                pos_offset=pos_p, max_cache_len=window
            )
            return out_mod[0, 0]

        J_depth = jacrev(depth_map)(h_in_layer[0, pos_p])
        extra = {}
        if self.aligned:
            past = tuple(k[:, :, :-1] for k in kv_depth_pref)
            def prior(h):
                return target_layer(h.view(1, 1, -1), past_kv=past,
                                    pos_offset=pos_p-1, max_cache_len=window)[0][0,0]
            j_prev = jacrev(prior)(h_in_layer[0, pos_p - 1])
            extra["preceding_log_stretch"] = symmetric_singular_spectrum(j_prev,self.eps)[1][0]
        h_in_layer_t = h_in_layer[0, pos_p]
        h_out_layer_t = depth_map(h_in_layer_t)

        if r.enabled and traces.h_pre_dest is not None and traces.h_src is not None:
            d, s = r.dest_layer, r.source_layer
            h_bu_last = traces.h_pre_dest[:1, pos_p : pos_p + 1, :]
            z_prev_last = traces.h_src[:1, pos_p - 1 : pos_p, :]

            kv_prefix: List = [None] * model.n_layers
            if pos_p > 0:
                h_ctx = traces.h_dest_mixed[:1, :pos_p, :]
                for l_idx in range(d, s + 1):
                    h_ctx, kv_l, _ = model.layers[l_idx](
                        h_ctx, past_kv=None, pos_offset=0, max_cache_len=window
                    )
                    kv_prefix[l_idx] = kv_l

            def temporal_map(z_prev_vec: torch.Tensor) -> torch.Tensor:
                z_in = z_prev_vec.view(1, 1, self.d_model)
                h_mixed, _ = model.recirc_gate(h_bu_last, z_in, step_idx=pos_p)
                h_c = h_mixed
                for l_idx in range(d, s + 1):
                    h_c, _, _ = model.layers[l_idx](
                        h_c, past_kv=kv_prefix[l_idx], pos_offset=pos_p, max_cache_len=window
                    )
                return h_c[0, 0]

            J_temp = jacrev(temporal_map)(z_prev_last[0, 0])
            h_seq = traces.h_src[0]
            h_bu_d = traces.h_pre_dest[0, pos_p]
            h_dest_mixed = traces.h_dest_mixed[0, pos_p]
            z_prev_s = traces.h_src[0, pos_p - 1]
            _, alpha_eff = model.recirc_gate(h_bu_last, z_prev_last, step_idx=pos_p)
        else:
            def non_recirc_step(x_prev_vec: torch.Tensor) -> torch.Tensor:
                X_mod = torch.cat(
                    [h_in_layer[:, : pos_p - 1, :], x_prev_vec.view(1, 1, self.d_model), h_in_layer[:, pos_p:, :]],
                    dim=1,
                )
                out_mod, _, _ = target_layer(X_mod, pos_offset=0, max_cache_len=window)
                return out_mod[0, pos_p]

            J_temp = jacrev(non_recirc_step)(h_in_layer[0, pos_p - 1])
            h_seq = traces.h_layers[-1][0]
            h_bu_d = h_seq[pos_p]
            h_dest_mixed = h_seq[pos_p]
            z_prev_s = h_seq[pos_p - 1]
            alpha_eff = torch.tensor(0.0, device=x.device)

        if len(traces.last_attns) > 0:
            # traces.last_attns items have shape [B, H, T]
            a_heads = torch.stack([a[0] for a in traces.last_attns], dim=0).mean(dim=0)
        else:
            H = model.cfg.transformer.n_heads
            a_heads = torch.full((H, T), 1.0 / float(T), device=x.device)

        # GeneRec surprise & symmetry snapshot (differentiable w.r.t. h_src / coupler if active)
        if model.generec_coupler is not None and model.cfg.generec.enabled and traces.h_src is not None and T >= 2:
            if model.mode == "continuous":
                if self.aligned:
                    # Exactly the final prediction versus the next observation.
                    # The held-out exposure never enters the forecast or hidden state.
                    outcome_delta = model.outcome_error(outcome,preds[:,-1:])[:1]
                    h_s_m = traces.h_src[:1, -1:, :]
                else:
                    outcome_delta = model.outcome_error(x[:1, 1:, :], preds[:, :-1, :])[:1]
                    h_s_m = traces.h_src[:1, :-1, :]
                h_s_p = model.generec_coupler.clamp_plus_source(h_s_m, outcome_delta)
                g_surp = torch.linalg.vector_norm(h_s_p - h_s_m) / (
                    torch.sqrt(torch.sum(h_s_m ** 2) + self.eps)
                )
                w_td = model.generec_coupler.topdown_proj.weight.flatten()
                w_bu_t = model.unembed.weight.t().detach().flatten()
                g_sym = F.cosine_similarity(w_td.unsqueeze(0), w_bu_t.unsqueeze(0)).squeeze(0)
            else:
                g_surp = torch.tensor(0.15, device=x.device)
                g_sym = torch.tensor(0.70, device=x.device)
        else:
            g_surp = torch.tensor(0.0, device=x.device)
            g_sym = torch.tensor(0.0, device=x.device)

        return {
            "J_depth": J_depth,
            "J_temp": J_temp,
            "a_heads": a_heads,
            "h_seq": h_seq,
            "h_ref_var": h_ref_var,
            "h_bu_d": h_bu_d,
            "h_dest_mixed": h_dest_mixed,
            "z_prev_s": z_prev_s,
            "h_in_layer_t": h_in_layer_t,
            "h_out_layer_t": h_out_layer_t,
            "alpha_eff": alpha_eff,
            "generec_surprise": g_surp,
            "generec_sym": g_sym,
            **extra,
        }

    def _compute_from_dict(
        self,
        b: Dict[str, torch.Tensor],
        quantile_floor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_seq = b["h_seq"]
        return self.calc.compute(
            J_depth=b["J_depth"],
            J_temp=b["J_temp"],
            a_i=b["a_heads"].mean(dim=0),
            h_t=h_seq[-1],
            h_prev_time=h_seq[-2],
            h_ref_var=b["h_ref_var"],
            a_heads=b["a_heads"],
            h_seq=h_seq,
            h_bu_d=b["h_bu_d"],
            h_dest_mixed=b["h_dest_mixed"],
            z_prev_s=b["z_prev_s"],
            h_in_layer_t=b["h_in_layer_t"],
            h_out_layer_t=b["h_out_layer_t"],
            alpha_eff=b["alpha_eff"],
            generec_surprise=b["generec_surprise"],
            generec_sym=b["generec_sym"],
            quantile_floor=quantile_floor,
            preceding_log_stretch=b.get("preceding_log_stretch"),
        )

    def evaluate_metrics(
        self,
        model: LiquidRecirculatingTransformer,
        x: torch.Tensor,
        create_graph: bool = False,
    ) -> torch.Tensor:
        # The instrumented streaming path uses jacrev inside no_grad and
        # disables train-time kernel choices for deployed measurements.
        with torch.set_grad_enabled(create_graph or not self.carry_history):
            b = self.extract_bottlenecks(model, x)
            m = self._compute_from_dict(b)
        return m if create_graph else m.detach()

    def backward_pcgrad_criticality(
        self,
        model: LiquidRecirculatingTransformer,
        x: torch.Tensor,
        weight: float = 1.0,
        active_indices: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, float]:
        """
        Record all measurements. Only selected losses enter gradient projection.
        """
        b = self.extract_bottlenecks(model, x)
        keys = [
            "J_depth", "J_temp", "a_heads", "h_seq", "h_bu_d",
            "h_dest_mixed", "z_prev_s", "h_in_layer_t", "h_out_layer_t",
            "alpha_eff", "generec_surprise", "generec_sym",
        ]
        if self.aligned:
            keys.append("preceding_log_stretch")
        bottleneck_list = [b[k] for k in keys]
        h_ref_var = b["h_ref_var"]
        with torch.no_grad():
            ht_c = b["h_seq"][-1] - b["h_seq"][-1].mean()
            q_floor = torch.quantile(torch.abs(ht_c), 0.10) + 1e-3

        targets = (self.calc.default_targets(x.device) if self.targets is None
                   else self.targets.to(x.device))
        scales = self.calc.metric_scales(x.device)
        from .objectives import objective_indices
        indices = list(self.training_indices if active_indices is None else
                       objective_indices(self.objective_set,self.objectives,active_indices))
        if model.cfg.transformer.max_cache_len == 1:
            # A single visible key has probability one, independent of Q and K.
            indices = [i for i in indices if i not in (4, 31, 32, 33)]
        if model.recirc_gate is None:
            indices = [i for i in indices if i not in (39, 40, 41)]
        if model.generec_coupler is None:
            indices = [i for i in indices if i not in (42, 43)]
        if not indices:
            raise ValueError("No active objectives for this configuration")

        bounds = self.profile.tensors(x.device) if self.profile is not None else None

        picked = (torch.tensor(indices,device=x.device,dtype=torch.long)
                  if bounds is not None and indices!=list(range(50)) else None)

        def per_metric_fn(*leaves):
            lmap = dict(zip(keys, leaves))
            lmap["h_ref_var"] = h_ref_var
            ms = self._compute_from_dict(lmap, quantile_floor=q_floor)
            if bounds is None:
                losses = [((ms[idx] - targets[idx]) / scales[idx]) ** 2 for idx in indices]
            else:
                lo,hi,width,weights = bounds
                # Select before the loss, so omitted measurements do not
                # participate in clipping, centring or gradient projection.
                if picked is not None:
                    selected,center,lo,hi,width,weights = (
                        v.index_select(0,picked) for v in (ms,targets,lo,hi,width,weights))
                else:
                    selected,center=ms,targets
                outside = (selected-selected.clamp(lo,hi))/width
                # A robust penalty beyond the reference interval plus mild
                # pull toward a jointly attained center. Linked rows share
                # one weight. No values are clipped for logging or evaluation.
                central = (selected-center)/width
                all_losses = weights * ((1+outside.square()).sqrt()-1
                                      + .05*((1+central.square()).sqrt()-1))
                losses = list(all_losses.unbind())
            return ms, losses

        ms_det, loss_val = self.pcgrad.step_backward(
            bottleneck_list,
            per_metric_fn,
            weight=weight,
        )
        return ms_det, float(loss_val.item())
