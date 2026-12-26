"""
Unified 3-Phase Trainer & 6,000-Step Autoregressive Inference Monitor.

Phases:
- Phase 1: Topological Criticality Burn-in via Symmetric Eigvalsh Bypass & O(1) Adjoint PCGrad
- Phase 2: Perturbed Multi-Step Student Forcing + 2nd-Order Sobolev & Invariant-Measure Loss
           + GeneRec Minus/Plus Settling + Gentle Criticality Anchoring
- Phase 3: 6,000-Step Closed-Loop Autoregressive Inference using Exact Rolling KV-Cache
           & Recirculation, logging all 50 criticality diagnostics
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np
import torch
import torch.optim as optim

from .accelerate import TrainingStep, CachedStep
from .monitor import Snapshot, score_snapshot
from .model import LiquidRecirculatingTransformer
from .criticality import CriticalityEngine
from .physics import SobolevAttractorLoss


@dataclass
class PhaseLogs:
    burn_in_metrics: List[np.ndarray] = field(default_factory=list)
    burn_in_loss: List[float] = field(default_factory=list)
    burn_in_steps: List[int] = field(default_factory=list)
    burn_in_probe: List[str] = field(default_factory=list)
    warmup_steps: List[int] = field(default_factory=list)
    warmup_loss: List[float] = field(default_factory=list)
    train_steps: List[int] = field(default_factory=list)
    train_metrics: List[np.ndarray] = field(default_factory=list)
    train_task_loss: List[float] = field(default_factory=list)
    train_generec_loss: List[float] = field(default_factory=list)
    anchor_steps: List[int] = field(default_factory=list)
    anchor_loss: List[float] = field(default_factory=list)
    inference_metrics: List[np.ndarray] = field(default_factory=list)
    inference_legacy_divergent: List[np.ndarray] = field(default_factory=list)
    inference_steps: List[int] = field(default_factory=list)
    replay_max_abs_errors: List[float] = field(default_factory=list)


def as_trajectories(data: torch.Tensor) -> torch.Tensor:
    if data.ndim == 2:
        data = data.unsqueeze(0)
    if data.ndim != 3 or data.size(0) < 1 or data.size(1) < 2:
        raise ValueError("Expected [T, D] or [N, T, D] with at least two states")
    return data


def sample_windows(data: torch.Tensor, batch_size: int, length: int,
                   generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample contiguous windows without joining independent trajectories."""
    data = as_trajectories(data)
    n_series, steps, _ = data.shape
    if not 1 <= length <= steps:
        raise ValueError(f"Requested {length} states from a trajectory of length {steps}")
    series = torch.randint(n_series, (batch_size, 1), device=data.device, generator=generator)
    start = torch.randint(steps - length + 1, (batch_size, 1), device=data.device, generator=generator)
    offsets = torch.arange(length, device=data.device)
    return data[series, start + offsets]


def calibrate_continuous_model(
    model: LiquidRecirculatingTransformer,
    train_traj: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute training stats, differencing only within each trajectory."""
    with torch.no_grad():
        data = as_trajectories(train_traj)
        dims = (0, 1, 2) if model.ring else (0, 1)
        state_mean = data.mean(dim=dims).expand(data.size(-1))
        state_std = data.std(dim=dims, unbiased=False).expand(data.size(-1))
        dx = data.diff(dim=1) / model.cfg.transformer.dt
        dx_std = dx.std(dim=dims, unbiased=False).expand(data.size(-1))
        model.cont_encoder.set_calibration(state_mean, state_std, dx_std)
        if model.generec_coupler is not None:
            model.generec_coupler.init_symmetric_to(model.unembed.weight)
    return state_mean, state_std, dx_std


def run_phase1_burn_in(
    model: LiquidRecirculatingTransformer,
    crit_engine: CriticalityEngine,
    train_traj: torch.Tensor,
    n_steps: int = 350,
    seq_len: int = 24,
    lr: float = 1e-3,
    log_every: int = 5,
    logs: Optional[PhaseLogs] = None,
    generator: Optional[torch.Generator] = None,
    real_only: bool = False,
) -> PhaseLogs:
    """
    Phase 1: Topological Criticality Burn-in using O(1) Adjoint Bottleneck PCGrad.
    Uses a mixture of Gaussian noise manifolds and real trajectory segments so the
    calibrated continuous encoder & recurrent trunk align simultaneously.
    """
    if logs is None:
        logs = PhaseLogs()
    device = train_traj.device
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()

    state_mean = model.cont_encoder.state_mean
    state_std = model.cont_encoder.state_std

    for step in range(n_steps):
        opt.zero_grad()
        noise_probe = not real_only and step % 2 == 0
        if noise_probe:
            # Trajectory-scale random manifold probe
            probe = state_mean + state_std * torch.randn(
                1, seq_len, train_traj.size(-1), device=device, generator=generator
            )
        else:
            probe = sample_windows(train_traj, 1, seq_len, generator)

        ms, loss_val = crit_engine.backward_pcgrad_criticality(
            model, probe, weight=model.cfg.criticality.burn_in_weight
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

        if step % log_every == 0 or step == n_steps - 1:
            logs.burn_in_metrics.append(ms.cpu().numpy())
            logs.burn_in_loss.append(loss_val)
            logs.burn_in_steps.append(step + 1)
            logs.burn_in_probe.append("gaussian" if noise_probe else "trajectory")

    return logs


def _anchored_gradients(model, engine, probe, fraction):
    """Add a PCGrad direction scaled against the actual task gradient.

    A small increment loss and the fifty normalized objectives can differ in
    magnitude by many orders. Bound the auxiliary gradient as a fraction of
    the supervised norm, before clipping the combined gradient.
    """
    params = list(model.parameters())
    supervised = [p.grad for p in params]
    for p in params:
        p.grad = None
    metrics, loss = engine.backward_pcgrad_criticality(model, probe)
    norm = lambda gs: torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in gs if g is not None])
    )
    gain = fraction * norm(supervised) / norm([p.grad for p in params]).clamp_min(1e-12)
    for p, g in zip(params, supervised):
        auxiliary = p.grad
        p.grad = g
        if auxiliary is not None:
            addition = auxiliary * gain
            p.grad = addition if g is None else g + addition
    return metrics, loss


@torch.no_grad()
def perturbed_windows(windows, context_len, state_std, magnitude, advance, generator=None):
    """Generate matched training futures from perturbed starting points.

    The simulator callback is for data augmentation only. No error against a
    clean, unperturbed continuation is assigned to a perturbed initial value.
    """
    if magnitude <= 0:
        return windows
    if advance is None:
        raise ValueError("Perturbed starts require a training-data advance function")
    batch = windows.clone()
    x = batch[:, context_len - 1]
    x.add_(magnitude * state_std * torch.randn(x.shape, device=x.device, generator=generator))
    for i in range(context_len, batch.size(1)):
        x = advance(x)
        batch[:, i] = x
    return batch


def run_phase2_training(
    model: LiquidRecirculatingTransformer,
    crit_engine: Optional[CriticalityEngine],
    train_traj: torch.Tensor,
    n_steps: int = 350,
    warmup_steps: int = 150,
    context_len: int = 20,
    rollout_steps: int = 12,
    batch_size: int = 32,
    lr: float = 8e-4,
    perturb_std: float = 0.0,
    crit_every: int = 10,
    log_every: int = 10,
    logs: Optional[PhaseLogs] = None,
    *,
    warmup_lr: float = 2e-3,
    generator: Optional[torch.Generator] = None,
    advance: Optional[Callable] = None,
    capture: bool = False,
    progress: Optional[Callable] = None,
    supervised_second_stage: bool = False,
) -> PhaseLogs:
    """Learn teacher-forced increments, then differentiate through free runs.

    Windows are sampled from a single path at a time. The first stage can
    also be run on its own as the teacher-forced MSE control.
    """
    if context_len < 2 or rollout_steps < 1 or min(log_every, crit_every) < 1:
        raise ValueError("Invalid sequence length or logging interval")
    if model.cfg.recirculation.enabled and model.cfg.recirculation.block_size != 1:
        raise ValueError("Use exact token recurrence for rollout training")
    logs = logs or PhaseLogs()
    device = train_traj.device
    use_generec = model.generec_coupler is not None
    state_std = model.cont_encoder.state_std
    dt = model.cfg.transformer.dt
    scale = dt * model.cont_encoder.dx_std
    objective = SobolevAttractorLoss(
        state_std, model.cont_encoder.dx_std, dt=dt, w_vf=1., w_pos=12.,
        w_vel=0.2, w_acc=0.05, w_energy=0.5, w_moments=0.4, w_spatial_corr=0.3,
    ).to(device)
    model.train()

    def settling(traces, pred, target):
        if not use_generec:
            return pred.new_zeros(())
        loss, _ = model.compute_generec_settling_loss(
            traces, pred, target, diagnostics=False
        )
        return 0.10 * loss

    def supervised(batch):
        p, trace = model(batch[:, :-1], return_traces=use_generec)
        y = batch[:, 1:]
        return ((p - y) / scale).square().mean(), settling(trace, p, y)

    def free_run(batch):
        # The last input may have been perturbed. Do not use it as a clean
        # label for the preceding token's supervised or GeneRec loss.
        context = batch[:, :context_len - 1]
        p, trace, state = model(context, return_traces=use_generec, return_state=True)
        current = batch[:, context_len - 1:context_len]
        predicted = []
        for _ in range(rollout_steps):
            current, state, _ = model.step(current, state)
            predicted.append(current)
        forecast = torch.cat(predicted, dim=1)
        previous = torch.cat((batch[:, context_len - 1:context_len], forecast[:, :-1]), dim=1)
        loss, _ = objective(
            forecast, batch[:, context_len:], prev_x=previous,
            target_prev=batch[:, context_len - 1:-1], diagnostics=False,
        )
        if context_len > 2:
            loss = loss + 0.25 * ((p[:, :-1] - context[:, 1:]) / scale).square().mean()
        # Only unperturbed context steps are clamped. The final plus-phase
        # discrepancy is zero when its outcome is not known.
        last_target = p[:, -1:].detach() if perturb_std else batch[:, context_len - 1:context_len]
        label = torch.cat((context[:, 1:], last_target), dim=1)
        return loss, settling(trace, p, label)

    for stage, count, length, rate, fn in (
        ("teacher", warmup_steps, context_len + 1, warmup_lr, supervised),
        ("rollout", n_steps, context_len + rollout_steps, lr,
         supervised if supervised_second_stage else free_run),
    ):
        if count < 1:
            continue
        opt = optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4, fused=device.type == "cuda")
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=count, eta_min=rate * 0.01)
        example = sample_windows(train_traj, batch_size, length, generator)
        step_fn = TrainingStep(model, fn, example, capture=capture)
        for step in range(count):
            batch = sample_windows(train_traj, batch_size, length, generator)
            probe = batch[:1, :context_len]
            if stage == "rollout" and perturb_std > 0 and not supervised_second_stage:
                magnitude = perturb_std * min(1., (step + 1) / (0.4 * count))
                batch = perturbed_windows(batch, context_len, state_std, magnitude, advance, generator)
            opt.zero_grad(set_to_none=True)
            task_loss, gene_loss = step_fn(batch)
            ms = None
            weight = model.cfg.criticality.task_crit_weight
            if (stage == "rollout" and crit_engine is not None and model.cfg.criticality.enabled
                    and weight > 0 and step % crit_every == 0):
                ms, crit_loss = _anchored_gradients(model, crit_engine, probe, weight)
                logs.anchor_steps.append(step + 1)
                logs.anchor_loss.append(crit_loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            if step % log_every == 0 or step == count - 1:
                value = float(task_loss.item())
                if stage == "teacher":
                    logs.warmup_loss.append(value)
                    logs.warmup_steps.append(step + 1)
                else:
                    if ms is None and crit_engine is not None:
                        ms = crit_engine.evaluate_metrics(model, probe)
                    if ms is not None:
                        logs.train_metrics.append(ms.detach().cpu().numpy())
                    logs.train_steps.append(step + 1)
                    logs.train_task_loss.append(value)
                    logs.train_generec_loss.append(float(gene_loss.item()))
                if progress:
                    progress(stage, step + 1, count, value)
        del step_fn
    return logs


@torch.no_grad()
def closed_loop(
    model: LiquidRecirculatingTransformer,
    seed: torch.Tensor,
    horizon: int,
    *,
    probe_every: int = 0,
    capture: bool = False,
    progress: Optional[Callable] = None,
):
    """Forecast solely from a [batch, observed time, sites] prefix.

    This function receives neither simulator nor reference future. Diagnostics
    retain snapshots without nudging any activation or changing the weights.
    """
    if seed.ndim != 3 or seed.size(1) < 1 or horizon < 1:
        raise ValueError("Expected [B, T, D] with T >= 1 and a positive horizon")
    if probe_every and seed.size(1) < 2:
        raise ValueError("Need at least two observed states for a temporal probe")
    if probe_every and not model.cfg.transformer.use_attention:
        raise ValueError("Attention-based diagnostics are undefined for the MLP control")
    if model.cfg.recirculation.enabled and model.cfg.recirculation.block_size != 1:
        raise ValueError("Use exact token recurrence for evaluation")
    model.eval()
    batch, observed, sites = seed.shape
    state = model.init_state(batch, device=seed.device)
    history = deque(maxlen=max(2, model.cfg.transformer.max_cache_len))
    snapshots = []
    predictions = seed.new_empty(batch, horizon, sites)
    previous_input = None
    for t in range(observed - 1):
        _, state, info = model.step(seed[:, t:t+1], state)
        if probe_every:
            history.append(info["h_src"][0, 0].clone())
            previous_input = info["h_in"][0, 0].clone()
    current = seed[:, -1:]
    fast = None
    for index in range(horizon):
        step = index + 1
        record = probe_every and (step == 1 or step % probe_every == 0 or step == horizon)
        if record:
            y, next_state, info = model.step(current, state, return_attn=True)
        elif (capture and current.is_cuda and model.cfg.transformer.use_rope
              and state.step_idx >= model.cfg.transformer.max_cache_len):
            if fast is None:
                fast = CachedStep(model, current, state)
            y, next_state, info = fast(current, state)
        else:
            y, next_state, info = model.step(current, state)
        predictions[:, index] = y[:, 0]
        if probe_every:
            history.append(info["h_src"][0, 0].clone())
            if record:
                snapshots.append(Snapshot.capture(
                    step, state, current, y, info, history, previous_input,
                ))
            previous_input = info["h_in"][0, 0].clone()
        current, state = y, next_state
        if step % 1000 == 0 or step == horizon:
            if not torch.isfinite(predictions[:, max(0, step - 1000):step]).all():
                raise FloatingPointError(f"Non-finite forecast at or before step {step}")
            if progress:
                progress(step)
    return predictions, snapshots


@torch.no_grad()
def score_snapshots(model, engine, snapshots, logs=None, diagnostic_advance=None):
    """Evaluate captured states only after the free run.

    Without a diagnostic continuation, the outcome-dependent surprise metric
    is unavailable and recorded as NaN for a model with a GeneRec coupler.
    """
    logs = logs or PhaseLogs()
    if not snapshots:
        return logs
    references = [None] * len(snapshots)
    if diagnostic_advance is not None and model.generec_coupler is not None:
        inputs = torch.cat([s.x for s in snapshots], dim=0)
        references = diagnostic_advance(inputs).split(1)
    for snap, reference in zip(snapshots, references):
        metrics, legacy, err = score_snapshot(model, engine, snap, reference)
        if not torch.isfinite(metrics).all() or not torch.isfinite(legacy).all():
            raise FloatingPointError(f"Non-finite diagnostic at step {snap.step}")
        if not torch.isfinite(err) or err > 5e-4:
            raise RuntimeError(f"Probe missed the live hidden state at step {snap.step}, error {err}")
        if reference is None and model.generec_coupler is not None:
            metrics[42] = float("nan")
        logs.inference_steps.append(snap.step)
        logs.inference_metrics.append(metrics.cpu().numpy())
        logs.inference_legacy_divergent.append(legacy.cpu().numpy())
        logs.replay_max_abs_errors.append(float(err))
    return logs


def run_phase3_autoregressive_inference(
    model: LiquidRecirculatingTransformer,
    crit_engine: Optional[CriticalityEngine],
    test_traj: torch.Tensor,
    context_len: int = 32,
    rollout_steps: int = 6000,
    eval_every: int = 100,
    logs: Optional[PhaseLogs] = None,
    *,
    diagnostic_advance: Optional[Callable] = None,
    capture: bool = False,
) -> Tuple[np.ndarray, np.ndarray, PhaseLogs]:
    """Compatibility entry point for one held-out trajectory."""
    if test_traj.ndim != 2 or len(test_traj) < context_len + rollout_steps:
        raise ValueError("Insufficient reference states for the requested rollout")
    pred, snapshots = closed_loop(
        model, test_traj[:context_len].unsqueeze(0), rollout_steps,
        probe_every=eval_every if crit_engine else 0, capture=capture,
    )
    logs = score_snapshots(model, crit_engine, snapshots, logs, diagnostic_advance)
    truth = test_traj[context_len:context_len + rollout_steps]
    return pred[0].cpu().numpy(), truth.cpu().numpy(), logs
