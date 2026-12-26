"""Reproducible model configurations, training and checkpoint I/O for Lorenz96."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .config import (LRTConfig, TransformerConfig, RecirculationConfig,
                     GeneRecConfig, CriticalityConfig)
from .criticality import CriticalityEngine
from .model import LiquidRecirculatingTransformer
from .physics import generate_lorenz96, lorenz96_rhs, rk4_step
from .trainer import (PhaseLogs, calibrate_continuous_model, run_phase1_burn_in,
                      run_phase2_training)


@dataclass(frozen=True)
class Protocol:
    sites: int = 64
    forcing: float = 8.0
    dt: float = 0.02
    train_paths: int = 2048
    train_states: int = 64
    train_spinup: int = 1000
    train_seed: int = 42
    test_seed: int = 777
    test_paths: int = 8
    test_spinup: int = 1500
    context: int = 16
    horizon: int = 6000
    probe_every: int = 50
    radius: int = 4
    window: int = 8
    width: int = 64
    burn_steps: int = 120
    teacher_steps: int = 2400
    student_steps: int = 360
    student_length: int = 12
    batch_size: int = 12
    teacher_lr: float = 0.002
    student_lr: float = 0.00010
    perturb_std: float = 0.035
    anchor_every: int = 12


# Recirculation, GeneRec, criticality training, multi-step training.
ARMS = {
    "lrt": (True, True, True, True),
    "no_feedback": (False, False, True, True),
    "teacher": (False, False, False, False),
    "no_criticality": (True, True, False, True),
    "no_generec": (True, False, True, True),
    "no_quadratics": (True, True, True, True),
    "current_only": (False, False, False, False),
    "whole_state": (True, True, True, True),
    "site_mlp": (False, False, False, False),
    "no_neighbors": (True, True, True, True),
    "no_skip": (True, True, True, True),
    "no_history": (True, True, True, True),
    "no_inhibition": (True, True, True, True),
    "no_settling": (True, True, True, True),
    "no_multistep": (True, True, True, True),
    "no_perturb": (True, True, True, True),
    "metrics17": (True, True, True, True),
    "no_burn": (True, True, True, True),
    "no_anchor": (True, True, True, True),
    "empirical": (True, True, True, True),
    "empirical_both": (True, True, True, True),
    "trajectory": (True, True, True, True),
    "trajectory_empirical": (True, True, True, True),
}

EMPIRICAL_ARMS = {"empirical", "empirical_both", "trajectory_empirical"}


def config_for(arm: str, protocol: Protocol) -> LRTConfig:
    recurrent, gene, critical, _ = ARMS[arm]
    # The whole-state control uses the inherited dense encoder/readout,
    # with the same training data, cache, schedule, and number of blocks.
    # Give its 64-dimensional output more width than a scalar site readout.
    global_token = arm == "whole_state"
    width = 2 * protocol.width if global_token else protocol.width
    radius = 0 if arm == "no_neighbors" else protocol.radius
    return LRTConfig(
        TransformerConfig(
            input_dim=protocol.sites, d_model=width, n_heads=4,
            d_mlp=width * 2, n_layers=2, dt=protocol.dt,
            ring_radius=None if global_token else radius,
            quadratic_features=not global_token and arm != "no_quadratics",
            max_cache_len=1 if arm in ("current_only", "no_history") else protocol.window,
            n_fourier_features=0, use_attention=arm != "site_mlp",
            use_euler_skip=arm != "no_skip",
        ),
        RecirculationConfig(
            enabled=recurrent, source_layer=1, dest_layer=0,
            mode="adaptive_vector", ramp_steps=2,
        ),
        GeneRecConfig(
            enabled=gene, inhibition_strength=0.0 if arm == "no_inhibition" else 0.15,
            settling_enabled=arm != "no_settling", alignment_weight=0.005,
            symmetry_weight=0.01,
        ),
        CriticalityConfig(enabled=critical, task_crit_weight=0.0 if arm == "no_anchor" else 0.02),
    )


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def training_data(spec: Protocol, device: torch.device):
    """Only simulation parameters and the training seed are used here."""
    return generate_lorenz96(
        n_steps=spec.train_states, dim=spec.sites, forcing=spec.forcing, dt=spec.dt,
        burn_steps=spec.train_spinup, batch_size=spec.train_paths,
        seed=spec.train_seed, device=device,
    )


def fit(arm, seed, spec, data, directory, capture=True, *, targets=None, observe=None):
    """Fit one prespecified arm. No test data or test statistics are accepted."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    device = data.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def log(*msg):
        print(f"[{arm} {seed}, {time.perf_counter()-started:.1f}s]", *msg, flush=True)

    cfg = config_for(arm, spec)
    torch.manual_seed(seed)
    model = LiquidRecirculatingTransformer(cfg).to(device)
    mu, sigma, deriv = calibrate_continuous_model(model, data)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"{params:,} parameters. Training mean {mu[0]:.5f}, SD {sigma[0]:.5f}, increment SD {spec.dt*deriv[0]:.5f}")
    metadata = {
        "arm": arm, "seed": seed, "protocol": asdict(spec), "config": asdict(cfg),
        "trainable_parameters": params, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "cuda_graphs": bool(capture and device.type == "cuda"),
        "training_mean": mu[0].item(), "training_std": sigma[0].item(),
        "training_increment_std": spec.dt * deriv[0].item(),
    }
    if (arm in EMPIRICAL_ARMS) != (targets is not None):
        raise ValueError("Supply frozen targets exactly for the empirical-target arms")
    count = 17 if arm == "metrics17" else 50
    engine = (CriticalityEngine(model.d_model, targets=targets, objectives=count)
              if cfg.criticality.enabled else None)
    burn_steps = spec.burn_steps if engine is not None and arm != "no_burn" else 0
    real_only = arm in ("trajectory", "trajectory_empirical")
    logs = PhaseLogs()
    if observe:
        observe("initial", model)
    if burn_steps:
        run_phase1_burn_in(
            model, engine, data, n_steps=burn_steps, seq_len=spec.window, logs=logs,
            generator=torch.Generator(device=device).manual_seed(seed + 10000),
            log_every=1, real_only=real_only,
        )
        log(f"Burn-in objective {logs.burn_in_loss[0]:.4f} -> {logs.burn_in_loss[-1]:.4f}")
    if observe:
        observe("after_burn", model)
    if arm in EMPIRICAL_ARMS and arm != "empirical_both":
        # Only change phase 1 in the factorial comparison.
        engine = CriticalityEngine(model.d_model)

    def report(stage, step, count, value):
        if step in (1, count) or (step - 1) % (300 if stage == "teacher" else 60) == 0:
            log(f"{stage} {step}/{count}, loss {value:.7f}")

    def advance(x):
        return rk4_step(lambda y: lorenz96_rhs(y, spec.forcing), x, spec.dt)

    multistep = ARMS[arm][3]
    # Equal counts of task optimizer updates across arms, including the teacher control.
    student = spec.student_steps if multistep else 0
    teacher = spec.teacher_steps + spec.student_steps - student
    run_phase2_training(
        model, engine, data, n_steps=student, warmup_steps=teacher,
        context_len=spec.window, rollout_steps=spec.student_length,
        batch_size=spec.batch_size, warmup_lr=spec.teacher_lr, lr=spec.student_lr,
        perturb_std=0 if arm in ("no_multistep", "no_perturb") else spec.perturb_std,
        crit_every=spec.anchor_every, log_every=spec.anchor_every,
        logs=logs, generator=torch.Generator(device=device).manual_seed(seed + 20000),
        advance=advance, capture=capture, progress=report,
        supervised_second_stage=arm == "no_multistep",
    )
    model.eval()
    if observe:
        observe("after_task", model)
    metadata.update(
        teacher_steps=teacher + (student if arm == "no_multistep" else 0),
        student_steps=0 if arm == "no_multistep" else student, burn_in_steps=burn_steps,
        empirical_targets=None if targets is None else list(map(float, targets)),
        trajectory_only_burn=real_only, objectives=count if engine else 0,
        anchor_steps=len(logs.anchor_steps), train_seconds=round(time.perf_counter() - started, 3),
        peak_training_mb=torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None,
    )
    checkpoint = directory / "model.pt"
    tmp = checkpoint.with_suffix(".tmp")
    torch.save({"metadata": metadata, "state_dict": model.state_dict()}, tmp)
    os.replace(tmp, checkpoint)
    np.savez_compressed(directory / "training.npz", **{
        k: np.asarray(v) for k, v in vars(logs).items() if v
    })
    write_json(directory / "training.json", metadata)
    log(f"Saved {checkpoint}")
    return model


def load_model(path, device):
    record = torch.load(path, map_location="cpu", weights_only=True)
    meta = record["metadata"]
    cfg = meta["config"]
    config = LRTConfig(TransformerConfig(**cfg["transformer"]),
                       RecirculationConfig(**cfg["recirculation"]),
                       GeneRecConfig(**cfg["generec"]),
                       CriticalityConfig(**cfg["criticality"]))
    model = LiquidRecirculatingTransformer(config)
    model.load_state_dict(record["state_dict"], strict=True)
    return model.to(device).eval(), meta
