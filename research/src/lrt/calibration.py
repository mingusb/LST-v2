"""Estimate fixed objectives using dedicated models and calibration-only rollouts."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .criticality import CriticalityEngine, METRIC_NAMES
from .experiment import Protocol, fit, load_model, training_data, write_json
from .physics import generate_lorenz96, evaluate_attractor_fidelity, lorenz96_rhs, rk4_step
from .trainer import closed_loop, score_snapshots


PILOT_SEEDS = (811, 812, 813)
CALIBRATION_SEED = 87419
PROBE_SEED = 86923


def make_probes(spec, train, count=10):
    """Matched fixed inputs. Hold these constant across checkpoints and seeds."""
    real = generate_lorenz96(
        n_steps=spec.window, dim=spec.sites, forcing=spec.forcing, dt=spec.dt,
        burn_steps=spec.test_spinup, batch_size=count, seed=PROBE_SEED, device=torch.device("cpu"),
    ).to(train.device)
    generator = torch.Generator().manual_seed(PROBE_SEED + 1)
    gaussian = torch.randn(real.shape, generator=generator).to(train.device)
    return {"real": real, "gaussian": train.mean() + train.std(unbiased=False) * gaussian}


def probe_observer(directory, probes):
    def observe(phase, model):
        was_training = model.training
        model.eval()
        engine = CriticalityEngine(model.d_model)
        arrays = {}
        for kind, inputs in probes.items():
            rows = [engine.evaluate_metrics(model, x[None]) for x in inputs]
            arrays[kind] = torch.stack(rows).cpu().numpy()
        np.savez_compressed(directory / f"probes_{phase}.npz", **arrays)
        model.train(was_training)
    return observe


def check_health(row):
    """Reject obvious collapse or runaway energy before estimating a target."""
    return (0.70 < row["ke_ratio_all"] < 1.30 and 0.70 < row["var_ratio"] < 1.30
            and row["vpt_steps"] >= 25 and row["spatial_psd_l1"] < 0.35)


def estimate_targets(runs, warmup):
    """Equal-weight averages over the late part of every accepted free run."""
    if not runs:
        raise ValueError("No calibration rollouts")
    means = []
    for steps, metrics in runs:
        tail = metrics[steps > warmup]
        if not len(tail) or tail.ndim != 2 or tail.shape[1] != 50 or not np.isfinite(tail).all():
            raise ValueError("A calibration run has missing or nonfinite measurements")
        means.append(tail.astype(np.float64).mean(axis=0))
    a = np.stack(means)
    return a.mean(axis=0), a.std(axis=0), a


def calibrated_vector(path, spec):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record["protocol"] != asdict(spec) or record["names"] != METRIC_NAMES:
        raise ValueError("Calibration metrics or experiment settings differ from this run")
    vector = np.array(record["empirical"], dtype=np.float64)
    if vector.shape != (50,) or not np.isfinite(vector).all():
        raise ValueError("Invalid calibration vector")
    return vector


def run_calibration(root, device, spec=Protocol(), capture=True):
    """Generate and freeze a single vector. Test forecasts are never opened."""
    folder = Path(root) / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "targets.json"
    if final.is_file():
        return calibrated_vector(final, spec)
    if {spec.test_seed, spec.train_seed} & {PROBE_SEED, PROBE_SEED + 1, CALIBRATION_SEED}:
        raise ValueError("Calibration seeds must be separate from evaluation")
    train = training_data(spec, device)
    probes = make_probes(spec, train)
    count = 2
    calibration = generate_lorenz96(
        n_steps=spec.context+spec.horizon, dim=spec.sites, dt=spec.dt, forcing=spec.forcing,
        burn_steps=spec.test_spinup, batch_size=len(PILOT_SEEDS)*count,
        seed=CALIBRATION_SEED, device=torch.device("cpu"),
    )
    runs, scores = [], []
    for index, seed in enumerate(PILOT_SEEDS):
        directory = folder / str(seed)
        directory.mkdir(exist_ok=True)
        if (directory / "training.json").is_file():
            model, metadata = load_model(directory / "model.pt", device)
            if metadata["protocol"] != asdict(spec):
                raise ValueError("Existing calibration checkpoint has different protocol")
        else:
            print(f"Fitting independent calibration pilot {seed}", flush=True)
            model = fit("lrt", seed, spec, train, directory, capture,
                        observe=probe_observer(directory, probes))
        for j in range(count):
            i = index * count + j
            filename = directory / f"calibration_{j}.npz"
            x = calibration[i]
            if not filename.is_file():
                pred, samples = closed_loop(
                    model, x[None, :spec.context].to(device), spec.horizon,
                    probe_every=spec.probe_every, capture=capture,
                )
                def advance(y):
                    return rk4_step(lambda v: lorenz96_rhs(v, spec.forcing), y, spec.dt)
                logs = score_snapshots(model, CriticalityEngine(model.d_model), samples,
                                       diagnostic_advance=advance)
                np.savez_compressed(
                    filename, forecast=pred[0].cpu().numpy(), steps=logs.inference_steps,
                    metrics=logs.inference_metrics, replay_error=logs.replay_max_abs_errors,
                )
            with np.load(filename) as record:
                score = evaluate_attractor_fidelity(
                    record["forecast"], x[spec.context:].numpy(), dt=spec.dt,
                )
                # No exponent is needed for the health check.
                del score["vpt_lyap_times"]
                good = check_health(score)
                scores.append(dict(pilot=seed, calibration_start=i+1, accepted=good, **score))
                print(f"Calibration {seed}/{i+1}, valid {score['vpt_steps']}, "
                      f"energy {score['ke_ratio_all']:.4f}, accepted {good}", flush=True)
                if good:
                    runs.append((record["steps"], record["metrics"]))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(runs) < 3:
        raise ValueError("Insufficient healthy calibration rollouts to estimate stable averages")
    warmup = spec.horizon // 3
    mean, spread, per_path = estimate_targets(runs, warmup)
    engine = CriticalityEngine(spec.width)
    cpu = torch.device("cpu")
    targets = dict(
        names=METRIC_NAMES, protocol=asdict(spec), pilot_seeds=PILOT_SEEDS,
        calibration_seed=CALIBRATION_SEED, held_out_probe_seed=PROBE_SEED,
        include_steps_after=warmup, accepted=len(runs), scores=scores,
        default=engine.calc.default_targets(cpu).tolist(),
        loss_scales=engine.calc.metric_scales(cpu).tolist(),
        empirical=mean.tolist(), between_path_std=spread.tolist(),
        per_path_means=per_path.tolist(),
    )
    write_json(final, targets)
    print(f"Frozen calibration targets in {final}", flush=True)
    return mean
