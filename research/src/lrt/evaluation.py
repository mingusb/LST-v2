"""Held-out rollouts, diagnostics, and comparisons at fixed model weights."""

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .criticality import METRIC_NAMES, CriticalityEngine
from .experiment import Protocol, load_model, write_json
from .physics import (evaluate_attractor_fidelity, estimate_true_lorenz96_lyapunov,
                      generate_lorenz96, lorenz96_rhs, rk4_step)
from .trainer import closed_loop, score_snapshots


def summarize(rows):
    """Per-path descriptive summaries. Independent starts are the units, not pixels."""
    return {
        key: {fn.__name__: float(fn([r[key] for r in rows]))
              for fn in (np.mean, np.median, np.min, np.max, np.std)}
        for key in rows[0]
    }


def fidelity(pred, truth, dt, lyap):
    if pred.shape != truth.shape or pred.ndim != 3:
        raise ValueError("Predictions and references must have equal shape [path, time, site]")
    rows = [evaluate_attractor_fidelity(a, b, dt, lyap) for a, b in zip(pred, truth)]
    return {"per_path": rows, "summary": summarize(rows)}


def references(root: Path, spec: Protocol):
    """One fixed reference bank, plus independent draws to quantify run-to-run variation."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "reference.npz"
    info = root / "reference.json"
    if info.is_file() and path.is_file():
        meta = json.loads(info.read_text(encoding="utf-8"))
        if meta["protocol"] != asdict(spec):
            raise ValueError(f"Existing protocol differs in {root}. Choose a fresh output directory.")
        with np.load(path) as arr:
            return arr["context"], arr["truth"], meta
    cpu = torch.device("cpu")
    # Keep a single, portable float32 RK4 reference for all accelerators.
    data = generate_lorenz96(
        n_steps=spec.context + spec.horizon, dim=spec.sites, dt=spec.dt, forcing=spec.forcing,
        burn_steps=spec.test_spinup, batch_size=2 * spec.test_paths, seed=spec.test_seed, device=cpu,
    ).numpy()
    n = spec.test_paths
    context, truth = data[:n, :spec.context].copy(), data[:n, spec.context:].copy()
    independent = data[n:, spec.context:].copy()
    lyap = estimate_true_lorenz96_lyapunov(
        dim=spec.sites, forcing=spec.forcing, dt=spec.dt, seed=99, device=cpu, n_steps=5000,
    )
    climate = fidelity(independent, truth, spec.dt, lyap)
    for key in ("vpt_steps", "vpt_lyap_times", "nrmse_first", "nrmse_first_100_mean"):
        del climate["summary"][key]
        for row in climate["per_path"]:
            del row[key]
    meta = {"protocol": asdict(spec), "gt_lyapunov_max": lyap,
            "independent_reference": climate}
    np.savez_compressed(path, context=context, truth=truth, independent=independent)
    write_json(info, meta)
    return context, truth, meta


def summarize_metrics(logs):
    matrix = np.asarray(logs.inference_metrics)
    old = np.asarray(logs.inference_legacy_divergent)
    if not np.isfinite(matrix).all() or matrix.shape[1] != len(METRIC_NAMES):
        raise ValueError("Invalid criticality data")
    def describe(values):
        third = max(len(values) // 3, 1)
        return dict(mean=float(values.mean()), std=float(values.std()), min=float(values.min()),
                    max=float(values.max()), early_mean=float(values[:third].mean()),
                    late_mean=float(values[-third:].mean()))
    return {
        "n_probes": len(matrix),
        "all_finite": bool(np.isfinite(matrix).all()),
        "max_hidden_replay_error": max(logs.replay_max_abs_errors),
        "metrics": {k: describe(matrix[:, i]) for i, k in enumerate(METRIC_NAMES)},
        "legacy_at_same_block": {
            METRIC_NAMES[i]: describe(old[:, j]) for j, i in enumerate([4, 9, 10])
        },
    }


def evaluate_checkpoint(root, arm, seed, device, *, capture=True, intervention=None,
                        probes=True, progress=True):
    """Evaluate a saved checkpoint. Only the conditioning prefix reaches closed_loop."""
    start = time.perf_counter()
    root = Path(root)
    folder = root / "runs" / str(seed) / arm
    model, meta = load_model(folder / "model.pt", device)
    if (meta["arm"], meta["seed"]) != (arm, seed):
        raise ValueError("Model metadata mismatch")
    spec = Protocol(**meta["protocol"])
    name = arm
    if intervention is not None:
        name = f"{arm}_{intervention}"
        folder = folder.parent / name
        folder.mkdir(exist_ok=True)
        probes = False
        if intervention == "context1":
            model.cfg.transformer.max_cache_len = 1
        elif intervention == "feedback_off":
            model.cfg.recirculation.enabled = False
        else:
            raise ValueError(f"Unknown intervention {intervention}")
    def report(*message):
        if progress:
            print(f"[{name} {seed}, {time.perf_counter()-start:.1f}s]", *message, flush=True)

    context, truth, ref = references(root, spec)
    prefix = torch.from_numpy(context).to(device)
    report("Free run", len(context), "initial conditions")
    forecasts, snapshots = closed_loop(
        model, prefix, spec.horizon, capture=capture,
        probe_every=spec.probe_every if probes else 0,
        progress=lambda step: report(f"{step}/{spec.horizon}"),
    )
    pred = forecasts.cpu().numpy()
    np.save(folder / "forecast.npy", pred, allow_pickle=False)
    scores = fidelity(pred, truth, spec.dt, ref["gt_lyapunov_max"])
    scores.update(name=name, seed=seed, model_arm=arm, intervention=intervention,
                  horizon=spec.horizon, paths=spec.test_paths,
                  attention_window=model.cfg.transformer.max_cache_len)
    s = scores["summary"]
    report(f"VPT median {s['vpt_steps']['median']:.1f}, energy {s['ke_ratio_all']['mean']:.4f}, "
           f"late {s['ke_ratio_late']['mean']:.4f}, spectrum L1 {s['spatial_psd_l1']['mean']:.4f}")
    if probes:
        report("Scoring", len(snapshots), "saved snapshots")
        engine = CriticalityEngine(model.d_model)
        def next_reference(x):
            return rk4_step(lambda v: lorenz96_rhs(v, spec.forcing), x, spec.dt)
        logs = score_snapshots(model, engine, snapshots, diagnostic_advance=next_reference)
        scores["criticality"] = summarize_metrics(logs)
        np.savez_compressed(
            folder / "diagnostics.npz",
            steps=logs.inference_steps, metrics=logs.inference_metrics,
            legacy=logs.inference_legacy_divergent, replay_error=logs.replay_max_abs_errors,
            names=METRIC_NAMES, targets=engine.calc.default_targets(torch.device("cpu")).numpy(),
        )
        report(f"Max hidden replay error {scores['criticality']['max_hidden_replay_error']:.3g}")
    scores["elapsed_sec"] = round(time.perf_counter() - start, 2)
    write_json(folder / "evaluation.json", scores)
    return scores


def summarize_runs(root, seeds=None):
    """Summarize checkpoints and retain the full crossed seed × start design."""
    import csv

    root = Path(root)
    reference = json.loads((root / "reference.json").read_text(encoding="utf-8"))
    all_rows, groups, diagnostics = [], {}, {}
    for result in sorted((root / "runs").glob("*/*/evaluation.json")):
        record = json.loads(result.read_text(encoding="utf-8"))
        name = record["name"]
        seed = record["seed"]
        if seeds is not None and seed not in seeds:
            continue
        if record["horizon"] != reference["protocol"]["horizon"]:
            raise ValueError(f"Mixed rollout lengths in {result}")
        if record["paths"] != reference["protocol"]["test_paths"]:
            raise ValueError(f"Different counts of initial conditions in {result}")
        groups.setdefault(name, {})[seed] = record["per_path"]
        if name == "lrt":
            diagnostics[seed] = record["criticality"]
        all_rows.extend(dict(model=name, training_seed=seed, start=i+1, **metrics)
                        for i, metrics in enumerate(record["per_path"]))
    if not all_rows:
        raise ValueError("No complete runs in the selected results directory")
    with open(root / "lorenz96_per_path.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = dict(reference)
    summary["arms"] = {}
    for name, runs in groups.items():
        pooled = [row for rows in runs.values() for row in rows]
        summary["arms"][name] = {
            "training_seeds": sorted(runs),
            "n_rollouts": len(pooled),
            "pooled": summarize(pooled),
            "per_seed": {s: summarize(rows) for s, rows in runs.items()},
        }
    summary["phase3_criticality_stability"] = diagnostics
    summary["paired_differences"] = {}
    for name, runs in groups.items():
        if name == "lrt":
            continue
        common = sorted(set(runs) & set(groups.get("lrt", {})))
        if not common:
            continue
        paired = {}
        for key in ("vpt_steps", "ke_ratio_all", "spatial_psd_l1",
                    "temporal_psd_l1", "wasserstein_1", "nrmse_first"):
            delta = np.array([[a[key] - b[key] for a, b in zip(groups["lrt"][s], runs[s])]
                              for s in common])
            paired[key] = {
                "mean_lrt_minus_control": float(delta.mean()),
                "mean_by_training_seed": dict(zip(common, delta.mean(axis=1).tolist())),
                "positive": int((delta > 0).sum()), "negative": int((delta < 0).sum()),
                "equal": int((delta == 0).sum()),
            }
        summary["paired_differences"][name] = paired
    write_json(root / "lorenz96_summary.json", summary)
    return summary
