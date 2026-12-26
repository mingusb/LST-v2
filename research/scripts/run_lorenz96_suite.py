"""Reproduce, extend or replot the closed-loop Lorenz96 comparisons."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from lrt.calibration import PILOT_SEEDS, run_calibration
from lrt.evaluation import evaluate_checkpoint, references, summarize_runs
from lrt.experiment import ARMS, EMPIRICAL_ARMS, Protocol, fit, training_data

CORE = ["lrt", "no_feedback", "teacher"]
TARGETS = ["lrt", "no_criticality", "no_burn", "no_anchor", "empirical",
           "empirical_both", "trajectory", "trajectory_empirical"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."),
                   help="Project output root. The default reads/writes results/ and plots/.")
    p.add_argument("--mode", choices=["run", "summarize", "rescore", "calibrate"], default="run")
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    p.add_argument("--arms", nargs="+", choices=list(ARMS) + ["core", "targets", "all"], default=["core"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eager", action="store_true", help="Disable optional CUDA graphs")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Use small fixtures under ROOT/smoke/")
    args = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    capture = not args.eager and device.type == "cuda"
    base = args.root / "smoke" if args.smoke else args.root
    root = base / "results"
    plots = base / "plots"
    spec = Protocol()
    if args.smoke:
        spec = replace(spec, train_paths=16, train_spinup=50, test_spinup=50, test_paths=2,
                       width=16, horizon=48, probe_every=8, teacher_steps=6, student_steps=3,
                       batch_size=2, burn_steps=4, student_length=3, anchor_every=1)
    aliases = dict(core=CORE, targets=TARGETS, all=list(ARMS))
    arms = list(dict.fromkeys(a for key in args.arms for a in aliases.get(key, [key])))
    if args.mode == "calibrate" or (args.mode == "run" and set(arms) & EMPIRICAL_ARMS):
        if args.smoke or set(args.seeds) & set(PILOT_SEEDS):
            p.error("Empirical targets require the full protocol and disjoint pilot and study seeds")
        targets = run_calibration(root, device, spec, capture)
        if args.mode == "calibrate":
            return
    else:
        targets = None
    if args.mode != "summarize":
        references(root, spec)
        data = None
        for seed in args.seeds:
            for arm in arms:
                folder = root / "runs" / str(seed) / arm
                checkpoint = folder / "model.pt"
                meta = folder / "training.json"
                if args.mode == "run" and not (checkpoint.is_file() and meta.is_file()):
                    if data is None:
                        data = training_data(spec, device)
                    fit(arm, seed, spec, data, folder, capture,
                        targets=targets if arm in EMPIRICAL_ARMS else None)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                settings = json.loads(meta.read_text(encoding="utf-8"))
                if settings["protocol"] != asdict(spec):
                    raise ValueError(f"Protocol mismatch in {meta}. Use a fresh --root.")
                if targets is not None and arm in EMPIRICAL_ARMS:
                    if settings["empirical_targets"] != targets.tolist():
                        raise ValueError(f"Empirical target mismatch in {meta}")
                variants = [None, "context1", "feedback_off"] if arm == "lrt" else [None]
                for variant in variants:
                    output = folder if not variant else folder.parent / (arm + "_" + variant)
                    files = ["forecast.npy", "evaluation.json"]
                    probe = arm in CORE or arm in EMPIRICAL_ARMS or arm in {"trajectory", "no_burn"}
                    if probe and not variant:
                        files.append("diagnostics.npz")
                    if args.mode == "rescore" or not all((output / f).exists() for f in files):
                        evaluate_checkpoint(root, arm, seed, device, capture=capture,
                                            intervention=variant, probes=probe)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
    report = summarize_runs(root)
    for name, stats in sorted(report["arms"].items()):
        s = stats["pooled"]
        print(f"{name:26} n={stats['n_rollouts']:3d}  VPT {s['vpt_steps']['median']:6.1f}  "
              f"energy {s['ke_ratio_all']['mean']:.4f}  spectrum L1 {s['spatial_psd_l1']['mean']:.4f}")
    if not args.no_plots:
        complete = [s for s in args.seeds if all(
            (root / "runs" / str(s) / arm / "evaluation.json").is_file() for arm in CORE
        )]
        if complete:
            from lrt.figures import render_all
            render_all(root, plots, seed=complete[0])


if __name__ == "__main__":
    main()
