"""Low-parameter, memoryless controls fitted from observed one-step pairs only."""

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch

from .evaluation import fidelity, references
from .experiment import Protocol, training_data, write_json


class LocalPolynomial:
    """All monomials up to the selected degree in a periodic neighborhood."""

    def __init__(self, radius, degree, center, scale):
        if degree not in (1, 2, 3):
            raise ValueError("Expected degree one, two or three")
        self.radius, self.degree = radius, degree
        self.center, self.scale = float(center), float(scale)
        self.indices = [torch.tensor(list(combinations_with_replacement(
            range(2 * radius + 1), order))).T.contiguous() for order in range(1, degree+1)]
        self.counts = [1]
        for idx in self.indices:
            self.counts.append(self.counts[-1] + idx.size(1))

    def features(self, x):
        p = (x - self.center) / self.scale
        r = self.radius
        if r:
            p = torch.cat((p[..., -r:], p, p[..., :r]), dim=-1)
        p = p.unfold(-1, 2*r+1, 1).reshape(-1, 2*r+1)
        cols = [p.new_ones((len(p), 1)), p]
        for idx in self.indices[1:]:
            value = p.index_select(1, idx[0])
            for i in idx[1:]:
                value.mul_(p.index_select(1, i))
            cols.append(value)
        return torch.cat(cols, dim=1)

    def solve(self, data, chunk=16, *, velocity=False):
        """Accumulate in float64. Share the same moments across nested degrees."""
        size = self.counts[-1]
        gram = torch.zeros((size, size), dtype=torch.float64)
        rhs = torch.zeros(size, dtype=torch.float64)
        n = 0
        for batch in data.split(chunk):
            batch = batch.double()
            if velocity:
                # Generic centered 6th-order derivative in units of one step.
                # All seven observations lie inside a training trajectory.
                f = self.features(batch[:, 3:-3])
                y = ((batch[:, 6:] - batch[:, :-6])
                     - 9 * (batch[:, 5:-1] - batch[:, 1:-5])
                     + 45 * (batch[:, 4:-2] - batch[:, 2:-4])).reshape(-1) / 60
            else:
                f = self.features(batch[:, :-1])
                y = batch.diff(dim=1).reshape(-1)
            gram.addmm_(f.T, f)
            rhs.addmv_(f.T, y)
            n += len(f)
        gram /= n
        rhs /= n
        gram.diagonal()[1:].add_(1e-10)
        return [torch.linalg.solve(gram[:m, :m], rhs[:m]) for m in self.counts[1:]]

    def forecast(self, last, weights, horizon, *, integrate=False):
        from .physics import rk4_step
        x = last.double()
        if weights.shape != (self.counts[-1],):
            raise ValueError("Unexpected coefficient count")
        pred = x.new_empty((len(x), horizon, x.size(-1)))
        def learned(state):
            return (self.features(state) @ weights).view_as(state)
        for j in range(horizon):
            x = rk4_step(learned, x, 1.0) if integrate else x + learned(x)
            pred[:, j] = x
        return pred.numpy()


def polynomial_scores(pred, truth, spec, lyap, scale):
    """Keep failures visible. Never average climate scores over survivors only."""
    if np.isfinite(pred).all() and np.abs(pred).max() < 1e30:
        return fidelity(pred, truth, spec.dt, lyap)
    rows = []
    for p, y in zip(pred, truth):
        nonfinite = np.flatnonzero(~np.isfinite(p).all(axis=-1))
        excessive = np.flatnonzero((np.abs(p) > 100 * scale).any(axis=-1))
        with np.errstate(over="ignore", invalid="ignore"):
            errors = np.sqrt(np.mean((p - y)**2, axis=-1)) / (y.astype(float).std() + 1e-6)
        bad = np.flatnonzero((errors > .5) | ~np.isfinite(errors))
        rows.append(dict(vpt_steps=int(bad[0]) if bad.size else len(p),
                         first_nonfinite=int(nonfinite[0]+1) if nonfinite.size else None,
                         first_above_100_training_sd=int(excessive[0]+1) if excessive.size else None))
    return dict(per_path=rows, summary=None, status="diverged",
                median_vpt_steps=float(np.median([s["vpt_steps"] for s in rows])))


def run_polynomials(root, spec=Protocol()):
    root = Path(root)
    context, truth, ref = references(root, spec)
    folder = root / "polynomial"
    folder.mkdir(exist_ok=True)
    params = folder / "coefficients.npz"
    if not params.is_file():
        train = training_data(spec, torch.device("cpu"))
        center = train.mean().item()
        scale = train.std(unbiased=False).item()
        print("Training statistics", center, scale, flush=True)
        base = LocalPolynomial(spec.radius, 3, center, scale)
        solutions = base.solve(train)
        np.savez(params, center=center, scale=scale, radius=spec.radius,
                 **{f"degree{i+1}": x.numpy() for i, x in enumerate(solutions)})
    scores = {}
    with np.load(params) as fitted:
        for degree in range(1, 4):
            predictor = LocalPolynomial(int(fitted["radius"]), degree, fitted["center"], fitted["scale"])
            coef = torch.tensor(fitted[f"degree{degree}"])
            pred = predictor.forecast(torch.from_numpy(context[:, -1]), coef, spec.horizon)
            np.save(folder / f"degree{degree}.npy", pred, allow_pickle=False)
            row = polynomial_scores(pred, truth, spec, ref["gt_lyapunov_max"], predictor.scale)
            row["parameters"] = coef.numel()
            scores[f"degree{degree}"] = row
            s = row["summary"]
            if s is None:
                print(degree, coef.numel(), "diverged, median VPT", row["median_vpt_steps"], flush=True)
                continue
            print(degree, coef.numel(), "median VPT", s["vpt_steps"]["median"],
                  "energy", s["ke_ratio_all"]["mean"], "spectrum", s["spatial_psd_l1"]["mean"],
                  flush=True)
    write_json(folder / "scores.json", scores)
    return scores


def run_learned_flow(root, spec=Protocol()):
    """Identify a generic quadratic vector field. No simulator RHS is supplied."""
    root = Path(root)
    context, truth, ref = references(root, spec)
    folder = root / "polynomial"
    folder.mkdir(exist_ok=True)
    params = folder / "flow.npz"
    if not params.is_file():
        train = training_data(spec, torch.device("cpu"))
        center = train.mean().item()
        scale = train.std(unbiased=False).item()
        base = LocalPolynomial(spec.radius, 2, center, scale)
        weights = base.solve(train, velocity=True)[-1]
        np.savez(params, center=center, scale=scale, radius=spec.radius, weights=weights.numpy())
    with np.load(params) as fitted:
        predictor = LocalPolynomial(int(fitted["radius"]), 2, fitted["center"], fitted["scale"])
        coef = torch.tensor(fitted["weights"])
        pred = predictor.forecast(torch.from_numpy(context[:, -1]), coef, spec.horizon, integrate=True)
    np.save(folder / "flow.npy", pred, allow_pickle=False)
    score = polynomial_scores(pred, truth, spec, ref["gt_lyapunov_max"], predictor.scale)
    score["parameters"] = int(coef.numel())
    write_json(folder / "flow.json", score)
    return score
