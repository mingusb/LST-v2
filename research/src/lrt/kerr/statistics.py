"""Matched flight-level comparisons. No individual video frame is resampled."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Contrast:
    difference: float
    low: float
    high: float
    sd_across_seeds: float | None
    mean_by_seed: list
    flights: int
    seeds: int


def paired(a,b,seed=97428,reps=4000):
    """Mean over paired training seeds, bootstrap over independent flights."""
    x=np.asarray(a,dtype=np.float64)
    y=np.asarray(b,dtype=np.float64)
    if x.ndim!=2 or x.shape!=y.shape or not x.size:
        raise ValueError("Expected an equally sized seed by flight array for each model")
    z=x-y
    if not np.isfinite(z).all():
        raise ValueError("Non-finite contrast")
    # One offset per independent trial, averaging over the same set of fits.
    flights=z.mean(0)
    fits=z.mean(1)
    n=len(flights)
    rng=np.random.default_rng(seed)
    draws=flights[rng.integers(0,n,size=(reps,n))].mean(1)
    lo,hi=np.quantile(draws,[.025,.975])
    return Contrast(float(z.mean()),float(lo),float(hi),
                    float(np.std(fits,ddof=1)) if len(fits)>1 else None,
                    fits.tolist(),n,len(fits))


def average_pairs(x):
    """The two opposing views form a single independent sampling unit."""
    a=np.asarray(x,dtype=np.float64)
    if a.ndim<1 or (a.shape[0]%2):
        raise ValueError("Need two equally sized collections")
    n=len(a)//2
    return .5*(a[:n]+a[n:])


def event_scores(expected,detected,tolerance=3):
    true=np.asarray(expected)
    found=np.asarray(detected)
    if true.ndim!=1 or true.shape!=found.shape or tolerance<0:
        raise ValueError("Unmatched first-hit indices")
    inside=true>=0
    hit=found>=0
    a=true[inside]
    b=found[inside]
    return dict(on_time=((b>=0)&(np.abs(a-b)<=tolerance)).astype(float)*100.,
                missed=(b<0).astype(float)*100.,
                false_crossing=hit[~inside].astype(float)*100.)
