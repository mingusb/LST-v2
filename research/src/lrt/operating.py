"""Empirical intervals for 50 linked diagnostics, with immutable pilot provenance."""

from dataclasses import asdict,dataclass
from pathlib import Path
import json

import numpy as np
import torch

from .criticality import METRIC_NAMES,SymmetricCriticalityMetrics


@dataclass(frozen=True)
class OperatingProfile:
    width: int
    center: list
    lower: list
    upper: list
    scale: list
    weights: list
    names: list
    provenance: dict
    version: int = 2

    def validate(self,width):
        if self.names!=METRIC_NAMES or self.width!=width or self.version!=2:
            raise ValueError("Metric order, width or diagnostic version mismatch")
        values=np.asarray([self.center,self.lower,self.upper,self.scale,self.weights])
        if values.shape!=(5,50) or not np.isfinite(values).all():
            raise ValueError("Expected five finite vectors of length 50")
        x,lo,hi,s,w=values
        if (hi<lo).any() or (s<=0).any() or (w<=0).any():
            raise ValueError("Expected ordered bounds with positive scales and weights")
        if abs(x[11]-2*x[0])>1e-4 or abs(x[21]-(1-2*x[18]**2))>.002:
            raise ValueError("Center violates linked diagnostic identities")

    def tensors(self,device):
        return tuple(torch.tensor(row,device=device,dtype=torch.float32) for row in
                     (self.lower,self.upper,self.scale,self.weights))

    def save(self,path):
        self.validate(self.width)
        path=Path(path)
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(asdict(self),indent=2,allow_nan=False),encoding="utf-8")

    @classmethod
    def read(cls,path):
        d=cls(**json.loads(Path(path).read_text(encoding="utf-8")))
        d.validate(d.width)
        return d

    @classmethod
    def fit(cls,samples,width,provenance):
        """Choose a single observed vector near the robust center of the cloud.

        An average of feasible observations need not itself be feasible.
        Keep the marginal 5th and 95th percentiles fixed even if an observed
        central vector falls outside a few of them. The intervals are pilot
        estimates, not a statistical guarantee or evidence of optimality.
        """
        x=np.asarray(samples,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=50 or len(x)<32 or not np.isfinite(x).all():
            raise ValueError("Expected at least 32 finite 50-dimensional samples")
        lo,median,hi=np.quantile(x,[.05,.5,.95],axis=0)
        old=SymmetricCriticalityMetrics(width).metric_scales("cpu").numpy()
        scale=np.maximum(.5*(hi-lo),.10*old)
        weights=np.ones(50)
        weights[[0,11,18,21]]=.5
        good=((x>=lo)&(x<=hi)).all(1)
        distance=(weights*np.abs((x-median)/scale)).mean(1)
        if np.any(good):
            distance[~good]=np.inf
        index=int(np.argmin(distance))
        meta=dict(**provenance,observations=len(x),central_index=index,
                  central_inside_all=bool(good[index]),percentiles=[5,95],history=8,
                  outcome="next observed thumbnail, no pose",stretch="two queries, weights 1 and 2")
        d=cls(width,x[index].tolist(),lo.tolist(),hi.tolist(),scale.tolist(),
              weights.tolist(),METRIC_NAMES,meta)
        d.validate(width)
        return d
