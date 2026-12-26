"""Causal, finite-step corrections for selected endogenous measurements.

Keep the original definition of every measurement. The new law uses a subset
of the first-order constraints, never the scored future or current labels.
A failed correction is retained in the audit as an ordinary observation.
"""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .governor import DRIVEN,Governor,Settings,signals


GROUPS={
    "variance":(45,),
    "size":(35,42,45),
    "size_moments":(27,28,35,42,45),
    "size_shape":(16,27,28,35,42,45),
    "shape_drive":(16,27,28,35,36,42,45),
    "shape_past":(16,27,28,35,41,42,45),
    "shape_aligned":(16,17,27,28,35,36,41,42,45),
    "size_power":(28,35,42,45),
    "size_kurtosis":(27,35,42,45),
    "size_tails":(16,17,27,28,35,42,45),
    "drive_cos":(35,36,42,45),
    "past_cos":(35,41,42,45),
    "directions":(36,41,45),
    "norm_shape":(16,27,28,45),
    "norm_power":(27,28,45),
    "align":(35,36,41,42,45),
    "moments":(27,28,35,36,41,42,45),
    "shape":(16,27,28,35,36,41,42,45),
    "spread":(16,17,27,28,35,36,41,42,45),
    "scales":(10,16,17,27,28,35,36,41,42,45,48),
}


@dataclass(frozen=True)
class Projection(Settings):
    strength: float = 0.
    limit: float = .65
    steps: int = 8
    damping: float = 2.e-6
    keep_pose: float = 1.
    group: str = "align"


class LevelSet(Governor):
    """Gauss–Newton projected onto selected constraints and optional pose.

    Projection is applied to each observed drive and recomputed at every
    step. The feedback and depth weights, lagged nonlinearities, post-burn
    pose readout, diagnostic probes and all targets stay unchanged.
    """
    def __init__(self,model,point,scale,settings=Projection()):
        super().__init__(model,point,scale,settings)
        self.active=GROUPS[settings.group]
        self.size+=len(self.active)-len(DRIVEN)
        self.eye=self.eye[:self.size,:self.size]
        self.slot=[DRIVEN.index(k) for k in self.active]
        self.goal=self.point[self.slot]
        self.units=self.scale[self.slot]
        self.full=any(i in self.active for i in (10,17,48))
        self.rates=self.rates.new_tensor([1.,.5,.25,.0625,1.,.25,.0625,0.])

    def trial_shifts(self,delta,move,J,e,radius):
        # If a constrained Gauss–Newton step points well beyond the trust
        # region, clip its endpoint first. Include the Cauchy step too.
        # This provides a descent direction in a nearly singular system.
        reg=self.settings.strength
        grad=(J.transpose(-2,-1)@e[...,None]).squeeze(-1)+reg*delta
        g2=grad.square().sum(-1,keepdim=True)
        scale=g2/((J@grad[...,None]).squeeze(-1).square().sum(-1,keepdim=True)+reg*g2).clamp_min(1.e-16)
        end=delta[:,None]-torch.stack((move,grad*scale),1)
        end=end*(radius[:,None]/end.norm(dim=-1,keepdim=True).clamp_min(1.e-10)).clamp_max(1.)
        proposals=end.repeat_interleave(4,dim=1)
        return torch.lerp(delta[:,None],proposals,self.rates[:,None])

    def subset(self,hist,h,drive,mixed,layer,eps=1.e-5):
        if self.full:
            return signals(hist,h,drive,mixed,layer)[...,self.slot]
        d=h.size(-1)
        var=h.var(-1,unbiased=False)+eps
        goal=d/(2.*math.pi*math.e)
        norm=lambda x:(x.square().sum(-1)+eps).sqrt()
        rows={45:(var-goal).abs()/goal}
        if 35 in self.active:
            rows[35]=norm(h-layer)/norm(layer)
        if 36 in self.active:
            rows[36]=F.cosine_similarity(drive,h,dim=-1)
        if 41 in self.active:
            rows[41]=F.cosine_similarity(drive,hist[...,-1,:],dim=-1).abs()
        if 42 in self.active:
            rows[42]=(mixed-drive).norm(dim=-1)/norm(drive)
        if 27 in self.active or 28 in self.active:
            c=h-h.mean(-1,keepdim=True)
            rows[27]=((c.pow(4)/(var.square()[...,None]+eps)).mean(-1)-3.).clamp(-3.,20.)
            energy=torch.fft.rfft(c,dim=-1).abs().square()+eps
            probs=energy/energy.sum(-1,keepdim=True)
            rows[28]=-(probs*probs.log()).sum(-1)/math.log(probs.size(-1))
            if 16 in self.active:
                rows[16]=((c.square()/(var[...,None]+eps)+.001).log().mean(-1)+1.27036).clamp(-3.,3.).exp()
        return torch.stack([rows[k] for k in self.active],-1)

    def residual(self,b,hist,mix0,first0,src0):
        mixed=self.gate(b,hist[...,-1,:])[0]
        first=first0+F.linear(mixed-mix0,self.w1)
        h=src0+F.linear(first-first0,self.w2)
        values=self.subset(hist,h,b,mixed,first)
        error=(values-self.goal)/self.units
        if self.settings.keep_pose:
            change=(self._pose(h)-self._pose(src0))*self.pose_weight
            error=torch.cat((error,self.settings.keep_pose*change),-1)
        return error
