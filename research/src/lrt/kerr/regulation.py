"""Causal controls on the *actual* gate, innovation and final hidden update.

No reference values enter score_snapshot. Calibration changes the dynamical
system, so all Jacobians include the dependence of the control on the state.
"""
import torch
from torch import nn
from torch.nn import functional as F


class FeedbackControl(nn.Module):
    """Keep adaptive channel allocation, shared mean gain and chord length."""
    def __init__(self,cap):
        super().__init__()
        self.cap=cap
        self.register_buffer("mean_gain",torch.tensor(.29))
        self.register_buffer("innovation",torch.tensor(.35))

    @torch.no_grad()
    def calibrate(self,mean_gain,innovation):
        if not 0.<mean_gain<self.cap or not 0.<innovation<2.:
            raise ValueError("Infeasible positive gate mean or unit-sphere chord")
        self.mean_gain.fill_(float(mean_gain))
        self.innovation.fill_(float(innovation))

    def distribute(self,alpha):
        # Move toward the upper or lower box corner just far enough to
        # reach the required arithmetic mean. No batch or time coupling.
        avg=alpha.mean(-1,keepdim=True)
        down=alpha*(self.mean_gain/avg.clamp_min(1.e-8))
        up=alpha+(self.cap-alpha)*((self.mean_gain-avg)/(self.cap-avg).clamp_min(1.e-8))
        return torch.where(avg>=self.mean_gain,down,up)

    def forward(self,destination,proposed):
        # Choose the point at the calibrated chord in the plane spanned
        # by the current input and the learned proposal. Both lie on the
        # sphere with the norm of this input. This is an actual state update.
        radius=destination.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
        u=destination/radius
        lateral=proposed-(u*proposed).sum(-1,keepdim=True)*u
        # For exactly collinear features pick a stable direction orthogonal
        # to the destination. The ordinary learned direction is never averaged
        # with this numerical fallback.
        fallback=torch.roll(u,1,-1)
        fallback=fallback-(fallback*u).sum(-1,keepdim=True)*u
        # If circular shift was collinear too, use the first basis vector.
        e=torch.zeros_like(u)
        e[...,0]=1.
        axis=e-u[...,:1]*u
        fallback=torch.where(fallback.square().sum(-1,keepdim=True)>1.e-10,fallback,axis)
        tangent=F.normalize(torch.where(lateral.square().sum(-1,keepdim=True)>1.e-10,
                                       lateral,fallback),dim=-1,eps=1.e-8)
        c=self.innovation
        return destination*(1-.5*c.square())+tangent*radius*c*(1-.25*c.square()).sqrt()


class RelativeUpdate(nn.Module):
    """Constrain the *size* of a residual, keep the learned direction."""
    def __init__(self):
        super().__init__()
        self.register_buffer("fraction",torch.tensor(.55))

    @torch.no_grad()
    def calibrate(self,fraction):
        if not 0.<fraction<2.:
            raise ValueError("Invalid update magnitude")
        self.fraction.fill_(float(fraction))

    def forward(self,source,proposal):
        step=proposal-source
        size=source.norm(dim=-1,keepdim=True)*self.fraction
        return source+size*F.normalize(step,dim=-1,eps=1.e-8)
