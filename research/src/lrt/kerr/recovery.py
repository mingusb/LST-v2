"""A second, bounded drive solve for unresolved criticality constraints.

Leave every converged command untouched. For another command, try using
the tangent space to reduce its norm. If all pose outputs cannot be held
simultaneously, prioritize the active metrics within the same radius.
The target and metric functions never change.
"""
from dataclasses import dataclass

import torch

from .servo import Servo


@dataclass
class Recovery:
    policy: object
    # Search effort reserved for difficult queries only.
    iterations: int=40
    threshold: float=4.e-6
    ceiling: float=1.

    def __post_init__(self):
        p=self.policy
        if not isinstance(p,Servo) or not p.settings.independent or not p.settings.limit>0:
            raise ValueError("Recovery requires independent, bounded servo commands")
        if not 1.<=self.ceiling<=2.:
            raise ValueError("Correction reserve must be finite and bounded")
        self.original=p.correction
        self.inverse=torch.linalg.inv(p.recolor)*p.leverage
        self.rates=p.depth.new_tensor([1.,.50,.25,.125,.0625,.03125,.015625,.00390625,0.])
        self.calls=0
        self.hits=0
        self.unfinished=0
        self.on_event=None

    def coordinates(self,command,b):
        part,aux=command.double().chunk(2,-1)
        return torch.cat((part-b,aux@self.inverse),-1)

    def project(self,x,r):
        return x*(r/x.norm(dim=-1,keepdim=True).clamp_min(1.e-12)).clamp_max(1.)

    def refine(self,x,r,args,m,penalty):
        p=self.policy
        n=len(p.active)
        eye=p.eye[:m,:m]
        # Minimum fixed-point residual comes first. Requiring the linearized
        # solution to use less drive permits motion tangent to the constraints.
        expanded=tuple(t[:,None].expand(-1,len(self.rates),*t.shape[1:]) for t in args)
        for it in range(self.iterations):
            value,j=Servo.evaluate(p,x,*args,gradient=True)
            live=value[:,:n].abs().amax(-1,keepdim=True)>3.e-8
            if not live.any():
                break
            e=value[:,:m,None]
            j=j[:,:m]
            gram=j@j.transpose(1,2)+eye*p.settings.damping
            # Include motion toward zero in the local null space. Progressively
            # restore the smallest possible correction as errors approach zero.
            factor=penalty*torch.minimum(value[:,:n].norm(dim=-1,keepdim=True),
                                         torch.ones_like(live,dtype=value.dtype))
            pull=x*factor
            rhs=e-j@pull[...,None]
            solution=torch.linalg.solve_ex(gram,rhs)[0]
            dz=pull+(j.transpose(1,2)@solution).squeeze(-1)
            proposal=self.project(x-dz,r)
            candidates=torch.lerp(x[:,None],proposal[:,None],self.rates[:,None])
            error=Servo.evaluate(p,candidates,*expanded)
            cost=error[...,:m].square().sum(-1)
            # Take one choice independently per flight, never an average.
            k=cost.argmin(-1,keepdim=True)
            idx=k.unsqueeze(-1).expand(-1,-1,x.size(1))
            chosen=candidates.gather(1,idx).squeeze(1)
            previous=cost[:,-1:]
            x=torch.where(live,chosen,x)
            if ((cost.min(-1,keepdim=True).values>=previous*(1.-1.e-10))|~live).all():
                break
        return x

    @torch.no_grad()
    def correction(self,original,hist,mix,first,src):
        p=self.policy
        raw=self.original(original,hist,mix,first,src)
        args=tuple(t.double() for t in (original[:,:p.width],mix,first,src,hist))
        x=self.coordinates(raw,args[0])
        size=args[0].norm(dim=-1,keepdim=True).clamp_min(1.e-9)
        radius=size*p.settings.limit
        n=len(p.active)
        err=Servo.evaluate(p,x,*args)[:,:n].abs().amax(-1)
        if not err.isfinite().all():
            raise ArithmeticError("Nonfinite initial solve")
        need=err>self.threshold
        self.calls+=len(err)
        if not need.any():
            return raw
        self.hits+=int(need.sum())
        selected=tuple(t[need] for t in args)
        r=radius[need]*self.ceiling
        z=x[need]
        gap=err[need]
        first_gap=gap.clone()
        start=z.clone()
        for total,penalty,restart in ((p.size,.7,False),(n,.6,False),(n,0.,True)):
            bad=gap>self.threshold
            if not bad.any():
                break
            subset=tuple(t[bad] for t in selected)
            x0=z[bad]
            y=self.refine(torch.zeros_like(x0) if restart else x0,r[bad],subset,total,penalty)
            new=Servo.evaluate(p,y,*subset)[:,:n].abs().amax(-1)
            if not new.isfinite().all():
                raise ArithmeticError("Nonfinite recovery")
            improve=new<gap[bad]
            z[bad]=torch.where(improve[:,None],y,x0)
            gap[bad]=torch.minimum(new,gap[bad])
        if (z.norm(dim=-1)>r[:,0]*(1.+1.e-6)).any():
            raise ArithmeticError("Recovery violated drive budget")
        db,dz=z.chunk(2,-1)
        proposal=torch.cat((selected[0]+db,(dz@p.recolor)/p.leverage),-1).to(raw)
        offered=self.coordinates(proposal,selected[0])
        final=Servo.evaluate(p,offered,*selected)[:,:n].abs().amax(-1)
        better=final<first_gap
        accepted=torch.where(better[:,None],proposal,raw[need])
        command=raw.clone()
        command[need]=accepted
        self.unfinished+=int((torch.minimum(first_gap,final)>self.threshold).sum())
        if self.on_event:
            self.on_event(torch.where(need)[0],start,self.coordinates(accepted,selected[0]),
                          first_gap,torch.minimum(first_gap,final),r)
        return command


def with_recovery(policy,*,ceiling=1.):
    if hasattr(policy,"recovery"):
        raise ValueError("A recovery stage is already active")
    policy.recovery=Recovery(policy,ceiling=ceiling)
    policy.correction=policy.recovery.correction
    return policy
