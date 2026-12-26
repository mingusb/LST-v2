"""CUDA correction of three coupled drive measurements in a frozen Servo.

First keep the mixed input unchanged. Only retry the remaining hidden rows
if an accurate joint solution has not been found. Every candidate has to
pass a fresh check after conversion to the model's activation precision.
"""
from copy import copy

import torch

from .drive_geometry import project,admissible
from .recovery import Recovery
from .servo import Servo


class Alignment:
    rows=(36,41,42)
    counters=("commands","attempts","fixed_mix","revised_mix","negative","unresolved")

    def __init__(self,policy,*,ceiling=1.):
        if type(policy) is not Servo or policy.depth.device.type!="cuda":
            raise ValueError("The joint projection requires a CUDA Servo")
        if not policy.settings.keep_pose or not set(self.rows)<=set(policy.active):
            raise ValueError("Require the frozen pose and all three drive targets")
        if hasattr(policy,"alignment") or hasattr(policy,"recovery"):
            raise ValueError("A correction is already active")
        self.policy=policy
        self.base=Recovery(policy,ceiling=ceiling)
        self.target=policy.goal[[policy.active.index(r) for r in self.rows]]
        if not 0.<self.target[-1]<1.:
            raise ValueError("Require an innovation target strictly between zero and one")
        # With independent drive coordinates, the remaining rows depend
        # only on the second half. Reuse the exact original derivatives.
        sub=copy(policy)
        other=[i for i,r in enumerate(policy.active) if r not in self.rows]
        if not other:
            raise ValueError("Require at least one hidden-state target")
        sub.active=tuple(policy.active[i] for i in other)
        sub.goal=policy.goal[other]
        sub.units=policy.units[other]
        sub.size=policy.size-len(self.rows)
        sub.eye=policy.eye[:sub.size,:sub.size]
        self.hidden=Recovery(sub,ceiling=ceiling,iterations=24)
        self.reset()

    def reset(self):
        self.totals=torch.zeros(len(self.counters),device=self.policy.depth.device,dtype=torch.long)

    def report(self):
        return dict(zip(self.counters,self.totals.tolist()))

    @torch.no_grad()
    def correction(self,original,hist,mix,first,src):
        base,p=self.base,self.policy
        raw=base.original(original,hist,mix,first,src)
        args=tuple(t.double() for t in (original[:,:p.width],mix,first,src,hist))
        x=base.coordinates(raw,args[0])
        n=len(p.active)
        errors=Servo.evaluate(p,x,*args)
        if not errors.isfinite().all():
            raise ArithmeticError("Nonfinite initial command")
        self.totals[0]+=len(raw)
        need=errors[:,:n].abs().amax(-1)>base.threshold
        if not need.any():
            return raw
        data=tuple(t[need] for t in args)
        b0=data[0]
        radius=b0.norm(dim=-1)*p.settings.limit*base.ceiling
        best=raw[need]
        baseline=errors[need]
        self.totals[1]+=len(best)

        def proposal(old,aux,args,prior,r):
            b,m,_,h,past=args
            # Use the rounded command when computing the actual mixed
            # input of the proposal. It is held fixed during projection.
            dm=aux.double()*p.leverage
            drive,found,_,branch=project(torch,b,h+dm@p.depth.T,past[:,-1],
                                         m+dm,self.target,guess=old[:,:p.width].double())
            cmd=torch.cat((drive.to(old),aux),-1)
            offered=base.coordinates(cmd,b)
            err=Servo.evaluate(p,offered,*args)
            accept=admissible(torch,prior,err,n,offered,r,found,threshold=base.threshold)
            return (torch.where(accept[:,None],cmd,old),torch.where(accept[:,None],err,prior),
                    torch.where(accept,branch,torch.zeros_like(branch)))

        best,baseline,how=proposal(best,best[:,p.width:],data,baseline,radius)
        retry=baseline[:,:n].abs().amax(-1)>base.threshold
        revised=torch.zeros_like(retry)
        if retry.any():
            part=tuple(t[retry] for t in data)
            start=base.coordinates(best[retry],part[0])
            start[:,:p.width]=0.
            new=self.hidden.refine(start,radius[retry,None],part,self.hidden.policy.size,.6)
            aux=((new[:,p.width:]@p.recolor)/p.leverage).to(raw)
            chosen,gaps,branch=proposal(best[retry],aux,part,baseline[retry],radius[retry])
            revised[retry]=branch!=0
            best[retry],baseline[retry]=chosen,gaps
            how[retry]=torch.where(branch!=0,branch,how[retry])
        self.totals[2]+=((how!=0)&~revised).sum()
        self.totals[3]+=revised.sum()
        self.totals[4]+=(how<0).sum()
        self.totals[5]+=(baseline[:,:n].abs().amax(-1)>base.threshold).sum()
        answer=raw.clone()
        answer[need]=best
        return answer


def with_alignment(policy,*,ceiling=1.):
    policy.alignment=Alignment(policy,ceiling=ceiling)
    policy.correction=policy.alignment.correction
    return policy
