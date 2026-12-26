"""Control shape on a constant-variance or constant-lag hidden trajectory.

A move is a rotation in the space orthogonal to the preceding states.
Nothing in this module changes reported scores. All actions must pass
through the actual encoder interface, recurrence, caches and readouts.
"""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .governor import GramMotion


SUBSETS={
    "norm":(),
    "tails":(16,17),
    "spectrum":(27,28),
    "smooth":(16,27,28),
    "shape":(16,17,27,28),
    "rolling":(10,48),
    "local":(10,16,27,28,48),
    "all":(10,16,17,27,28,48),
}


def shape_rows(t,recent,rows,*,gradient=False,eps=1.e-5):
    """Measurements and derivatives on the constant variance surface.

    Only derivatives along directions of zero mean tangent to the sphere
    are required. Those directions have zero derivative of variance. The
    projected analytic gradient is checked against AD in the tests.
    """
    d=t.size(-1)
    c=t-t.mean(-1,keepdim=True)
    v=t.var(-1,unbiased=False,keepdim=True)+eps
    y,g={},{}
    if 16 in rows:
        denom=c.square()+.001*(v+eps)
        logmean=(c.square()/(v+eps)+.001).log().mean(-1,keepdim=True)+1.27036
        y[16]=logmean.clamp(-3.,3.).exp()
        if gradient:
            g[16]=2./d*c*y[16]/denom*(logmean.abs()<3.)
    if 17 in rows:
        absolute=c.abs()
        rank=.1*(d-1)
        i=int(rank)
        w=rank-i
        ordered,ids=absolute.sort(-1)
        threshold=(1.-w)*ordered[...,i:i+1]+w*ordered[...,i+1:i+2]+.001
        positive=((absolute+eps)/threshold).log()
        z=1./(positive.clamp_min(0.).mean(-1,keepdim=True)+.1)
        y[17]=1.+z
        if gradient:
            active=(positive>0.).to(t)
            sensitivities=active/(absolute+eps)/d
            count=active.mean(-1,keepdim=True)/threshold
            slots=ids[...,i:i+2]
            weights=torch.cat(((1.-w)*count,w*count),-1)
            sensitivities=sensitivities.scatter_add(-1,slots,-weights)
            g[17]=-z.square()*sensitivities*c.sign()
    if 27 in rows:
        y[27]=((c.pow(4)/(v.square()+eps)).mean(-1,keepdim=True)-3.).clamp(-3.,20.)
        if gradient:
            g[27]=4./d*c.pow(3)/(v.square()+eps)*(y[27]<20.)
    if 28 in rows:
        f=torch.fft.rfft(c,dim=-1)
        energy=f.abs().square()+eps
        total=energy.sum(-1,keepdim=True)
        prob=energy/total
        info=-prob.log()/math.log(prob.size(-1))
        y[28]=(prob*info).sum(-1,keepdim=True)
        if gradient:
            spectral=f*((info-y[28])/total)
            # Real inverse FFT already doubles the conjugate pairs.
            spectral[...,0]*=2
            if d%2==0:
                spectral[...,-1]*=2
            g[28]=torch.fft.irfft(spectral,n=d,dim=-1,norm="forward")
    if 10 in rows or 48 in rows:
        if recent.size(-2)<7:
            raise ValueError("Rolling regulations require the prior seven actual states")
        hist=torch.cat((recent[...,-7:,:],t.unsqueeze(-2)),-2)
        s=hist.var(-2,unbiased=False)+eps
        deriv=(t-hist.mean(-2))*.25
        if 10 in rows:
            prev=recent[...,-1,:]
            prev_v=prev.var(-1,unbiased=False,keepdim=True)+eps
            diff=t-prev
            delta=.5*((v-prev_v)/(v+eps)).square()
            y[10]=((diff.square()/(s+eps)).mean(-1,keepdim=True)+delta+eps).sqrt()
            if gradient:
                rate=diff/(s+eps)
                g[10]=(rate-.5*rate.square()*deriv)/(d*y[10])
        if 48 in rows:
            mu=s.mean(-1,keepdim=True)
            std=s.std(-1,unbiased=False,keepdim=True)
            y[48]=std/(mu+eps)
            if gradient:
                g[48]=deriv*((s-mu)/std.clamp_min(1.e-12)-y[48])/(d*(mu+eps))
    values=torch.cat([y[k] for k in rows],-1)
    if gradient:
        return values,torch.stack([g[k] for k in rows],-2)
    return values


@dataclass(frozen=True)
class ShapePlan:
    group: str = "shape"
    steps: int = 12
    order: int = 0
    ridge: float = 1.e-7
    keep_mean: bool = True
    protect: int = 0
    pin: int = 0
    quantile_width: float = 0.


class ShapeController(GramMotion):
    """A projected Newton iteration on the actual fixed-lag manifold."""
    def __init__(self,model,reference,point,scale,plan=ShapePlan()):
        super().__init__(model,reference,order=plan.order)
        if plan.steps<0 or plan.ridge<=0. or (plan.order>0 and plan.keep_mean):
            raise ValueError("Fixed-lag trajectories require a common mean and positive damping")
        self.plan=plan
        self.point=self.w1.new_tensor(point)
        self.scale=self.w1.new_tensor(scale)
        if self.point.shape!=(50,) or self.scale.shape!=(50,) or self.scale.min()<=0:
            raise ValueError("Need the full frozen reference")
        if (plan.protect not in (0,4,12) or plan.pin<0 or plan.pin+plan.protect>=model.d_model-10
                or plan.quantile_width<0. or (plan.order and (plan.protect or plan.pin))):
            raise ValueError("Protection requires room on the variance sphere")
        self.fixed=self._protected(model,plan) if plan.protect or plan.pin else None
        self.rows=SUBSETS[plan.group]
        self.early=tuple(k for k in self.rows if k not in (10,48))
        self.rates=self.w1.new_tensor([1.,.5,.25,.125,.03125,0.])
        self.eyes={len(rows):torch.eye(len(rows),device=self.w1.device,dtype=self.w1.dtype)
                   for rows in (self.early,self.rows)}

    def _protected(self,model,plan):
        """Linear pose covectors at the output of LayerNorm plus stiff directions.

        The pose correction head evolves after calibration. No weights of
        that readout are used in the controller, including during deployment.
        """
        d=model.d_model
        directions=[self.w1.new_ones(1,d)]
        if plan.protect:
            p=model.unembed.weight[:plan.protect].detach().double()
            directions.append(p*model.ln_f.weight.detach().double())
        if plan.pin:
            # Changes in a stiff left singular direction of the direct map
            # can require a very large correction in the original input.
            _,_,vt=torch.linalg.svd(self.inv1@self.inv2)
            directions.append(vt[:plan.pin])
        q,r=torch.linalg.qr(torch.cat(directions,0).T,mode="reduced")
        if r.diagonal().abs().min()<1.e-8:
            raise ValueError("Degenerate protected subspace")
        return q[:,1:].T.contiguous()

    def shape(self,history,h):
        parallel,tangent,radius,span=self.basis(history,h)
        fixed=parallel+(h.double().mean(-1,keepdim=True) if self.plan.keep_mean else 0.)
        if (tangent.norm(dim=-1)<1.e-10).any():
            raise ArithmeticError("No free direction")
        if not torch.is_tensor(radius):
            radius=h.new_full((len(h),1),radius,dtype=torch.float64)
        if self.fixed is not None:
            f=self.fixed
            coeff=tangent@f.T
            keep=self.plan.protect
            # Raw projections and projections after LayerNorm scale differently.
            eps=self.model.ln_f.eps*h.shape[-1]
            contrast=((radius.square()+eps)/(tangent.square().sum(-1,keepdim=True)+eps)).sqrt()
            pose=coeff[:,:keep]*contrast
            room=(radius.square()-pose.square().sum(-1,keepdim=True)).clamp_min(1.e-12)
            pins=coeff[:,keep:]
            # Retain freedom outside the protected subspace even on a shock.
            cap=(.75*room).sqrt()/pins.norm(dim=-1,keepdim=True).clamp_min(1.e-12)
            pinned=pins*cap.clamp_max(1.)
            locked=torch.cat((pose,pinned),-1)
            radius=(room-pinned.square().sum(-1,keepdim=True)).sqrt()
            fixed=fixed+locked@f
            tangent=tangent-coeff@f
        u=F.normalize(tangent,dim=-1)
        return self.fit(fixed,u,radius,span,history.double())

    def fit(self,fixed,u,radius,span,history):
        rows=self.rows if history.size(1)>=7 else self.early
        if not rows or not self.plan.steps:
            return fixed+radius*u
        idx=[r-1 for r in rows]
        goal=self.point[idx]
        scale=self.scale[idx]
        eye=self.eyes[len(rows)]
        rates=self.rates[:,None]
        choices=len(rates)
        sequences=history[:,None].expand(-1,choices,-1,-1)
        for k in range(self.plan.steps):
            z=fixed+radius*u
            value,g=shape_rows(z,history,rows,gradient=True)
            error=(value-goal)/scale
            if z.device.type=="cpu" and error.abs().max()<1.e-8:
                break
            if self.plan.quantile_width and 17 in rows:
                # The Hill order statistic changes its active channels at
                # a rank swap. Use a distributed proposal near the chosen
                # quantile, but accept steps only on the exact statistics.
                c=z-z.mean(-1,keepdim=True)
                a=c.abs()
                cut=torch.quantile(a,.1,dim=-1,keepdim=True)
                width=self.plan.quantile_width*c.square().mean(-1,keepdim=True).sqrt()
                density=torch.softmax(-.5*((a-cut)/width).square(),dim=-1)
                floor=cut+.001
                active=(a+1.e-5>floor).to(z)
                dm=active/(a+1.e-5)/z.size(-1)-active.mean(-1,keepdim=True)*density/floor
                index=rows.index(17)
                g[:,index]=-(value[:,index:index+1]-1.).square()*dm*c.sign()
            g=g-g.mean(-1,keepdim=True)
            if self.fixed is not None:
                g=g-((g@self.fixed.T)@self.fixed)
            if span is not None:
                hist,inv=span
                g=g-((g@inv.transpose(-1,-2))@hist)
            g=g-(g*u[:,None]).sum(-1,keepdim=True)*u[:,None]
            J=g*radius[:,None]/scale[:,None]
            lhs=J@J.transpose(-1,-2)+self.plan.ridge*eye
            v=torch.linalg.solve_ex(lhs,error[...,None])[0]
            step=(J.transpose(-1,-2)@v).squeeze(-1)
            direction=F.normalize(u[:,None]-rates*step[:,None],dim=-1)
            candidates=fixed[:,None]+radius[:,None]*direction
            quality=((shape_rows(candidates,sequences,rows)-goal)/scale).square().sum(-1)
            best=quality.argmin(-1)
            u=direction.gather(1,best[:,None,None].expand(-1,1,u.size(-1))).squeeze(1)
        return fixed+radius*u

    def desired(self,history,h):
        return self.shape(history,h)


def burn_radius(point,width=96,branch=-1):
    """Choose the reported variance branch, accounting for the regularizer."""
    if branch not in (-1,1):
        raise ValueError("An inhibition branch is either +1 or -1")
    var=width/(2.*math.pi*math.e)*(1.+branch*float(point[44]))-1.e-5
    if var<=0.:
        raise ValueError("Invalid variance branch")
    return math.sqrt(width*var)
