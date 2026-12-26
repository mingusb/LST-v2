"""A compatible seven-lag experiment with two independently recorded drives.

The setpoint is frozen before an episode. Sphere fitting and the two command
solves propose real inputs. Only the subsequent ordinary forward pass
determines the actual observations, predictions and memory for the next step.
"""
import math

import torch
from torch.nn import functional as F

from .governor import Controlled,GramMotion
from .isometric import shape_rows


LOCAL={
    "motion":(), "power":(27,28), "moments":(16,27,28), "spread":(16,17,27,28),
    "iso":(27,28,48), "moving":(10,27,28,48), "both":(10,16,27,28,48),
    "full":(10,16,17,27,28,48),
}


def projection(v,u):
    return (v*u).sum(-1,keepdim=True)


def fit_camera(raw,h,prev,mixed,align,past,ratio,eps=1.e-5):
    """Nearest directional match on the intersection of two cones.

    Set the angle to the new and preceding state, then use the remaining
    components to meet the mixing ratio. The magnitude solves a quadratic.
    If the desired intersection is empty, use the boundary solution and
    retain the measured residual. The caller never suppresses such misses.
    """
    if not (0.<ratio<1. and abs(align)<1. and 0.<=past<1.):
        raise ValueError("Require interior camera angles and a subunit mixing ratio")
    x=F.normalize(h,dim=-1)
    pivot=prev-x*projection(prev,x)
    y=F.normalize(pivot,dim=-1)
    k=F.normalize(prev,dim=-1)
    sign=torch.where(projection(k,raw)>=0.,1.,-1.).to(raw)
    v=(past*sign-align*projection(k,x))/projection(k,y).clamp_min(1.e-12)
    max_v=math.sqrt(1.-align*align)
    common=x*align+y*v.clamp(-max_v,max_v)
    radius=(1.-projection(common,common)).clamp_min(0.).sqrt()
    def tangent(t):
        return t-projection(t,x)*x-projection(t,y)*y
    free=tangent(mixed)
    z=F.normalize(free,dim=-1)
    original=F.normalize(tangent(raw),dim=-1)
    angle=projection(original,z)
    w=F.normalize(original-z*angle,dim=-1)
    a=1.-ratio**2
    b=projection(mixed,mixed)-ratio**2*eps
    lower=((a*b).clamp_min(0.).sqrt()-projection(mixed,common))/(
          radius*free.norm(dim=-1,keepdim=True)).clamp_min(1.e-12)
    cos=torch.maximum(angle,lower+1.e-6).clamp(-1.,1.)
    direction=common+radius*(z*cos+w*(1.-cos.square()).clamp_min(0.).sqrt())
    dot=projection(mixed,direction)
    disc=(dot.square()-a*b).clamp_min(0.).sqrt()
    small=(dot-disc)/a
    large=(dot+disc)/a
    desired=projection(raw,direction)
    magnitude=torch.where((small-desired).abs()<(large-desired).abs(),small,large)
    return direction*magnitude.clamp_min(1.e-7)


def residual(h,middle,inv,eps=1.e-5):
    """Block update ratio and its derivative when first-layer inputs move."""
    length=lambda v:(v.square().sum(-1,keepdim=True)+eps).sqrt()
    diff=h-middle
    up,base=length(diff),length(middle)
    val=up/base
    gh=diff/(up*base)
    gf=-gh-val*middle/base.square()
    return val,gh+gf@inv


def reserve_readout(fixed,tangent,radius,span,proposal,axes,eps,fraction):
    """Use part of the innovation to follow the raw, pre-residual pose.

    On the constant sphere LayerNorm has a fixed denominator. The specified
    unembedding rows therefore become affine constraints. Reserve their
    minimum-length component in the tangent plane and allow the nonlinear
    solver to move in the remaining directions. Saturation deliberately
    trades pose error for a nonzero radius. Never edit the model outputs.
    """
    if not 0.<fraction<1.:
        raise ValueError("Reserve an interior fraction of the innovation")
    a=axes-axes.mean(-1,keepdim=True)
    local=a.expand(len(fixed),-1,-1)
    if span is not None:
        past,dual=span
        local=local-((local@dual.transpose(-2,-1))@past)
    pair=local@local.transpose(-2,-1)
    inverse=torch.linalg.solve(pair,local)
    origin=proposal-proposal.mean(-1,keepdim=True)
    desired=((fixed.square().sum(-1,keepdim=True)+radius.square())/fixed.size(-1)+eps).sqrt()
    raw_scale=(origin.square().mean(-1,keepdim=True)+eps).sqrt()
    difference=(origin*(desired/raw_scale)-fixed)@a.T
    reserved=(difference[:,None]@inverse).squeeze(1)
    cap=fraction*radius
    reserved=reserved*(cap/reserved.norm(dim=-1,keepdim=True).clamp_min(1.e-15)).clamp_max(1.)
    leftover=(radius.square()-reserved.square().sum(-1,keepdim=True)).sqrt()
    free=tangent-((tangent[:,None]@inverse.transpose(-2,-1))@local).squeeze(1)
    if not torch.isfinite(free).all() or (free.norm(dim=-1)<1.e-11).any():
        raise ArithmeticError("No independent direction for the visual innovation")
    basis=(local,inverse) if span is None else (torch.cat((past,local),1),torch.cat((dual,inverse),1))
    return fixed+reserved,free,leftover,basis


class Trajectory(GramMotion):
    def __init__(self,model,motion,point,scale,group,steps=16,width=.04,protect=0,fraction=.8):
        super().__init__(model,motion,order=7)
        self.point=self.w1.new_tensor(point)
        self.scale=self.w1.new_tensor(scale)
        self.block=group.startswith("block_")
        self.local=LOCAL[group.removeprefix("block_")]
        self.steps=steps
        self.axes=None
        self.refine_camera=False
        if protect:
            if not 1<=protect<=12:
                raise ValueError("Only use the frozen base pose readout")
            self.axes=(model.unembed.weight[:protect]*model.ln_f.weight).detach().double()
            self.fraction=fraction
        self.anneal=width
        self.align,self.past,self.ratio=map(float,self.point[[35,40,41]])
        self.rates=self.point.new_tensor([1.,.5,.25,.1,.03,0.])

    def select(self,history,h0,f0):
        """Rotate each innovation in the complement of the previous seven states."""
        fixed,tangent,radius,span=self.basis(history,h0)
        if not torch.is_tensor(radius):
            radius=fixed.new_full((len(fixed),1),radius)
        if self.axes is not None:
            fixed,tangent,radius,span=reserve_readout(fixed,tangent,radius,span,h0,self.axes,
                                                       self.model.ln_f.eps,self.fraction)
        u=F.normalize(tangent,dim=-1)
        full=history.size(1)==7
        shape=self.local if full else tuple(k for k in self.local if k not in (10,48))
        block=self.block and full
        rows=shape+((35,) if block else ())
        if not rows:
            return fixed+radius*u
        goal=self.point[[k-1 for k in rows]]
        units=self.scale[[k-1 for k in rows]]
        penalty=2.e-9*torch.eye(len(rows),device=fixed.device,dtype=fixed.dtype)
        memory=history.double()
        bank=memory[:,None].expand(-1,len(self.rates),-1,-1)
        def evaluate(h,grad):
            values=[]
            jac=[]
            if shape:
                result=shape_rows(h,memory if grad else bank,shape,gradient=grad)
                if grad:
                    y,g=result
                    if 17 in shape and self.anneal and i<self.steps//2:
                        # A broad proposal early in the solve, followed by the
                        # exact derivative of the selected order statistics.
                        c=h-h.mean(-1,keepdim=True)
                        a=c.abs()
                        q=torch.quantile(a,.1,dim=-1,keepdim=True)
                        width=self.anneal*c.square().mean(-1,keepdim=True).sqrt()
                        w=torch.softmax(-.5*((a-q)/width).square(),dim=-1)
                        active=(a+1.e-5>q+.001).to(h)
                        j=shape.index(17)
                        dm=active/(a+1.e-5)/h.size(-1)-active.mean(-1,keepdim=True)*w/(q+.001)
                        g[:,j]=-(y[:,j:j+1]-1.).square()*dm*c.sign()
                    values.append(y)
                    jac.append(g)
                else:
                    values.append(result)
            if block:
                first=f0+(h-h0)@self.inv2.T if grad else f0[:,None]+(h-h0[:,None])@self.inv2.T
                y,g=residual(h,first,self.inv2)
                values.append(y)
                if grad:
                    jac.append(g.unsqueeze(-2))
            e=(torch.cat(values,-1)-goal)/units
            if not grad:
                return e
            g=torch.cat(jac,-2)
            g=g-g.mean(-1,keepdim=True)
            if span is not None:
                past,inv=span
                g=g-((g@inv.transpose(-1,-2))@past)
            g=g-projection(g,u[:,None])*u[:,None]
            return e,g*radius[:,None]/units[:,None]
        for i in range(self.steps):
            error,j=evaluate(fixed+radius*u,True)
            if error.device.type=="cpu" and error.abs().max()<2.e-9:
                break
            jt=j.transpose(-1,-2)
            coeff=torch.linalg.solve_ex(j@jt+penalty,error[...,None])[0]
            delta=(jt@coeff).squeeze(-1)
            candidates=F.normalize(u[:,None]-self.rates[:,None]*delta[:,None],dim=-1)
            cost=evaluate(fixed[:,None]+radius[:,None]*candidates,False).square().sum(-1)
            best=cost.argmin(-1)
            u=candidates.gather(1,best[:,None,None].expand(-1,1,u.shape[-1])).squeeze(1)
        return fixed+radius*u

    @torch.no_grad()
    def step(self,x,state,return_attn=False,*,arrival=None):
        if x.size(1)!=1:
            raise ValueError("One live exposure required")
        model=self.model
        raw=model.encode_inputs(x,pos_offset=state.trunk.step_idx)
        if arrival is not None:
            raw=raw+arrival
        pre=model.step_encoded(x,raw,state.trunk,False)
        h=pre[2]["h_src"][:,0].double()
        f=pre[2]["h_in"][:,0].double()
        m=pre[2]["h_dest"][:,0].double()
        wanted=self.select(state.history,h,f)
        mixed=m+((wanted-h)@self.inv2.T)@self.inv1.T
        if state.history.size(1)==7:
            previous=state.history[:,-1].double()
            initial=raw[:,0].double()
            fit=fit_camera(initial,wanted,previous,mixed,self.align,self.past,self.ratio)
            if self.refine_camera:
                if raw.dtype!=torch.float32:
                    raise ValueError("The rolling controller requires float32 activations")
                from .drive_geometry import window_drive
                ix=[35,40,41]
                fit,_=window_drive(torch,initial,fit,wanted,previous,mixed,self.point[ix],self.scale[ix])
            b=fit.to(raw)[:,None]
        else:
            b=raw
        gated=b if state.trunk.z_prev_s is None else self.gate(b,state.trunk.z_prev_s)[0]
        command=mixed[:,None].to(raw)-gated
        y,trunk,info=model.step_driven(x,b,state.trunk,return_attn,gate_drive=command)
        err=(info["h_src"][:,0]-wanted).abs().amax(-1)
        if not torch.isfinite(y).all() or err.max()>2.e-4:
            raise ArithmeticError("Nonfinite prediction or mismatched drive")
        norm=raw[:,0].norm(dim=-1).clamp_min(1.e-8)
        top=(b-raw)[:,0].norm(dim=-1)/norm
        mid=command[:,0].norm(dim=-1)/norm
        info.update(intervention=torch.hypot(top,mid),gate_action=mid,visual_action=top,
                    target_error=err,original_drive=raw,original_hidden=pre[2]["h_src"],
                    original_prediction=pre[0])
        hist=torch.cat((state.history[:,-6:],info["h_src"]),1)
        return y,Controlled(trunk,hist,info["h_in"]),info
