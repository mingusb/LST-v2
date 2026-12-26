"""A causal prefix for rolling control and a local quantile fit."""
from dataclasses import replace
import math

import torch

from .servo import FlowServo


def hill_direction(h,metric,residual,span):
    """Spread the correction across coordinates near the 10th percentile.

    Forward values are always computed with the actual two order statistics.
    In the final approach use the exact derivative. Further away use a
    neighborhood sized by the current discrepancy in the tail estimate.
    """
    c=h-h.mean(-1,keepdim=True)
    a=c.abs()
    d=a.shape[-1]
    scale=c.square().mean(-1,keepdim=True).sqrt()
    rank=.1*(d-1)
    i=int(rank)
    ordered,ix=a.sort(-1)
    weight=h.new_tensor([1.-(rank-i),rank-i])
    floor=(ordered[:,i:i+2]*weight).sum(-1,keepdim=True)+.001
    width=scale*(span*residual.abs()).clamp(1.e-6,.090)
    smooth=(-.5*((a-floor+.001)/width.clamp_min(1.e-8)).square()).softmax(-1)
    exact=torch.zeros_like(a).scatter(1,ix[:,i:i+2],weight.expand(len(h),-1))
    alpha=(residual.abs()/.012).clamp_max(1.)
    w=exact+alpha*(smooth-exact)
    active=(a+1.e-5>floor).to(a)
    grad=active/(a+1.e-5)/d-active.mean(-1,keepdim=True)*w/floor
    grad=-(metric-1.).square()*grad*c.sign()
    return grad-grad.mean(-1,keepdim=True)


def smooth_hill_gradient(h,value,band):
    """Continuous search direction for the exact tail-spread residual.

    Mirror the kernel at zero. Close to zero the influences of both signs
    cancel, preventing a jump as an activation changes sign. Use the same
    finite bandwidth all the way to convergence. The true quantile and
    positive log excess are still evaluated after every move.
    """
    c=h-h.mean(-1,keepdim=True)
    scale=c.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-8)
    q=torch.quantile(c.abs(),.1,dim=-1,keepdim=True)
    width=scale*band
    weights=torch.stack((c-q,c+q),1)/width[:,None]
    weights=(-.5*weights.square()).flatten(1).softmax(-1).reshape_as(weights)
    quantile=weights[:,0]-weights[:,1]
    soft=(c.square()+(.009*scale).square()).sqrt()
    m=((soft-q-.001)/(.35*width)).sigmoid()
    derivative=m*c/(soft*(soft+1.e-5)*h.size(-1))
    derivative=derivative-m.mean(-1,keepdim=True)*quantile/(q+.001)
    grad=-(value-1.).square()*derivative
    return grad-grad.mean(-1,keepdim=True)


def smooth_product_gradient(hidden,value,variance_floor):
    """Regularize the search direction around channels close to the mean.

    At a floor of .001 this is the derivative of the actual diagnostic.
    A larger floor only modifies the trial direction. The acceptance check
    and every residual use the original floor. Differentiate the centering
    and the normalizing variance as well as the channel log terms.
    """
    c=hidden-hidden.mean(-1,keepdim=True)
    var=hidden.var(-1,unbiased=False,keepdim=True)+2.e-5
    denom=c.square()+variance_floor*var
    radial=(c.square()/denom).mean(-1,keepdim=True)/var
    g=c*(2./c.size(-1))*value*(1./denom-radial)
    g=g*((value>math.exp(-3.))&(value<math.exp(3.)))
    return g-g.mean(-1,keepdim=True)


class GuidedFlow(FlowServo):
    """During filling, use a shorter list that requires only a single lag.

    Never duplicate an observation to fill the history or reinitialize it.
    The prefix and the live controller update the same state and cache.
    """
    def __init__(self,model,point,scale,settings,*,pace,primer=None,span=0.):
        super().__init__(model,point,scale,settings,pace=pace)
        self.span=span
        self.primer=None
        if primer:
            self.primer=FlowServo(model,point,scale,replace(settings,group=primer,steps=64),
                                  pace="short")
            self.primer.minimum_history=1
            if set(self.primer.active)&{10,17,25,26,29,30,31,47,48}:
                raise ValueError("Prefix corrections may only require one previous state")

    def linearize(self,iteration,x,*params):
        # Use the exact derivative after the smooth part of the solve.
        # This schedule is local to an exposure and carries no extra memory.
        if iteration>=getattr(self,"sharpen_at",self.settings.steps):
            return super().evaluate(x,*params,gradient=True)
        result=self.evaluate(x,*params,gradient=True)
        width=getattr(self,"log_floor",None)
        if width is None or 16 not in self.active:
            return result
        e,j=result
        index=self.active.index(16)
        value=e[:,index:index+1]*self.units[index]+self.goal[index]
        hidden=params[3]+x[:,self.width:]@self.recolor@self.depth.T
        prop=smooth_product_gradient(hidden,value,width)
        j[:,index,self.width:]=(prop/self.units[index])@self.depth@self.recolor.T
        return e,j

    def evaluate(self,change,b0,m0,f0,h0,hist,gradient=False):
        result=super().evaluate(change,b0,m0,f0,h0,hist,gradient)
        if not gradient or not self.span or 17 not in self.active:
            return result
        e,j=result
        slot=self.active.index(17)
        raw=e[:,slot:slot+1]*self.units[slot]+self.goal[slot]
        h=h0+change[:,self.width:]@self.recolor@self.depth.T
        if getattr(self,"kernel_gain",0.):
            proposal=self.kernel_gain*smooth_hill_gradient(h,raw,self.span)
        else:
            proposal=hill_direction(h,raw,e[:,slot:slot+1],self.span)
        j[:,slot,self.width:]=(proposal/self.units[slot])@self.depth@self.recolor.T
        return e,j

    def step(self,x,state,return_attn=False,*,arrival=None):
        if self.primer is not None and 0<state.history.size(1)<7:
            return self.primer.step(x,state,return_attn,arrival=arrival)
        return super().step(x,state,return_attn,arrival=arrival)


def window_spread(x,hist):
    """Proxy used only while filling a real prefix of length two through seven."""
    stack=torch.cat((hist,x[:,None]),1)
    if not 2<=stack.shape[1]<=7:
        raise ValueError("Expected a partial history and one new state")
    v=stack.var(1,unbiased=False)+1.e-5
    mean=v.mean(-1,keepdim=True)
    std=v.std(-1,keepdim=True,unbiased=False)
    y=std/(mean+1.e-5)
    dv=(x-stack.mean(1))*(2./stack.size(1))
    j=dv*((v-mean)/std.clamp_min(1.e-12)-y)/(x.size(-1)*(mean+1.e-5))
    return y,j


class PartialFlow(FlowServo):
    """Apply a channel spread estimate before all eight frames are available."""
    def __init__(self,model,point,scale,settings):
        super().__init__(model,point,scale,settings,pace="short")
        if 48 in self.active:
            raise ValueError("A complete-window constraint does not belong here")
        self.mean_spread=float(point[47])
        self.unit_spread=float(scale[47])
        self.eye=torch.eye(self.size+1,dtype=self.depth.dtype,device=self.depth.device)
        self.minimum_history=1

    def evaluate(self,change,b0,m0,f0,h0,hist,gradient=False):
        answer=super().evaluate(change,b0,m0,f0,h0,hist,gradient)
        hidden=h0+change[:,self.width:]@self.recolor@self.depth.T
        y,g=window_spread(hidden,hist)
        offset=(y-self.mean_spread)/self.unit_spread
        if not gradient:
            return torch.cat((answer,offset),-1)
        error,j=answer
        g=(g/self.unit_spread)@self.depth@self.recolor.T
        row=torch.cat((torch.zeros_like(g),g),-1)
        return torch.cat((error,offset),-1),torch.cat((j,row[:,None]),1)


class FillFlow(GuidedFlow):
    """Use the real first exposure and progressively fill the seven-state window."""
    def __init__(self,model,point,scale,settings,*,span,kind):
        super().__init__(model,point,scale,settings,pace="short",span=span)
        if kind not in {"local","steady","energy","paced","full","power"}:
            raise ValueError("Unknown initialization")
        first="size_shape" if kind in ("steady","paced","power") else "opening"
        self.opening=FlowServo(model,point,scale,replace(settings,group=first,steps=80),pace="short")
        self.opening.minimum_history=0
        initial="shape_energy" if kind in ("energy","paced","power") else "shape"
        prefix=replace(settings,group=initial,steps=96)
        if kind in ("power","full"):
            self.primer=PartialFlow(model,point,scale,prefix)
        else:
            self.primer=FlowServo(model,point,scale,prefix,pace="short")
        self.primer.minimum_history=1

    def step(self,x,state,return_attn=False,*,arrival=None):
        if not state.history.size(1):
            return self.opening.step(x,state,return_attn,arrival=arrival)
        return super().step(x,state,return_attn,arrival=arrival)
