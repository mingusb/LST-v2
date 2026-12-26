"""A continuation method for temporal control with a nonsmooth order statistic.

During the first iterations use a tapered neighborhood of adjacent ranks.
Its measure contracts to the exact linear-interpolated quantile before a
command is accepted. Every emitted state is evaluated by the ordinary LRT.
"""
import math
import torch

from .guided import FillFlow,smooth_product_gradient
from .servo import Servo


def tapered_quantile(width,n,like):
    """Normalized weights on quantile ranks. A zero width is exact."""
    if width<0 or n<2:
        raise ValueError("Bad order statistic")
    rank=.1*(n-1)
    i=math.floor(rank)
    v=torch.arange(n,device=like.device,dtype=like.dtype)
    if width==0:
        return (1.-(v-rank).abs()).clamp_min(0.)
    # Convolve the linear interpolation kernel with a discrete Gaussian.
    f=rank-i
    w=(1.-f)*(-.5*((v-i)/width).square()).exp()+f*(-.5*((v-i-1)/width).square()).exp()
    return w/w.sum()


def rank_fit(h,weights,soft):
    """Value and Jacobian of the smoothed tail index at fixed softness."""
    c=h-h.mean(-1,keepdim=True)
    s=(c.square()+soft**2).sqrt()
    a,idx=s.sort(-1)
    q=(a*weights).sum(-1,keepdim=True)+.001
    w=torch.empty_like(c).scatter(1,idx,weights.expand_as(c))
    excess=((s+1.e-5)/q).log()
    if soft>0:
        # A smooth transition through a zero contribution. Scaled in log space.
        temperature=3.*soft
        excess_grad=(excess/temperature).sigmoid()
        tail=torch.nn.functional.softplus(excess/temperature)*temperature
    else:
        excess_grad=(excess>0.).to(c)
        tail=excess.clamp_min(0.)
    y=1.+(tail.mean(-1,keepdim=True)+.1).reciprocal()
    d=excess_grad/((s+1.e-5)*c.size(-1))-excess_grad.mean(-1,keepdim=True)*w/q
    grad=-(y-1.).square()*d*c/s.clamp_min(1.e-14)
    return y,grad-grad.mean(-1,keepdim=True)


class RankFlow(FillFlow):
    """Track the warm-started solution to an exact final pair of equations."""
    def __init__(self,model,point,scale,settings,*,initial,width,end,damping):
        super().__init__(model,point,scale,settings,span=0.,kind=initial)
        if not (17 in self.active and 16 in self.active and 0<end<settings.steps and damping>=1.):
            raise ValueError("Require both shape diagnostics and exact finishing iterations")
        self.rank_index=self.active.index(17)
        self.log_index=self.active.index(16)
        self.force_until=end
        self.schedule=[]
        for i in range(end):
            # Keep the wide kernel for about half the approach. Gradually
            # sharpen. At i=end the unmodified equations take over.
            u=min(1.,1.8*(1.-i/end))
            u=u*u*(3.-2.*u)
            self.schedule.append((tapered_quantile(u*width,self.width,self.depth),
                        u*.021,1.+(damping-1.)*u,.001+.003*u))

    def linearize(self,iteration,x,*params):
        e,j=Servo.evaluate(self,x,*params,gradient=True)
        if iteration>=len(self.schedule):
            return e,j
        weights,soft,damping,floor=self.schedule[iteration]
        h=params[3]+x[:,self.width:]@self.recolor@self.depth.T
        value,grad=rank_fit(h,weights,soft)
        i,k=self.rank_index,self.log_index
        e[:,i]=(value[:,0]-self.goal[i])/self.units[i]
        j[:,i,self.width:]=(grad*damping/self.units[i])@self.depth@self.recolor.T
        prod=e[:,k:k+1]*self.units[k]+self.goal[k]
        g=smooth_product_gradient(h,prod,floor)
        j[:,k,self.width:]=(g/self.units[k])@self.depth@self.recolor.T
        return e,j
