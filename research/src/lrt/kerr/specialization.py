"""Independent lag contrasts with a shared, fixed attention diversity.

A pair of columns is controlled in each temporal layer. Within each pair
the two deviations cancel per head, and column sums vanish over heads.
No measurement function knows this law. Retrieval uses the new weights.
"""
import torch
from torch import nn


def pair_divergence(x):
    """Sum of the Jensen–Shannon contributions of the selected columns."""
    # For each slot, the mean divergence of ordered pairs is the average
    # of a*log(a) minus the average of m*log(m), with m=(a+b)/2.
    h=x.size(-2)
    m=(x.unsqueeze(-3)+x.unsqueeze(-2))*.5
    return ((x*x.log()).sum((-1,-2))*h-(m*m.log()).sum((-1,-2,-3)))/(h*(h-1))


class PairAttention(nn.Module):
    """Realize a constant pairwise JS contribution with adaptive lag choices."""
    def __init__(self,source,index,target,heads=4,*,orientation=0.):
        if not 0.<=abs(orientation)<=1.:
            raise ValueError("Head orientation prior outside [-1,1]")
        super().__init__()
        if index not in (0,1) or heads!=4:
            raise ValueError("This split requires two layers with four heads")
        self.original=source
        self.index=index
        self.orientation=orientation
        self.slot=slice(2*index,2*index+2)
        p=source.allocation.double()
        p=p/p.sum()
        q=p[self.slot]
        # In the average of two layers at most half the mass of the
        # active layer can move. Leave a small margin for strict positivity.
        radius=.4975*float(q.min())
        self.radius=radius
        self.target=float(target)
        # J(a,b) >= (a-b)^2/(4*(a+b)). The average squared distance
        # over ordered distinct pairs of a zero-mean direction of max
        # magnitude 1 is >= 2*heads/(heads-1)^2.
        lower=2.*heads/(heads-1)**2*radius**2*float((1./(8.*(q+radius))).sum())
        # Some post-burn budgets exceed the bound for an arbitrary
        # direction. Enforce opposite responses within each of two pairs.
        # After normalization, v is (1,-1,u,-u) up to permutation. The
        # divergence is convex and even in u by joint convexity of JS and
        # exchangeability of heads. Its minimum is therefore at zero.
        self.paired=bool(target>=lower)
        if self.paired:
            least=q.new_tensor([1.,-1.,0.,0.])[:,None]*q.new_tensor([1.,-1.])
            lower=float(pair_divergence(q+radius*least))*(1.-1.e-8)
        if not 0.<target<lower:
            raise ValueError(f"Unsupported JS budget {target} for slots {index}, bound {lower}")
        self.register_buffer("mass",p)
        self.register_buffer("basis",q.new_tensor([-1.,1.,-1.,1.]))
        self.register_buffer("sign",q.new_tensor([1.,-1.]))

    def forward(self,weights):
        if weights.size(-1)<4:
            return self.original(weights)
        if weights.size(-1)!=4 or weights.size(-2)!=1 or weights.size(1)!=4:
            raise ValueError("This allocator requires a four-lag, four-head query")
        x=weights[:,:,0,self.slot].double()
        p=self.mass[self.slot]
        change=x[...,0]-x[...,1]
        if self.paired:
            paired=change.reshape(-1,2,2)
            diff=paired[...,0]-paired[...,1]
            centered=torch.stack((diff,-diff),-1).flatten(1)
        else:
            centered=change-change.mean(-1,keepdim=True)
        if self.orientation:
            # A positive lower bound on the norm prevents tiny changes
            # at a tie from reversing the attention contrast. Project onto
            # a fixed axis plus orthogonal data-dependent lag choices.
            # The basis has zero mean and belongs to both admissible spaces.
            coordinate=(centered*self.basis).mean(-1,keepdim=True)
            centered=centered+(self.orientation-coordinate)*self.basis
        norm=centered.abs().amax(-1,keepdim=True)
        direction=torch.where(norm>1.e-9,centered/norm.clamp_min(1.e-9),self.basis)
        offset=direction[...,None]*self.sign
        # Scalar root in a bounded interval. Divergence is convex, starts
        # at its zero minimum and is strictly increasing along this ray.
        lo=torch.zeros_like(norm)
        hi=lo+self.radius
        for _ in range(20):
            mid=(lo+hi)*.5
            js=pair_divergence(p+mid[...,None]*offset)
            small=js[:,None]<self.target
            lo,hi=torch.where(small,mid,lo),torch.where(small,hi,mid)
        # Layer mean halves the change, hence effective amplitude (lo+hi)/2.
        branch=p+(lo+hi)[...,None]*offset
        rest=self.mass[2:] if self.index==0 else self.mass[:2]
        other=rest.expand_as(branch)
        both=(branch,other) if self.index==0 else (other,branch)
        return torch.cat(both,-1).to(weights.dtype).unsqueeze(-2)


def specialize(model,target,*,orientation=0.):
    """Intervene in retrieval itself, before evaluating both checkpoints."""
    if model.training or len(model.layers)!=2 or not model.matched_probes:
        raise ValueError("A frozen, matched model is required")
    a,b=(layer.marginal for layer in model.layers)
    if not torch.equal(a.allocation,b.allocation):
        raise ValueError("This allocation requires identical lag means")
    # The certified radii permit about 59% and 41% of a common budget.
    parts=[PairAttention(source,index,target*f,orientation=orientation) for index,(source,f) in
           enumerate(((a,.585),(b,.415)))]
    for layer,pair in zip(model.layers,parts):
        layer.marginal=pair.eval()
    return model
