"""A downstream decoder for a controlled trajectory.

Each branch reads only a prefix of *attained* hidden states. Neither the
unconstrained teacher nor an unmodified visual feature enters the decoder.
The target trajectory is an offline supervision signal during fitting.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stationarity import gram
from .sensors import POSE


@torch.no_grad()
def paired_states(controller,x):
    """Efficient offline feature collection on observed training clips.

    Batch only the within-exposure ViT. A separate copy of the original
    cache and feedback vector forms a latent regression target.
    """
    m=controller.model
    if m.training or x.ndim!=3 or m.pos_emb is not None:
        raise ValueError("Use a frozen rotary video LRT")
    cap=m.cfg.transformer.max_cache_len
    # Vision encoder has no frame-to-frame computations.
    flat=x.reshape(-1,1,x.shape[-1])
    z=torch.cat([m.encode_inputs(p) for p in flat.split(192)]).view(len(x),x.size(1),-1)
    teacher_cache=[None,None]
    actual_cache=[None,None]
    teach=None
    last=None
    target=[]
    trace=[]
    penalty=[]
    hist=z[:,:0]
    for t in range(x.size(1)):
        b=z[:,t:t+1]
        _,teach,_,_=m._run_trunk_step(b,teach,teacher_cache,t,cap)
        trial,h,_,_=m._run_trunk_step(b,last,list(actual_cache),t,cap)
        drive,wanted=controller.propose(b,h,trial,hist,last)
        _,last,_,_=m._run_trunk_step(drive[:,None],last,actual_cache,t,cap)
        penalty.append((last[:,0]-wanted).abs().max())
        hist=torch.cat((hist[:,-6:],last),1)
        trace.append(last)
        target.append(teach)
    error=float(torch.stack(penalty).max())
    actual,teacher=torch.cat(trace,1),torch.cat(target,1)
    if not torch.isfinite(actual).all() or not torch.isfinite(teacher).all() or error>2.e-4:
        raise ArithmeticError("Missed controlled state in offline features")
    return actual,teacher,error


def coefficients(reference,order):
    """Residual of the orthogonal prediction onto the preceding states."""
    if order not in range(8):
        raise ValueError("Require order 0 through 7")
    cov=gram(reference["lags"][:order+1])
    return np.linalg.solve(cov[:-1,:-1],cov[:-1,-1])


def innovation(history,reference,order):
    """Current deviation from the seven-state span, using the fixed target."""
    k=min(order,history.size(-2)-1)
    if k==0:
        return history[...,-1,:]
    weights=history.new_tensor(coefficients(reference,k))
    return history[...,-1,:]-(history[...,-k-1:-1,:]*weights[:,None]).sum(-2)


def features(h,reference,order):
    """One feature vector at each exposure, constructed from hidden states."""
    if h.ndim!=3 or h.size(1)<8:
        raise ValueError("Need a sequence of at least eight states")
    first=[innovation(h[:,:i+1],reference,order)[:,None] for i in range(7)]
    rest=h.unfold(1,8,1).transpose(-1,-2)
    u=torch.cat(first+[innovation(rest,reference,order)],1)
    d1=F.pad(h.diff(dim=1),(0,0,1,0))
    d2=F.pad(h.diff(dim=1,n=2),(0,0,2,0))
    return torch.cat([F.normalize(t,dim=-1)*np.sqrt(t.size(-1)) for t in (h,d1,d2,u)],-1)


class Decoder(nn.Module):
    """A finite causal readout with a separate small residual pose head."""
    def __init__(self,d=96,view="motion",hidden=256):
        super().__init__()
        if view not in ("state","innovation","motion"):
            raise ValueError(view)
        self.view=view
        self.d=d
        self.read=nn.Sequential(nn.Linear(4*d,hidden),nn.LayerNorm(hidden),nn.SiLU(),
                       nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,d))
        self.pose=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,POSE))
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)

    def forward(self,observed):
        if self.view=="state":
            observed=F.pad(observed[...,:self.d],(0,3*self.d))
        if self.view=="innovation":
            observed=F.pad(observed[...,-self.d:],(3*self.d,0))
        code=self.read(observed)
        return code,self.pose(F.layer_norm(code,(self.d,)))


def pose_prediction(model,code,offset):
    x=model.ln_f(code)
    y=model.unembed(x)[...,:POSE]
    return y+model.extra_pose(x)+offset
