"""Per-window training penalties for all50 (20), fixed38 (8) and zone29 (4).

The dense loss computes only the selected rows. The separate audit still
reports all 50 values, regardless of the fitted objective set.
"""
import math
import torch
from torch.nn import functional as F
from ..objectives import POLICIES,path_rows
from .sensors import POSE, SMALL

ROWS=(10,16,17,24,25,26,27,28,29,30,31,32,35,36,41,42,43,45,47,48)
PATHS={key:path_rows(ROWS,key) for key in POLICIES}


def summaries(traces,model,prediction,targets,eps=1.e-5,*,objective_set="all50"):
    """Return the requested per-window features in their original order."""
    if objective_set not in PATHS:
        raise ValueError("Unexpected path objective set")
    path=traces.h_src
    d=path.shape[-1]
    history=path.unfold(1,8,1).transpose(-2,-1)
    h,prev,older=(history[:,:,k,:] for k in (-1,-2,-3))
    center=h-h.mean(-1,keepdim=True)
    var=h.var(-1,unbiased=False)+eps
    norm2=lambda x:x.square().sum(-1)
    norm=lambda x:(norm2(x)+eps).sqrt()
    kurtosis=(center.pow(4)/(var.square()[...,None]+eps)).mean(-1)-3.
    powers=torch.fft.rfft(center,dim=-1).abs().square()+eps
    p=powers/powers.sum(-1,keepdim=True)
    entropy=-(p*p.log()).sum(-1)/math.log(p.size(-1))
    a=traces.attention_path.clamp_min(eps)
    a=a/a.sum(-1,keepdim=True)
    heads=a.size(2)
    mix=.5*(a[:,:,:,None]+a[:,:,None])
    delta=a[:,:,:,None]*(a.log()[:,:,:,None]-mix.log())
    jsd=delta.sum((-3,-2,-1)).clamp_min(0.)/(heads*(heads-1))
    desired=d/(2.*math.pi*math.e)
    if objective_set=="zone29":
        kept={27:kurtosis.clamp(-3.,20.),28:entropy,32:jsd,45:(var-desired).abs()/desired}
        return torch.stack([kept[r] for r in PATHS[objective_set]],dim=-1)
    source=traces.source_inputs[:,7:]
    residual=norm(h-source)/norm(source)
    bu=traces.h_pre_dest[:,7:]
    mixed=traces.h_dest_mixed[:,7:]
    innovation=torch.linalg.vector_norm(mixed-bu,dim=-1)/norm(bu)
    kept={27:kurtosis.clamp(-3.,20.),28:entropy,32:jsd,35:residual,
          36:F.cosine_similarity(bu,h,dim=-1),41:F.cosine_similarity(bu,prev,dim=-1).abs(),
          42:innovation,45:(var-desired).abs()/desired}
    if objective_set!="all50":
        return torch.stack([kept[r] for r in PATHS[objective_set]],dim=-1)
    oldvar=prev.var(-1,unbiased=False)+eps
    ref=history.detach().var(-2,unbiased=False)+eps
    d1=h-prev
    d0=prev-older
    velocity=((d1.square()/(ref+eps)).mean(-1)+.5*((var-oldvar)/(var+eps)).square()+eps).sqrt()
    potential=((center.square()/(var[...,None]+eps)+1.e-3).log().mean(-1)+1.27036).clamp(-3.,3.).exp()
    # Linear interpolation at q=.1 gives the same floor as torch.quantile,
    # with a fixed index that is safe in a captured CUDA graph.
    absolute=center.abs()
    quantile=(d-1)*.1
    lo=math.floor(quantile)
    values=absolute.detach().sort(-1).values
    floor=torch.lerp(values[...,lo],values[...,lo+1],quantile-lo)+.001
    hill=1.+1./((((absolute+eps)/floor[...,None]).log()).clamp_min(0.).mean(-1)+.1)
    relative=history-history.mean(-2,keepdim=True)
    radii=norm(relative)
    branch=radii[:,:,-1]/(radii[:,:,-2]+eps)
    def corr(lag):
        return F.cosine_similarity(relative[:,:,lag:],relative[:,:,:-lag],dim=-1).mean(-1)
    decay=corr(4)/(corr(1).abs()+.1)
    spread=radii.std(-1,unbiased=False)/(radii.mean(-1)+eps)
    jerk=norm(d1-d0)/(norm(d1)+.001)
    storage=((relative[:,:,-1]*relative[:,:,-2]).sum(-1)/(radii[:,:,-1]*radii[:,:,-2]+eps)).square()
    # The observed next thumbnail is supervised data. Do not substitute
    # a pose label, a guess from the network, or the current frame.
    error=targets[:,7:,POSE:SMALL]-prediction[:,7:,POSE:SMALL].detach()
    plus=model.generec_coupler.clamp_plus_source(h,F.pad(error,(POSE,0)))
    surprise=torch.linalg.vector_norm(plus-h,dim=-1)/norm(h)
    turn=(d1*d0).sum(-1)/(norm2(d1)*norm2(d0)+eps**2).sqrt()
    iso=history.var(-2,unbiased=False)+eps
    full={**kept,10:velocity,16:potential,17:hill,24:norm2(d1)/(2.*d*var+eps),
          25:branch,26:decay,29:spread,30:jerk,31:storage,43:surprise,
          47:turn.clamp(-.999,.999).acos()/math.pi,48:iso.std(-1,unbiased=False)/(iso.mean(-1)+eps)}
    return torch.stack([full[r] for r in ROWS],dim=-1)


class PathPenalty:
    """The coefficient of each surviving term is unchanged in reduced fits."""
    def __init__(self,profile,device,strength=.14,*,objective_set="all50"):
        self.strength=strength
        self.objective_set=objective_set
        self.rows=path_rows(ROWS,objective_set)
        self.center=torch.tensor([profile.center[i-1] for i in self.rows],device=device)
        self.scale=torch.tensor([profile.scale[i-1] for i in self.rows],device=device)

    def __call__(self,traces,model,prediction,targets):
        measured=summaries(traces,model,prediction,targets,objective_set=self.objective_set)
        errors=(measured-self.center)/self.scale
        penalty=(errors.square()+.04).sqrt()-.2
        return self.strength*penalty.mean()*(len(self.rows)/len(ROWS))
