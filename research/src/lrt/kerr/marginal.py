"""Fix the aggregate lag allocation while keeping input-dependent attention."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn


class MarginalAttention(nn.Module):
    """A per-example projection on the head-by-lag probability table.

    Allocation to each time slot is shared across heads in the aggregate.
    The residual table has zero row and column sums. Contract it, only as
    needed, to keep every entry on the positive simplex.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("allocation",torch.full((4,),.25))

    @torch.no_grad()
    def calibrate(self,mass):
        p=torch.as_tensor(mass,dtype=self.allocation.dtype,device=self.allocation.device)
        if p.shape!=(4,) or not torch.isfinite(p).all() or p.min()<=0 or abs(p.sum()-1.)>1.e-5:
            raise ValueError("Expected four positive masses summing to one")
        self.allocation.copy_(p/p.sum())

    def forward(self,weights):
        # Warm-up has fewer available time slots. Use the corresponding
        # suffix with normalized probabilities, including the null option.
        p=self.allocation[-weights.size(-1):]
        p=p/p.sum()
        centered=weights-weights.mean(1,keepdim=True)
        bound=(-centered/p).amax(dim=(1,3),keepdim=True).clamp_min(.99)
        return p+(.99/bound)*centered


@torch.no_grad()
def pilot_reference(profile,root):
    """Replay the exact observation used to define the original pilot vector."""
    from ..criticality import CriticalityEngine
    from ..monitor import score_snapshot
    from .training import load_net
    from .sensors import video_only
    from .assessment import stream
    info=profile.provenance
    folder=Path(info["model"])
    if sha256((folder/"model.pt").read_bytes()).hexdigest()!=info["sha256"]:
        raise ValueError("Pilot checkpoint identity changed")
    with torch.random.fork_rng(devices=[]):
        model,_=load_net(folder,"cpu")
    # Uniform subsampling in probes.calibrate(), in the same order.
    size=min(entry["samples"] for entry in info["splits"])
    block,index=divmod(info["central_index"],size)
    source=info["splits"][block]
    row=round(index*(source["samples"]-1)/(size-1))
    per=source["samples"]//source["flights"]
    flight,number=divmod(row,per)
    with np.load(root/(source["split"]+".npz")) as f:
        x=video_only(torch.from_numpy(f["frames"][flight:flight+1]))
    _,samples=stream(model,x[:,:-1],interval=info["interval"],capture=False)
    s=samples[number]
    metrics,_,_=score_snapshot(model,CriticalityEngine(profile.width,aligned=True),s,x[:,s.step:s.step+1])
    if not torch.allclose(metrics,torch.tensor(profile.center),atol=1.e-5,rtol=1.e-5):
        raise ValueError("Calibration exposure did not reproduce the original pilot center")
    p=s.attention.mean((0,1)).tolist()
    return model,s,dict(split=source["split"],flight=flight,observations=s.step,marginal=p,
                        pilot_sha256=info["sha256"])


def pilot_attention(profile,root):
    return pilot_reference(profile,root)[2]


@torch.no_grad()
def tangent_matrices(pilot,sample):
    """Recover three partial derivatives from one actual calibrated transition."""
    from torch.func import jacrev
    from ..criticality import CriticalityEngine
    from ..monitor import snapshot_bottlenecks
    engine=CriticalityEngine(pilot.d_model,aligned=True)
    b,err=snapshot_bottlenecks(pilot,engine,sample)
    if float(err)>.0001 or len(pilot.layers)!=2:
        raise ArithmeticError("Unexpected pilot topology or replay mismatch")
    alpha=b["alpha_eff"]
    gate=pilot.recirc_gate
    def mix(z):
        return gate(sample.bottom_up[None,None],z[None,None],step_idx=sample.position)[0][0,0]
    def layer(x):
        return pilot.layers[0](x[None,None],past_kv=sample.keys[0],
                 pos_offset=sample.position,max_cache_len=pilot.cfg.transformer.max_cache_len)[0][0,0]
    B=jacrev(mix)(sample.delayed)/alpha
    A1=jacrev(layer)(sample.mixed)
    A2=b["J_depth"]
    residual=float((b["J_temp"]-alpha*(A2@A1@B)).abs().max())
    if not 0.<float(alpha)<pilot.cfg.recirculation.max_alpha or residual>2.e-6:
        raise ArithmeticError(f"Unverified pilot chain rule, error {residual}")
    return A1,A2,B,alpha,residual


def freeze_tangent(model):
    for layer in model.layers:
        layer.direct.weight.requires_grad_(False)
    model.recirc_gate.gain.requires_grad_(False)
    model.recirc_gate.feedback.weight.requires_grad_(False)


@torch.no_grad()
def install_tangent(model,profile,root):
    """Initialize actual operators. The flight monitor receives no derivative targets."""
    pilot,s,info=pilot_reference(profile,root)
    a1,a2,matrix,gain,err=tangent_matrices(pilot,s)
    for layer,reference in zip(model.layers,(a1,a2)):
        layer.direct.weight.copy_(reference)
        layer.marginal.calibrate(info["marginal"])
    gate=model.recirc_gate
    gate.gain.copy_(torch.logit(gain/gate.cap))
    gate.feedback.weight.copy_(matrix)
    freeze_tangent(model)
    info.update(max_chain_error=err,alpha=float(gain))
    return info
