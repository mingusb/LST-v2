"""Verified acceleration of offline audits for the delayed two-layer model.

The instantaneous derivatives are structural. All measurements still use
the original instrument and the observed, unrounded states from each query.
Replay also checks both commands, the previous source and the current state.
"""
from collections import defaultdict
import torch
import torch.nn.functional as F
import numpy as np

from ..criticality import CriticalityEngine,symmetric_singular_spectrum
from ..monitor import snapshot_bottlenecks
from .arrival import AngularSettling
from .governor import DRIVEN
from .lagged import LaggedBlock,AffineFeedback
from .sensors import POSE


def affine_partials(net):
    """Use the exact reverse-mode product order of the conditional derivative."""
    r=net.cfg.recirculation
    if (net.training or not net.matched_probes or not r.enabled or r.n_settle!=1
        or r.dest_layer!=0 or r.source_layer not in (1,-1) or len(net.layers)!=2
        or type(net.recirc_gate) is not AffineFeedback
        or not all(type(layer) is LaggedBlock for layer in net.layers)):
        raise ValueError("Requires a frozen affine feedback and delayed attention model")
    op=net.recirc_gate
    first,depth=(layer.direct.weight for layer in net.layers)
    alpha=op.cap*op.gain.sigmoid()
    temporal=((depth@first)*alpha)@op.feedback.weight
    return depth,temporal,alpha


@torch.no_grad()
def replay(net,samples):
    """Evaluate both temporal layers from recorded commands and true caches."""
    pos=samples[0].position
    if any(s.position!=pos for s in samples):
        raise ValueError("Replay at a common position only")
    batch=lambda attr:torch.stack([getattr(s,attr) for s in samples])[:,None]
    caches=[tuple(torch.cat([s.keys[j][k] for s in samples],dim=0) for k in range(2))
            for j in range(2)]
    length=net.cfg.transformer.max_cache_len
    def layer(j,x):
        return net.layers[j](x,past_kv=caches[j],pos_offset=pos,max_cache_len=length,
                             return_attn=True)
    mixed,alpha=net.recirc_gate(batch("bottom_up"),batch("delayed"),step_idx=pos)
    if samples[0].gate_drive is not None:
        mixed=mixed+torch.cat([s.gate_drive for s in samples],0)
    first,_,a=layer(0,mixed)
    current,_,b=layer(1,first)
    depth=layer(1,batch("source_input"))[0]
    earlier=tuple(t[:,:,:-1] for t in caches[1])
    prev=net.layers[1](batch("previous_input"),past_kv=earlier,pos_offset=pos-1,max_cache_len=length)[0]
    last=torch.stack([s.history[-2:] for s in samples])
    control=torch.stack([s.attention for s in samples])
    diffs=[(mixed-batch("mixed")),(first-batch("source_input")),prev-last[:,:1],
           current-last[:,1:],depth-last[:,1:],torch.stack([a,b],1)-control]
    return torch.stack([e.flatten(1).abs().amax(1) for e in diffs],-1).amax(-1)


@torch.no_grad()
def inspect_stream(policy,entries,records,reference,*,full_check=False):
    net=policy.model
    engine=CriticalityEngine(net.d_model,aligned=True)
    depth,temporal,alpha=affine_partials(net)
    prior=symmetric_singular_spectrum(depth,engine.eps)[1][0]
    coupler=net.generec_coupler
    symmetry=F.cosine_similarity(coupler.topdown_proj.weight.flatten(),net.unembed.weight.T.flatten(),dim=0)
    counter=coupler.original if isinstance(coupler,AngularSettling) else coupler
    if len(records)!=len(reference) or not records or not records[0]:
        raise ValueError("Need a full set of measured trajectories")
    counts=[len(member) for member in records]
    if len(set(counts))!=1:
        raise ValueError("All trajectories must have the same number of samples")
    indices=[q-1 for q in DRIVEN]
    observed=defaultdict(list)
    # Each frame is replayed with the same ordering and batch size as the
    # original forecast. This also checks the stored attention themselves.
    for tick,batch in enumerate(zip(*records)):
        residual=replay(net,batch)
        columns=defaultdict(list)
        for j,s in enumerate(batch):
            h=s.history[-1]
            target=reference[j:j+1,s.step:s.step+1]
            delta=net.outcome_error(target,s.prediction)
            plus=coupler.clamp_plus_source(h.view(1,1,-1),delta)[0,0]
            norm=(h.square().sum()+engine.eps).sqrt()
            surprise=(plus-h).norm()/norm
            original=surprise if counter is coupler else (
                    counter.clamp_plus_source(h.view(1,1,-1),delta)[0,0]-h).norm()/norm
            history=s.history[-8:]
            b=dict(J_depth=depth,J_temp=temporal,a_heads=s.attention.mean(0),h_seq=history,
                 h_ref_var=history.var(0,unbiased=False)+engine.eps,h_bu_d=s.bottom_up,
                 h_dest_mixed=s.mixed,z_prev_s=s.delayed,h_in_layer_t=s.source_input,h_out_layer_t=h,
                 alpha_eff=alpha,generec_surprise=surprise,generec_sym=symmetry,
                 preceding_log_stretch=prior)
            actual=engine._compute_from_dict(b)
            # Re-differentiate first and last observations independently and
            # compare without tolerances. Tests check every individual sample.
            if full_check or (j,tick) in ((0,0),(len(batch)-1,len(records[0])-1)):
                raw,err=snapshot_bottlenecks(net,engine,s,target)
                if err>.002 or not all(torch.equal(v,raw[k]) for k,v in b.items()):
                    changed=[k for k,v in b.items() if not torch.equal(v,raw[k])]
                    raise ArithmeticError("Analytic vs AD disagreement "+str(changed))
                torch.testing.assert_close(actual,engine._compute_from_dict(raw),rtol=0.,atol=0.)
            columns["values"].append(actual)
            columns["original_displacement"].append(original)
            columns["outcome_mae"].append(delta[...,POSE:].abs().mean())
        for key,v in columns.items():
            observed[key].append(torch.stack(v))
        observed["frames"].append(torch.tensor([s.step for s in batch],device=depth.device))
        observed["replay"].append(residual)
    traced={k:torch.stack(v,1) for k,v in observed.items()}
    if traced["replay"].max()>.002 or not all(a.isfinite().all() for a in traced.values()):
        raise ArithmeticError("Hidden-state, cache or attention replay failure")
    time=traced["frames"]-8
    wanted=entries["driven"][torch.arange(len(records),device=time.device)[:,None],time]
    torch.testing.assert_close(traced["values"][...,indices],wanted,rtol=2.e-4,atol=2.e-5)
    return {k:v.cpu().numpy() for k,v in traced.items()}
