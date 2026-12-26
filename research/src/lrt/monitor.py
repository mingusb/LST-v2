"""Sample the actual live state, then score it after forecasting is complete."""

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch.func import jacrev

from .attention import KVCache
from .criticality import CriticalityEngine, symmetric_singular_spectrum


@dataclass
class Snapshot:
    """One instrumented query for a single member of a batch."""
    step: int
    position: int
    keys: list[KVCache]
    x: torch.Tensor
    prediction: torch.Tensor
    history: torch.Tensor
    source_input: torch.Tensor
    previous_input: torch.Tensor
    attention: torch.Tensor
    bottom_up: Optional[torch.Tensor]
    mixed: Optional[torch.Tensor]
    delayed: Optional[torch.Tensor]
    gate_drive: Optional[torch.Tensor] = None

    @classmethod
    def capture(cls, step, state, x, prediction, info, history, previous_input, *, member=0):
        if member<0 or member>=len(x):
            raise ValueError("Snapshot member outside batch")
        pick=slice(member,member+1)
        if previous_input is None or len(history) < 2:
            raise ValueError("Monitoring requires at least two context states")
        # CUDA replay reuses its storage. Retain only one site, and copy all
        # values needed later before advancing the cache again.
        return cls(
            step=step, position=int(state.step_idx),
            keys=[(k[pick].clone(), v[pick].clone()) for k, v in state.kv_caches],
            x=x[pick].clone(), prediction=prediction[pick].clone(),
            history=torch.stack(list(history)), source_input=info["h_in"][member, 0].clone(),
            previous_input=previous_input.clone(),
            attention=torch.stack([a[member] for a in info["attns"]]),
            bottom_up=info["h_bu"][member, 0].clone() if "h_bu" in info else None,
            mixed=info["h_dest"][member, 0].clone() if "h_dest" in info else None,
            delayed=state.z_prev_s[member, 0].clone() if state.z_prev_s is not None else None,
            gate_drive=info["gate_drive"][pick].clone() if "gate_drive" in info else None,
        )


def legacy_diagnostics(h, layer_input, jacobian, heads, eps=1e-6):
    """Original three functional forms using the same local, noiseless Jacobian.

    The historical implementation compared adjacent layers (not time steps)
    for the inverse speed. It jittered its Jacobian and averaged layers.
    Here the source block is held fixed for a controlled comparison.
    """
    _, log_sigma, _ = symmetric_singular_spectrum(jacobian, eps=1e-5)
    geom = log_sigma.mean().exp()
    a = heads.mean(0)
    entropy = -((a + eps) * (a + eps).log()).sum()
    v = h.var(unbiased=False) + eps
    v0 = layer_input.var(unbiased=False) + eps
    delta = (h.mean() - layer_input.mean()).square() / (v + eps)
    delta = delta + (v - v0).square() / (2 * v.square() + eps)
    s = 0.5 * (2 * math.pi * math.e * v).log() / math.log(h.numel())
    return torch.stack((entropy * geom, torch.rsqrt(delta + eps), 4 * s * (1 - s) / geom))


def snapshot_bottlenecks(model, engine: CriticalityEngine, sample: Snapshot, next_reference=None):
    """Local partial derivatives with other live cache entries held fixed.

    next_reference is an optional *diagnostic-only* one-step outcome at the
    model's generated input. It is never passed to the forecasting method.
    """
    r = model.cfg.recirculation
    length = model.cfg.transformer.max_cache_len
    pos = sample.position
    source_idx = r.source_layer if r.enabled else model.n_layers - 1
    layer = model.layers[source_idx]
    source_kv = sample.keys[source_idx]

    def apply_layer(inp, past, position):
        return layer(inp.view(1, 1, -1), past_kv=past, pos_offset=position,
                     max_cache_len=length)[0][0, 0]

    def depth_map(h):
        return apply_layer(h, source_kv, pos)

    depth = jacrev(depth_map)(sample.source_input)
    h = sample.history[-1]
    replay_error = (depth_map(sample.source_input) - h).abs().max()
    extra = {}
    history = sample.history
    if engine.aligned:
        if len(history) < 8:
            raise ValueError("Matched live probes need eight source states")
        history = history[-8:]
        earlier = tuple(t[:, :, :-1] for t in source_kv)
        def previous_layer(inp):
            return apply_layer(inp, earlier, pos-1)
        j_prev = jacrev(previous_layer)(sample.previous_input)
        extra["preceding_log_stretch"] = symmetric_singular_spectrum(j_prev,engine.eps)[1][0]
        replay_error = torch.maximum(replay_error,
            (previous_layer(sample.previous_input)-history[-2]).abs().max())
    zero = h.new_zeros(())
    if r.enabled:
        if r.n_settle != 1:
            raise ValueError("The live temporal probe implements one recirculation pass")
        dst = sample.bottom_up.view(1, 1, -1)

        def temporal_map(z):
            mixed, _ = model.recirc_gate(dst, z.view(1, 1, -1), step_idx=pos)
            # Use the recorded additive control just like the observed visual
            # drive. This partial derivative conditions on *both* inputs.
            if sample.gate_drive is not None:
                mixed = mixed + sample.gate_drive
            for j in range(r.dest_layer, source_idx + 1):
                mixed = model.layers[j](mixed, past_kv=sample.keys[j],
                                        pos_offset=pos, max_cache_len=length)[0]
            return mixed[0, 0]

        temporal = jacrev(temporal_map)(sample.delayed)
        _, alpha = model.recirc_gate(dst, sample.delayed.view(1, 1, -1), step_idx=pos)
        replay_error = torch.maximum(replay_error, (temporal_map(sample.delayed) - h).abs().max())
        bu, mixed, delayed = sample.bottom_up, sample.mixed, sample.delayed
    else:
        # There is no recurrent edge. Perturb only the previous source-layer
        # input, replace its K/V contribution, then replay the current query.
        earlier = tuple(t[:, :, :-1] for t in source_kv)

        def temporal_map(prev):
            _, past, _ = layer(prev.view(1, 1, -1), past_kv=earlier,
                               pos_offset=pos - 1, max_cache_len=length)
            return apply_layer(sample.source_input, past, pos)

        temporal = jacrev(temporal_map)(sample.previous_input)
        replay_error = torch.maximum(replay_error, (temporal_map(sample.previous_input) - h).abs().max())
        alpha = zero
        bu = mixed = h
        delayed = torch.zeros_like(h)

    surprise = symmetry = zero
    coupler = model.generec_coupler
    if coupler is not None:
        symmetry = F.cosine_similarity(coupler.topdown_proj.weight.flatten(),
                                       model.unembed.weight.detach().T.flatten(), dim=0)
        if next_reference is not None:
            delta = model.outcome_error(next_reference, sample.prediction)[:1]
            plus = coupler.clamp_plus_source(h.view(1, 1, -1), delta)[0, 0]
            norm = (h.square().sum()+engine.eps).sqrt() if engine.aligned else h.norm().clamp_min(engine.eps)
            surprise = (plus - h).norm() / norm

    b = dict(
        J_depth=depth, J_temp=temporal, a_heads=sample.attention.mean(0),
        h_seq=history, h_ref_var=history.detach().var(dim=0, unbiased=False) + engine.eps,
        h_bu_d=bu, h_dest_mixed=mixed, z_prev_s=delayed,
        h_in_layer_t=sample.source_input, h_out_layer_t=h, alpha_eff=alpha,
        generec_surprise=surprise, generec_sym=symmetry, **extra,
    )
    return b, replay_error


def causal_bottlenecks(model, engine: CriticalityEngine, inputs):
    """Train with the same token arithmetic, cache, derivatives and history as deployment."""
    if not engine.aligned or inputs.ndim!=3 or inputs.shape[1]<9:
        raise ValueError("Need eight or more observations plus a withheld exposure")
    if not model.cfg.recirculation.enabled:
        raise ValueError("This calibration path is for the closed recurrent controller")
    prior=inputs[:1,:-1]
    state=model.init_state(1,device=inputs.device)
    history=[]
    previous=None
    for t in range(prior.size(1)):
        x=prior[:,t:t+1]
        last=t==prior.size(1)-1
        y,following,info=model.step(x,state,return_attn=last)
        history.append(info["h_src"][0,0])
        if last:
            sample=Snapshot.capture(t+1,state,x,y,info,history[-8:],previous)
        state=following
        previous=info["h_in"][0,0]
    return snapshot_bottlenecks(model,engine,sample,inputs[:1,-1:])[0]


@torch.no_grad()
def score_snapshot(model, engine: CriticalityEngine, sample: Snapshot, next_reference=None):
    """Measure the raw forecast after the referenced outcome becomes available."""
    b,replay_error=snapshot_bottlenecks(model,engine,sample,next_reference)
    r=model.cfg.recirculation
    source_idx=r.source_layer if r.enabled else model.n_layers-1
    h,depth=b["h_seq"][-1],b["J_depth"]
    metrics = engine._compute_from_dict(b)
    if not r.enabled:
        metrics[39:42] = 0
    old = legacy_diagnostics(h, sample.source_input, depth, sample.attention[source_idx])
    return metrics, old, replay_error
