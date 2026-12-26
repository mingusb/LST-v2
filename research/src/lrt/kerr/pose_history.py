"""A causal terminal pose estimator with no influence on image or state."""
import copy

import torch
from torch import nn

from .sensors import POSE

LAGS=(1,3)
START=7


def attach(policy):
    """Start at exactly the existing function, expanding only its first layer."""
    model=policy.model
    if model.training or not model.sealed or model.extra_pose is None:
        raise ValueError("A frozen deployed model is required")
    if getattr(policy,"history_head",None) is not None:
        raise ValueError("Only one terminal history head may be active")
    module=copy.deepcopy(model.extra_pose)
    original=module[0]
    if not isinstance(original,nn.Linear) or original.in_features!=model.d_model:
        raise ValueError("Unexpected residual head")
    w=original.weight
    layer=nn.Linear(w.size(1)*(1+len(LAGS)),w.size(0),device=w.device,dtype=w.dtype)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:,:w.size(1)].copy_(w)
        layer.bias.copy_(original.bias)
    module[0]=layer
    policy.history_head=module.eval().requires_grad_(False)
    return policy.history_head


def offline(z):
    """Make backwards differences independently within every stored trajectory."""
    if z.ndim!=3 or z.size(1)==0:
        raise ValueError("Need a batch of trajectories")
    time=torch.arange(z.size(1),device=z.device)
    previous=[z.index_select(1,(time-lag).clamp_min(0)) for lag in LAGS]
    return torch.cat([z,*[z-a for a in previous]],dim=-1)


def read_pose(policy,y,state,info,t):
    """Use only the current state and the seven-state command history."""
    head=getattr(policy,"history_head",None)
    if head is None or t<START:
        return y
    net=policy.model
    z=net.ln_f(info["h_src"])
    if z.shape[1]!=1 or len(state.history)!=len(z):
        raise ValueError("History readout requires a single step")
    ages=[min(t-START,lag) for lag in LAGS]
    previous=[net.ln_f(state.history[:,[-age]]) if age else z for age in ages]
    x=torch.cat([z,*[z-a for a in previous]],dim=-1)
    pose=net.unembed(z)[...,:POSE]+head(x)
    return torch.cat([pose,y[...,POSE:]],dim=-1)
