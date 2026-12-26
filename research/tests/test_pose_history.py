"""Terminal readout checks for exact lag selection and closed-loop isolation."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lrt.kerr.pose_history import START,LAGS,attach,read_pose,offline
from lrt.kerr.sensors import POSE


def instance():
    torch.manual_seed(123)
    d=16
    model=nn.Module()
    model.sealed=True
    model.d_model=d
    model.extra_pose=nn.Sequential(nn.Linear(d,18),nn.SiLU(),nn.Linear(18,POSE))
    model.ln_f=nn.LayerNorm(d)
    model.unembed=nn.Linear(d,POSE+5)
    return SimpleNamespace(model=model.eval().requires_grad_(False))


def test_history_equivalent_at_initialization_and_independent():
    policy=instance()
    head=attach(policy)
    z=torch.randn(6,8,16)
    baseline=policy.model.extra_pose(z)
    torch.testing.assert_close(head(offline(z)),baseline)
    assert not any(p.requires_grad for p in head.parameters())
    assert not any(p is q for p in head.parameters() for q in policy.model.parameters())
    with pytest.raises(ValueError):
        attach(policy)


def test_stream_matches_training_and_permits_no_future_or_cross_batch_access():
    policy=instance()
    net=policy.model
    h=torch.randn(6,27,16)
    head=attach(policy)
    head[0].weight[:,16:].normal_(std=.11)
    z=net.ln_f(h[:,START:])
    target=net.unembed(z)[...,:POSE]+head(offline(z))
    original=torch.randn(6,27,POSE+14)
    for t in range(h.size(1)):
        state=SimpleNamespace(history=h[:,max(t-7,0):t])
        y=original[:,t:t+1]
        out=read_pose(policy,y,state,{"h_src":h[:,t:t+1]},t)
        if t<START:
            assert out is y
        else:
            torch.testing.assert_close(out[:,0,:POSE],target[:,t-START],rtol=1.e-6,atol=5.e-7)
            assert torch.equal(out[...,POSE:],y[...,POSE:])
    modified=z.clone()
    modified[:,6:]=7.
    modified[1]=-3.
    output=offline(modified)
    assert torch.equal(output[0,:6],offline(z)[0,:6])
    assert torch.equal(output[2:,:6],offline(z)[2:,:6])
    assert torch.count_nonzero(output[:,0,16:])==0
    assert output.shape[-1]==(len(LAGS)+1)*net.d_model


def test_history_requires_explicit_activation():
    policy=instance()
    y=torch.randn(2,1,POSE+8)
    assert read_pose(policy,y,None,None,300) is y
    policy.model.sealed=False
    with pytest.raises(ValueError):
        attach(policy)
    with pytest.raises(ValueError):
        offline(torch.empty(6,0,16))
