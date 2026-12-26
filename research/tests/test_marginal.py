import torch
import pytest
from lrt.criticality import CriticalityEngine
from lrt.kerr.marginal import MarginalAttention
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.kerr.assessment import stream
from lrt.monitor import score_snapshot


def test_marginals_positive_and_live():
    gate=MarginalAttention()
    with pytest.raises(ValueError):
        gate.calibrate([.1,.7,0.,.2])
    gate.calibrate([.35,.25,.2,.2])
    for slots in range(1,5):
        torch.manual_seed(871)
        z=torch.randn(7,4,1,slots,requires_grad=True)
        weights=gate((z*4.).softmax(-1))
        assert weights.min()>0.
        torch.testing.assert_close(weights.sum(-1),torch.ones_like(weights[...,0]))
        p=gate.allocation[-slots:]
        torch.testing.assert_close(weights.mean(1),(p/p.sum()).expand(7,1,-1))
        if slots>1:
            assert (weights[0]-weights[1]).abs().max()>.01
            (weights*torch.randn_like(weights)).sum().backward()
            assert torch.isfinite(z.grad).all() and z.grad.norm()>.001


def test_marginal_jacobians_and_trajectory():
    torch.manual_seed(809)
    model=VideoLRT("fixed_marginal",width=32,passes=1,matched=True).eval()
    engine=CriticalityEngine(32,aligned=True,carry_history=True)
    for layer in model.layers:
        layer.marginal.calibrate([.35,.25,.2,.2])
    frames=video_only(torch.rand(1,16,HEIGHT,WIDTH,3))
    _,samples=stream(model,frames[:,:-1],interval=1,capture=False)
    rows=[]
    for s in samples:
        observed,_,err=score_snapshot(model,engine,s,frames[:,s.step:s.step+1])
        rows.append(observed)
        assert err<1.e-5
    r=torch.stack(rows)
    fixed=r[:,[4,32,33]]
    torch.testing.assert_close(fixed,fixed[0].expand_as(fixed),atol=2.e-6,rtol=1.e-6)
    assert (r[:,31]-r[0,31]).abs().max()>1.e-5
    model.train()
    _,loss=engine.backward_pcgrad_criticality(model,frames)
    assert 0<loss<1.e8
    for layer in model.layers:
        g=layer.attn.W_Q.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.norm()>0.
