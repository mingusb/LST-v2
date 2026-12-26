"""The control acts on the state. Raw metrics are recomputed without overrides."""
import torch

from lrt.criticality import CriticalityEngine
from lrt.monitor import score_snapshot
from lrt.kerr.assessment import stream
from lrt.kerr.regulation import FeedbackControl
from lrt.kerr.sensors import video_only,HEIGHT,WIDTH
from lrt.kerr.vision import VideoLRT


def test_regulated_stream_and_long_cached_prefix():
    torch.manual_seed(663)
    model=VideoLRT("fixed_regulated",width=32,passes=1,matched=True).eval()
    model.recirc_gate.regulator.calibrate(.31,.37)
    model.layers[-1].regulator.calibrate(.61)
    frames=video_only(torch.rand(1,18,HEIGHT,WIDTH,3))
    engine=CriticalityEngine(32,aligned=True,carry_history=True)
    _,samples=stream(model,frames[:,:-1],interval=3)
    for sample in samples:
        ms,_,err=score_snapshot(model,engine,sample,frames[:,sample.step:sample.step+1])
        assert err<2.e-5
        torch.testing.assert_close(ms[[34,39,41]],torch.tensor([.61,.31,.37]),atol=2.e-5,rtol=0.)
        assert abs(float(sample.mixed.norm()/sample.bottom_up.norm())-1.)<1.e-5
        expected=engine.evaluate_metrics(model,frames[:,:sample.step+1])
        torch.testing.assert_close(ms,expected,rtol=0.,atol=0.)
    model.train()
    _,loss=engine.backward_pcgrad_criticality(model,frames)
    assert 0.<loss<1.e6
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert model.recirc_gate.mlp[-1].weight.grad.abs().sum()>0.


def test_regulated_gain_is_local_and_bounded():
    torch.manual_seed(665)
    gate=FeedbackControl(.35)
    gate.calibrate(.28,.3)
    gain=torch.cat([.35*torch.rand(3,4,32),torch.full((1,4,32),.35),torch.zeros(1,4,32)])
    controlled=gate.distribute(gain)
    assert controlled.min()>=0 and controlled.max()<=.35
    torch.testing.assert_close(controlled.mean(-1),torch.full((5,4),.28))
    current=torch.randn(4,1,32)
    for proposal in (current,current*.3,-current,torch.randn_like(current)):
        y=gate(current,proposal)
        torch.testing.assert_close((y-current).norm(dim=-1)/current.norm(dim=-1),torch.full((4,1),.3))
        torch.testing.assert_close(y.norm(dim=-1),current.norm(dim=-1))
