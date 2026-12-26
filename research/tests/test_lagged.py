"""Check the predicted constants and demonstrate residual history sensitivity."""
import torch

from lrt.criticality import CriticalityEngine
from lrt.kerr.assessment import stream
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import video_only,HEIGHT,WIDTH
from lrt.monitor import score_snapshot


FIXED=[1,2,3,4,6,7,8,9,12,13,14,15,18,19,20,21,22,23,37,38,39,40,44,46,49,50]


def test_instantaneous_partials_and_actual_history():
    torch.manual_seed(103)
    model=VideoLRT("lagged",width=32,passes=1,matched=True).eval()
    x=video_only(torch.rand(1,14,HEIGHT,WIDTH,3))
    y,traces=model(x,return_traces=True)
    ys,snapshots=stream(model,x[:,:-1],interval=1,capture=False)
    torch.testing.assert_close(ys,y[:,:-1],atol=1.e-5,rtol=1.e-5)
    engine=CriticalityEngine(model.d_model,aligned=True,carry_history=True)
    rows=[]
    for s in snapshots:
        v,_,err=score_snapshot(model,engine,s,x[:,s.step:s.step+1])
        assert err<2.e-5
        rows.append(v)
    rows=torch.stack(rows)
    assert torch.all(rows[:,[i-1 for i in FIXED]]==rows[0,[i-1 for i in FIXED]])
    assert (rows.amax(0)!=rows.amin(0)).sum()>=16
    adapted=x.clone()
    adapted[:,5]=x[:,2]
    yp,_=model(adapted)
    torch.testing.assert_close(yp[:,:5],y[:,:5])
    assert not torch.equal(yp[:,5],y[:,5])
    assert not torch.equal(yp[:,8],y[:,8])
    # Check the Jacobians independently of the spectrum calculations.
    b=engine.extract_bottlenecks(model,x)
    first,second=model.layers
    g=model.recirc_gate
    expected=second.direct.weight@first.direct.weight@g.feedback.weight*g.gain.sigmoid()*g.cap
    torch.testing.assert_close(b["J_temp"],expected)
    torch.testing.assert_close(b["J_depth"],second.direct.weight)
    model.train()
    _,value=engine.backward_pcgrad_criticality(model,x)
    assert 0<value<1.e7
    for p in (first.direct.weight,second.direct.weight,g.feedback.weight,first.attn.W_Q.weight):
        assert p.grad.isfinite().all() and p.grad.abs().sum()>0
