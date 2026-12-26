"""The arrival loop can act only after a new observed exposure."""
import torch

from lrt.criticality import CriticalityEngine
from lrt.monitor import score_snapshot
from lrt.kerr.arrival import settlement,with_arrival
from lrt.kerr.assessment import stream
from lrt.kerr.governor import Governor,Settings
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.kerr.vision import VideoLRT


def example():
    torch.set_num_threads(1)
    torch.manual_seed(74)
    model=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    packet=video_only(torch.rand(1,12,HEIGHT,WIDTH,3))
    return model,packet


@torch.no_grad()
def test_measured_physical_displacement_is_limited_by_actual_angle_and_keeps_direction():
    model,x=example()
    _,records=stream(model,x[:,:-1],interval=1,capture=False)
    engine=CriticalityEngine(model.d_model,aligned=True)
    before=torch.stack([score_snapshot(model,engine,s,x[:,s.step:s.step+1])[0] for s in records])
    old=model.generec_coupler
    with_arrival(model,[.18]*50)
    after=torch.stack([score_snapshot(model,engine,s,x[:,s.step:s.step+1])[0] for s in records])
    assert torch.equal(before[:,:42],after[:,:42]) and torch.equal(before[:,43:],after[:,43:])
    assert (after[:,42]-.18).abs().max()<1.e-6 and before[:,42].std()>1.e-5
    s=records[0]
    h=s.history[-1].view(1,1,-1)
    delta=model.outcome_error(x[:,8:9],s.prediction)
    plus=model.generec_coupler.clamp_plus_source(h,delta)
    free=old.clamp_plus_source(h,delta)
    proj=lambda t:t-h*(h*t).sum(-1,keepdim=True)/(h*h).sum(-1,keepdim=True)
    assert torch.nn.functional.cosine_similarity(proj(plus),proj(free),dim=-1).min()>.99999
    torch.testing.assert_close(plus.norm(),h.norm(),atol=1.e-6,rtol=2.e-6)
    same=model.generec_coupler.clamp_plus_source(h,delta*0.)
    assert torch.equal(same,h)


@torch.no_grad()
def test_correction_only_enters_after_arrival_no_change_to_the_earlier_forecast():
    m,x=example()
    with_arrival(m,[.19]*50)
    g=Governor(m,[.4]*50,[1.]*50,Settings(steps=0))
    state=g.initial(1)
    for i in range(8):
        y,state,_=g.step(x[:,i:i+1],state)
    stored=y.clone()
    z=state.trunk.z_prev_s
    step=lambda u: settlement(m,u,z,y,.3)
    assert settlement(m,x[:,8:9],z,y,.3,observed=False) is None
    assert torch.equal(step(x[:,8:9]*0),torch.zeros_like(z))
    a=step(x[:,8:9])
    b=step(x[:,9:10])
    assert not torch.equal(a,b)
    y0,plain,_=g.step(x[:,8:9],state)
    y1,corrected,_=g.step(x[:,8:9],state,arrival=a)
    assert not torch.equal(plain.trunk.z_prev_s,corrected.trunk.z_prev_s)
    assert not torch.equal(y1,y0)
    assert torch.equal(y,stored)
