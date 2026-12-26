import pytest
import torch

from lrt.criticality import CriticalityEngine
from lrt.monitor import score_snapshot
from lrt.kerr.assessment import stream
from lrt.kerr.specialization import pair_divergence,specialize
from lrt.kerr.sensors import video_only,HEIGHT,WIDTH
from lrt.kerr.vision import VideoLRT


@pytest.mark.parametrize("target",[.012391817755997181,.0227,.0305])
@torch.no_grad()
def test_attention_contrasts_are_live_positive_normalized_and_adaptive(target):
    torch.manual_seed(44)
    torch.set_num_threads(1)
    model=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    mass=torch.tensor([.364916712,.252961814,.169416726,.212704748])
    for layer in model.layers:
        layer.marginal.calibrate(mass)
    x=video_only(torch.rand(1,16,HEIGHT,WIDTH,3))
    before,_=stream(model,x[:,:-1],interval=1,capture=False)
    with pytest.raises(ValueError):
        specialize(model,.96)
    specialize(model,target)
    after,samples=stream(model,x[:,:-1],interval=1,capture=False)
    assert torch.equal(after[:,:3],before[:,:3])
    assert (after[:,3:]-before[:,3:]).abs().max()>.00001
    observed=torch.stack([s.attention for s in samples])
    assert (observed>0).all() and observed.std(0).amax()>.01
    torch.testing.assert_close(observed.sum(-1),torch.ones_like(observed[...,0]),rtol=0,atol=2.e-7)
    torch.testing.assert_close(observed.mean(-2),mass.expand(len(samples),2,4),rtol=0,atol=1.e-7)
    js=pair_divergence(observed.double().mean(1))
    torch.testing.assert_close(js,torch.full_like(js,target),atol=8.e-8,rtol=0.)
    engine=CriticalityEngine(32,aligned=True)
    for s in samples:
        raw,_,error=score_snapshot(model,engine,s,x[:,s.step:s.step+1])
        assert abs(float(raw[31])-target)<1.e-7
        assert error<1.e-6


def test_divergence_including_equal_heads():
    torch.manual_seed(3)
    x=torch.rand(12,4,4,dtype=torch.float64)
    x[0]=1.
    x=x/x.sum(-1,keepdim=True)
    val=0
    for i in range(4):
        for j in range(4):
            if i!=j:
                val=val+(x[:,i]*(2.*x[:,i]/(x[:,i]+x[:,j])).log()).sum(-1)/12.
    torch.testing.assert_close(val,pair_divergence(x))
    torch.testing.assert_close(val,pair_divergence(x[...,:2])+pair_divergence(x[...,2:]))


@pytest.mark.parametrize("orientation",[.025,.10,-.10])
@pytest.mark.parametrize("target",[.012391817755997181,.0305])
@torch.no_grad()
def test_oriented_attention_remains_adaptive_through_ties(orientation,target):
    model=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    mass=torch.tensor([.364916712,.252961814,.169416726,.212704748])
    for layer in model.layers:
        layer.marginal.calibrate(mass)
    specialize(model,target,orientation=orientation)
    weights=torch.full((4,4,1,4),.25)
    # Near ties and a large orthogonal change of the preferred direction.
    d=torch.tensor([0.,1.e-6,-1.e-6,.12])[:,None]
    shift=d*torch.tensor([1.,-1.,-1.,1.])[None,:]
    weights=weights+shift[:,:,None,None]*torch.tensor([1.,-1.,1.,-1.])
    out=torch.stack([layer.marginal(weights)[:,:,0] for layer in model.layers],1)
    assert (out>0).all()
    # Opposite shifts permute the contrast magnitudes. The scalar root
    # has the same gain for both signs. Its first derivative at a tie
    # follows from the amplitude at the tie and the orientation prior.
    for i,layer in enumerate(model.layers):
        j=i*2
        amp=abs(float(out[0,i,0,j]-mass[j]))
        shift_each=float(weights[1,0,0,j]-weights[1,0,0,j+1])
        if layer.marginal.paired:
            shift_each*=2
        expected=amp*2*shift_each/abs(orientation)
        assert float((out[1,i]-out[2,i]).abs().max())==pytest.approx(expected,abs=4.e-7)
        assert expected<=4*layer.marginal.radius*abs(shift_each/orientation)
    assert float((out[0]-out[3]).abs().max())>.01
    torch.testing.assert_close(out.mean(-2),mass.expand(4,2,4),rtol=0,atol=1.e-7)
    js=pair_divergence(out.double().mean(1))
    torch.testing.assert_close(js,torch.full_like(js,target),atol=1.e-7,rtol=0.)
