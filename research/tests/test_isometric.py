import numpy as np
import pytest
import torch

from lrt.kerr.governor import DRIVEN,signals
from lrt.kerr.isometric import SUBSETS,shape_rows,ShapeController,ShapePlan,burn_radius
from lrt.kerr.vision import VideoLRT


@pytest.mark.parametrize("width",[31,32,96])
def test_surface_gradients_against_independent_full_differentiation(width):
    torch.manual_seed(71)
    torch.set_num_threads(1)
    rows=SUBSETS["all"]
    y=torch.randn(5,width,dtype=torch.float64)
    hist=torch.randn(5,7,width,dtype=torch.float64)
    dummy=torch.randn_like(y)
    ids=[DRIVEN.index(k) for k in rows]
    raw=lambda a:signals(hist,a,dummy,dummy,dummy)[:,ids]
    result,jac=shape_rows(y,hist,rows,gradient=True)
    torch.testing.assert_close(result,raw(y),atol=1.e-12,rtol=1.e-11)
    full=torch.func.jacrev(lambda x:raw(x).sum(0))(y).transpose(0,1)
    direction=torch.nn.functional.normalize(y-y.mean(-1,keepdim=True),dim=1)[:,None]
    def projected(a):
        return a-a.mean(-1,keepdim=True)-(a*direction).sum(-1,keepdim=True)*direction
    torch.testing.assert_close(projected(jac),projected(full),rtol=1.e-8,atol=2.e-9)


@pytest.mark.parametrize("order",[0,1,7])
def test_controller_never_leaves_motion_surface(order):
    torch.manual_seed(9)
    torch.set_num_threads(1)
    m=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    goals=[.5]*50
    goals[15]=1.
    goals[16]=1.61
    goals[27]=.91
    radius=burn_radius(goals,32)
    ref=dict(width=32,radius=radius,lags=[.7**k for k in range(8)])
    setter=ShapeController(m,ref,goals,np.ones(50),ShapePlan(group="shape",order=order,keep_mean=order==0))
    hist=torch.empty(2,0,32,dtype=torch.float64)
    for i in range(14):
        original=torch.randn(2,32,dtype=torch.float64)
        y=setter.desired(hist,original)
        value=(y.var(-1,unbiased=False)+1.e-5)*(2.*np.pi*np.e/32.)
        torch.testing.assert_close(value,torch.full_like(value,.5))
        if order:
            assert y.mean(-1).abs().max()<1.e-8
            k=min(i,order)
            if k:
                products=(hist[:,-k:]*y[:,None]).sum(-1)/radius**2
                torch.testing.assert_close(products,torch.tensor(ref["lags"][1:k+1],dtype=y.dtype).flip(0).expand_as(products))
        else:
            torch.testing.assert_close(y.mean(-1),original.mean(-1))
        hist=torch.cat((hist[:,-6:],y[:,None]),1)

@pytest.mark.parametrize("pins",[0,6])
def test_protect_base_pose_even_when_diagnostic_drive_changes(pins):
    torch.manual_seed(219)
    torch.set_num_threads(1)
    m=VideoLRT("closed_tangent",width=96,passes=1,matched=True,event=True).eval()
    profile=[.5]*50
    profile[15],profile[16],profile[27]=1.01,1.61,.93
    cfg=ShapePlan(group="shape",quantile_width=.05,protect=12,pin=pins)
    ref=dict(width=96,radius=burn_radius(profile),lags=[1.])
    g=ShapeController(m,ref,profile,np.ones(50),cfg)
    hist=torch.empty(4,0,96)
    start=torch.randn(4,96)
    changed=g.desired(hist,start)
    assert not torch.allclose(start,changed.float())
    def predict(h):
        return m.unembed(m.ln_f(h.float()))[:,:12]
    torch.testing.assert_close(predict(start),predict(changed),atol=5.e-6,rtol=5.e-6)
    before=changed.clone()
    with torch.no_grad():
        m.extra_pose[-1].bias.fill_(.9)
    assert torch.equal(g.desired(hist,start),before)
