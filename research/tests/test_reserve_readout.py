"""Check the geometry independently of the deployment code."""
import pytest
import torch
from torch.nn import functional as F

from lrt.kerr.trajectory import reserve_readout


@pytest.mark.parametrize("order",[0,3,7])
def test_pose_axes_leave_room_for_true_innovations(order):
    generator=torch.Generator().manual_seed(order+237)
    draw=lambda *s: torch.randn(*s,dtype=torch.float64,generator=generator)
    n,d,rows=7,96,12
    x=draw(n,d)
    x-=x.mean(-1,keepdim=True)
    eps=1.e-5
    span=None
    fixed=torch.zeros_like(x)
    if order:
        history=draw(n,order,d)
        history-=history.mean(-1,keepdim=True)
        dual=torch.linalg.solve(history@history.mT,history)
        span=(history,dual)
        fixed=((x[:,None]@dual.mT)@history).squeeze(1)
    tangent=x-fixed
    radius=tangent.norm(dim=-1,keepdim=True)
    axes=draw(rows,d)
    def readout(z):
        return F.layer_norm(z,(d,),eps=eps)@axes.T
    # Unsaturated, including a different radial scale and mean.
    proposal=1.02*x+.01*draw(n,d)+draw(n,1)
    pin,free,r,extra=reserve_readout(fixed,tangent,radius,span,proposal,axes,eps,.95)
    def check_state(h):
        torch.testing.assert_close(h.mean(-1),x.mean(-1))
        torch.testing.assert_close(h.norm(dim=-1),x.norm(dim=-1))
        if order:
            torch.testing.assert_close((history@h[:,:,None]),history@x[:,:,None])
    # Even independent repositioning in the remaining subspace preserves pose.
    q,inv=extra
    y=draw(n,d)
    y-=y.mean(-1,keepdim=True)
    y-=((y[:,None]@inv.mT)@q).squeeze(1)
    for v in (free,y):
        h=pin+F.normalize(v,dim=-1)*r
        check_state(h)
        torch.testing.assert_close(readout(h),readout(proposal))
    # Deliberate saturation still respects the radius, timing and previous lags.
    pin,free,r,_=reserve_readout(fixed,tangent,radius,span,-proposal,axes,eps,.01)
    assert (r>.999*radius).all()
    assert ((pin-fixed).norm(dim=-1,keepdim=True)<=.01001*radius).all()
    check_state(pin+F.normalize(free,dim=-1)*r)
    with pytest.raises(ValueError):
        reserve_readout(fixed,tangent,radius,span,proposal,axes,eps,1.)
