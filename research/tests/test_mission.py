import math
import torch

from lrt.kerr.flights import flights
from lrt.kerr.geometry import hamiltonian2,inner,metric,rhs
from lrt.kerr.mission import deorbit,impulse,trigger


def test_causal_trigger():
    bearing=torch.tensor([[-1.,.1,-.8,-.52,-.12,.1,.4],[1.1,1.8,-2.,2.,1.,-1.1,-1.4]])
    command=torch.zeros(2)
    t,timeout=trigger(bearing,command,armed=3)
    assert t.tolist()==[5,7] and timeout.tolist()==[False,True]
    bearing[0,5:]=-.02
    assert torch.equal(trigger(bearing,command,armed=3)[0],t)


def test_realized_burn():
    f=flights(6,48,98,"orbit",max_step=.022)
    a=f.a
    s=f.state[:,10]
    y,e=impulse(s,a)
    torch.testing.assert_close(y[:,:4],s[:,:4])
    shell=hamiltonian2(y[:,1:4],y[:,4:],e,a)
    assert (shell+1).abs().max()<1.e-10
    _,h,ell=metric(s[:,1:4],a)
    relative=-inner(rhs(s,f.E,a)[:,:4],rhs(y,e,a)[:,:4],h,ell)
    assert (relative-1/math.sqrt(1-.26**2-.155**2)).abs().max()<2.e-7
    out=deorbit(s,a)
    assert out["captured"].all()
    assert out["radius_residual"].abs().max()<1.e-8
    assert out["shell_error"].max()<2.e-6
    assert (out["proper_time"]>0).all()
