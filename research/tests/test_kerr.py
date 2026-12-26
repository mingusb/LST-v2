"""Local physics checks. No sky map, network download or saved run required."""

import math
import pytest
import torch

from lrt.kerr.geometry import (advance,camera,circular_L,energy,from_bl,from_pose,
                               hamiltonian2,inner,metric,radius,rhs,tetrad,to_pose)
from lrt.kerr.optics import isco,trace_cuda,trace_torch
from lrt.kerr.whirl import heading,whirl


def sample():
    r=torch.linspace(8,22,15,dtype=torch.float64)
    a=torch.linspace(0,.94,len(r),dtype=r.dtype)
    c=circular_L(r,a)
    z=torch.zeros_like(r)
    state,E=from_bl(a,r,z+math.pi/2,z,z,z,c)
    return r,a,state,E


def test_equatorial_omega_and_mass_shell():
    r,a,s,E=sample()
    v=rhs(s,E,a)
    omega=torch.linalg.cross(s[:,1:4],v[:,1:4])[:,2]/(r.square()+a.square())/v[:,0]
    assert (omega-1/(r.pow(1.5)+a)).abs().max()<1.e-11
    assert (energy(s[:,1:4],s[:,4:],a)-E).abs().max()<1.e-11
    for _ in range(40):
        s=advance(s,E,a,.25)
    assert (radius(s[:,1:4],a)-r).abs().max()<1.e-6
    assert (hamiltonian2(s[:,1:4],s[:,4:],E,a)+1.).abs().max()<1.e-7
    assert isco(a)[0].item()==6


def test_analytic_vector_field_and_pose_inversion():
    r,a,state,E=sample()
    torch.manual_seed(11)
    state=state+.2*torch.randn_like(state)
    q=state[:,1:4].clone().requires_grad_(True)
    p=state[:,4:].clone().requires_grad_(True)
    dq,dp=torch.autograd.grad(.5*hamiltonian2(q,p,E,a).sum(),[q,p])
    v=rhs(state,E,a)
    torch.testing.assert_close(v[:,4:],-dq,atol=1.e-13,rtol=1.e-13)
    torch.testing.assert_close(v[:,1:4],dp,atol=1.e-13,rtol=1.e-13)
    torch.testing.assert_close(from_pose(to_pose(state,a),a,state[:,0]),state,atol=1.e-12,rtol=1.e-12)


def test_polar_crossing_comoving_camera():
    f,report=whirl(180)
    assert report["crossings"]==1
    assert abs(report["azimuth_turns"]-3.601532)<2.e-5
    assert abs(report["cross_latitude"]-77.10563)<.001
    i=report["first_frame_inside"]
    assert 0<i<len(f.state[0])-1
    assert f.pose[0,i,0]<f.horizon[0]<f.pose[0,i-1,0]
    state=f.state[0,i-1:i+2]
    a=f.a.expand(len(state))
    _,h,ell=metric(state[:,1:4],a)
    axes=tetrad(state,a)
    for m,v in enumerate(axes):
        for n,w in enumerate(axes):
            ideal=0. if m!=n else (-1. if m==0 else 1.)
            assert (inner(v,w,h,ell)-ideal).abs().max()<2.e-10
    yaw,pitch=heading(f)
    k=camera(state,a,f.roll[0,i-1:i+2],yaw[i-1:i+2],16,8,pitch=pitch[i-1:i+2])
    null=hamiltonian2(state[:,None,None,1:4],k[...,1:],k[...,0],a[:,None,None])
    assert null.abs().max()<1.e-9
    # Frequency normalized to one in the observer rest frame.
    freq=axes[0][:,None,None,0]*k[...,0]-(axes[0][:,None,None,1:]*k[...,1:]).sum(-1)
    assert (freq-1).abs().max()<1.e-10


@pytest.mark.skipif(not torch.cuda.is_available(),reason="Needs GPU ray kernel")
def test_cuda_and_reference_paths():
    _,a,s,_=sample()
    a,s=a[-1:],s[-1:]
    z=torch.zeros_like(a)
    rays=camera(s,a,z+.05,z+.20,24,12)
    result=trace_torch(s,a,rays,isco(a),16.,fac=.035,steps=2400)
    fused=trace_cuda(s.cuda(),a.cuda(),rays.cuda(),isco(a).cuda(),16.,fac=.055).cpu()
    assert torch.isfinite(fused).all() and (fused[...,0]>=0).all()
    assert (result[...,0]==fused[...,0]).float().mean()>.99
    assert (fused[...,0]==1).any() and (fused[...,0]==0).any()
