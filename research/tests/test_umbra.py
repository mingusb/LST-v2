"""Circular, radially moving control for the Kerr tracer and renderer."""
import math
import pytest
import torch
from lrt.kerr.umbra import angle,pixels,radial,vacuum_check


def test_angle_through_photon_sphere_and_horizon():
    # In the limit of release from infinity the horizon result is elementary.
    r=torch.tensor([100.,3.+1.e-8,3.,3.-1.e-8,2.+1.e-8,2.,2.-1.e-8,1.55],dtype=torch.float64)
    theta=angle(r,math.inf)
    assert torch.isfinite(theta).all()
    assert torch.all(theta[1:]>theta[:-1])
    assert float(theta[2])==pytest.approx(math.atan(1./math.sqrt(2.)),abs=5.e-15)
    assert float(theta[5])==pytest.approx(2.*math.atan(2./math.sqrt(27.)),abs=5.e-15)
    assert float(theta[6]-theta[4])<1.e-8 and float(theta[3]-theta[1])<1.e-8


def test_release_projection_and_free_fall():
    q=torch.tensor([29.],dtype=torch.float64)
    theta=math.asin(math.sqrt(27.*(1.-2./29.))/29.)
    assert float(pixels(q,29.,1000,90.))==pytest.approx(500.*math.tan(theta),abs=1.e-9)
    f,d=radial(n=48)
    assert d["radius_error"]<1.e-7 and d["time_error"]<1.e-7
    i=d["first_frame_inside"]
    assert f.pose[0,i-1,0]>=2. and f.pose[0,i,0]<2.
    assert float(f.tau[0,i-1])<d["cross_tau"]<float(f.tau[0,i])
    assert torch.all(f.yaw[0,:d["heading_change"]]==0.)
    assert d["cross_half_angle"]==pytest.approx(43.4942218)
    with pytest.raises(ValueError):
        angle(q+1.,29.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_disk_free_outline_at_and_inside_horizon():
    f,d=radial(n=48)
    z=vacuum_check(f,d,width=192)
    assert z["max_discrepancy_px"]<.1
    assert z["frames"][-1]["r"]<2.
    assert z["rays"]==12*192*96
