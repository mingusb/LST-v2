import torch
from lrt.kerr.umbra import radial
from lrt.kerr.geometry import camera
from lrt.kerr.supersampling import cells,coordinates
from lrt.kerr.radiance import develop


def test_tiled_pinhole_equals_dense():
    f,_=radial(n=16)
    args=(f.state[:,7],f.a,f.roll[:,7],f.yaw[:,7])
    loc=torch.tensor([[1,0],[19,22],[9,2],[0,39]],dtype=torch.long)
    r=8
    expected=camera(*args,40*r,20*r)
    tiles=camera(*args,40*r,20*r,coordinates=tuple(t*r for t in coordinates(loc,r)))
    for i,(j,k) in enumerate(loc):
        sl=tiles[:,i*(r+1):i*(r+1)+r,:r]
        torch.testing.assert_close(sl,expected[:,r*j:r*(j+1),r*k:r*(k+1)],atol=0.,rtol=0.)


def test_refine_surface_and_time_discontinuities():
    p=torch.zeros(1,32,48,16)
    assert not len(cells(p,2))
    p[:,:,:16,0]=1.
    p[:,:,22:,0]=2.
    p[:,:,38:,2]=3.
    p[:,:,3,8]=1.
    q=cells(p,2)
    xs=set(q[:,1].tolist())
    assert {1,7,8,10,11,18,19}<=xs and 14 not in xs and 23 not in xs
    assert int(q[:,0].min())==0 and int(q[:,0].max())==15


def test_shoulder_is_local_and_monotone():
    intensity=torch.linspace(0,20,512).reshape(1,1,-1,1)
    light=intensity*torch.tensor([1.,.5,.1])
    dark=light[...,0]<.42
    norm=develop(light,glare=False)
    soft=develop(light,glare=False,hdr="shoulder")
    assert torch.equal(norm[dark],soft[dark])
    assert (soft.diff(dim=2)>=-1.e-6).all()
    assert (soft[~dark]<=norm[~dark]+1.e-6).all()
    assert torch.isfinite(soft).all()
