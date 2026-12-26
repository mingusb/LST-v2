import torch
import pytest
from lrt.kerr.perturb import perturb_frames,response
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import PIXELS,HEIGHT,WIDTH,video_only


def test_finite_impulses():
    torch.manual_seed(243)
    frames=video_only(torch.rand(5,10,HEIGHT,WIDTH,3))
    f=frames[:,:1]
    x,d=perturb_frames(f)
    assert torch.equal(x[:10],f.repeat(2,1,1))
    assert torch.equal(x[15:,:,:PIXELS],f[...,:PIXELS].roll(1,0))
    assert torch.equal(x[...,PIXELS:],f[...,PIXELS:].repeat(4,1,1))
    assert (d[0]<.004).all() and (d[1]>.2).all()
    with pytest.raises(ValueError):
        perturb_frames(f[:1])
    model=VideoLRT("lagged",width=32,passes=1,matched=True).eval()
    r=response(model,frames,4,5)
    assert r["rms"].shape==(2,5,6,5)
    assert r["duplicate_max"]==0.
    assert (r["ratio"][...,0]==1.).all()
    assert (r["gain"][...,-1,2]>0.).all()
    # A common change after the impulse cannot change the recorded prefix.
    frames[:,9]=frames[:,0]
    second=response(model,frames,4,5)
    assert torch.equal(r["rms"][:,:,:5],second["rms"][:,:,:5])
    assert not torch.equal(r["rms"],second["rms"])
