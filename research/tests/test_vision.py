"""Causality and interface contracts for the probe, independent of saved data."""

import math

import numpy as np
import pytest
import torch

from lrt.kerr.assessment import check_snapshots,free_forecast,stream,twins_test
from lrt.kerr.corpus import rotated_pairs
from lrt.kerr.flights import flights
from lrt.kerr.movies import frames,movie
from lrt.kerr.sensors import (HEIGHT,INPUT,OUTPUT,PIXELS,POSE,SMALL,WIDTH,WindowSampler,
                              decode_pose,encode_pose,observe,supervision,thumbnail,video_only)
from lrt.kerr.vision import VideoLRT
from lrt.kerr.vit5 import MiddleViT


def images(n=2,t=10):
    return torch.randint(255,(n,t,HEIGHT,WIDTH,3),dtype=torch.uint8)


def make(variant="full",passes=1):
    torch.manual_seed(78)
    return VideoLRT(variant,width=32,passes=passes)


def test_middle_schedule():
    m=MiddleViT(passes=3)
    counts=[]
    handles=[b.register_forward_hook(lambda *_,i=i:counts.append(i)) for i,b in enumerate(m.blocks)]
    assert m(torch.ones(2,32,48)).shape==(2,32,48)
    assert counts==[0]+[1,2,3,4]*3+[5]
    for h in handles:
        h.remove()


def test_observation_boundary():
    rgb=images()
    pose=torch.randn(2,10,POSE)
    clean,_=observe(rgb,pose,mode="clean")
    explicit=video_only(rgb)
    assert torch.equal(clean,explicit)
    assert not explicit[...,PIXELS+1:].count_nonzero()
    expected=rgb.float().unfold(2,4,4).unfold(3,4,4).mean((-3,-2,-1))/255.
    assert torch.allclose(thumbnail(explicit[...,:PIXELS]),(expected.flatten(-2)-.18)*4,atol=1e-6)
    hidden=torch.ones((2,10),dtype=torch.bool)
    hidden[:,5:]=False
    masked=video_only(rgb,hidden)
    assert not masked[:,5:].count_nonzero()
    other=pose.clone()
    other[:,7:]=10*torch.randn_like(other[:,7:])
    rgb2=rgb.clone()
    rgb2[:,7:]=255-rgb[:,7:]
    def packet(frames,poses):
        return observe(frames,poses,mode="nav",generator=torch.Generator().manual_seed(64))[0]
    assert torch.equal(packet(rgb,pose)[:,:7],packet(rgb2,other)[:,:7])


@pytest.mark.parametrize("variant",["full","no_feedback","no_settling","long_attention",
                                    "no_transport","patch_mlp","no_history","no_rope"])
@torch.no_grad()
def test_video_stream_and_causality(variant):
    model=make(variant).eval()
    rgb=images(1,12)
    x=video_only(rgb)
    pred=model(x)[0]
    assert pred.shape==(1,12,OUTPUT)
    y,_=stream(model,x)
    torch.testing.assert_close(y,pred,atol=1.e-5,rtol=2.e-5)
    x[:,7:]=video_only(255-rgb[:,7:])
    torch.testing.assert_close(model(x)[0][:,:7],pred[:,:7],atol=1.e-6,rtol=2.e-6)
    if variant=="full":
        with pytest.raises(ValueError):
            stream(model.train(),x)


def test_training_feedback_and_free_forecast(tmp_path):
    model=make()
    rgb=images(1,11)
    pos=torch.randn(1,11,POSE)
    x=video_only(rgb[:,:-1])
    target=supervision(rgb[:,1:],pos[:,1:])
    task,align=model.losses(torch.cat((x,target),-1),free=3)
    assert align>0
    (task+align).backward()
    for module in (model.recirc_gate,model.generec_coupler,model.transport,model.cont_encoder.lift,
                   model.layers[1].attn,model.cont_encoder.blocks.blocks[2]):
        grads=[p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads)>0
    model.eval()
    y,samples=stream(model,x,interval=2)
    auto=free_forecast(model,x[:,:4],4)
    torch.testing.assert_close(y[:,3],auto[:,0],atol=1.e-5,rtol=1.e-5)
    assert check_snapshots(model,samples,target,tmp_path/"probe.npz")<1.e-4
    probes=np.load(tmp_path/"probe.npz")
    assert probes["frames"].tolist()==[8,10]
    assert probes["metrics"].shape==(2,50)
    assert np.isfinite(probes["metrics"]).all()
    # Injecting another answer into post-hoc probes cannot affect a forecast.
    check_snapshots(model,samples,1.-target,tmp_path/"other.npz")
    torch.testing.assert_close(stream(model,x)[0],y)
    assert make("no_settling").generec_coupler is None


def test_catalogue_masking_and_history_bound():
    f=rotated_pairs(flights(4,48,2107,"orbit",max_step=.05))
    bank={**vars(f),"pose":f.pose,"pitch":torch.zeros_like(f.roll),"frames":images(8,48)}
    d=decode_pose(encode_pose(bank))
    torch.testing.assert_close(d["state"],f.state.float(),atol=4.e-4,rtol=3.e-6)
    with torch.no_grad():
        stats,_=twins_test(make("no_feedback",passes=0).eval(),bank)
    for key in ("t-1","t+9"):
        assert abs(stats[key]-90)<.002
    a=WindowSampler([bank],143,batch=4,length=8)()
    b=WindowSampler([bank],143,batch=4,length=8)()
    assert a.shape==(4,8,INPUT+OUTPUT)
    assert torch.equal(a,b)


def test_movie_sensor_roundtrip(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    movie_path=tmp_path/"pixels.mp4"
    expected=images(1,7)[0].numpy()
    with movie(movie_path,(WIDTH,HEIGHT),24,lossless=True) as write:
        for z in expected:
            write(z)
    assert np.array_equal(np.stack(list(frames(movie_path))),expected)
