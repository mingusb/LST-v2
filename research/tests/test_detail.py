"""Tests that the two movie paths see the same causal detector stream."""

from dataclasses import asdict
import numpy as np
import pytest
import torch

from lrt.kerr.detail import NativeDecoder
from lrt.kerr.detail_data import features
from lrt.kerr.detail_train import scores
from lrt.kerr.inference import infer
from lrt.kerr.movies import frames,movie
from lrt.kerr.native import detector,displaced,movie_camera,native_video,readout,tensor
from lrt.kerr.sensors import PIXELS,SMALL,video_only
from lrt.kerr.training import Training
from lrt.kerr.vision import VideoLRT


def small_model():
    torch.manual_seed(122)
    cfg=Training(width=32,passes=1,matched=True,event=True)
    return VideoLRT(cfg.variant,cfg.width,cfg.passes,True,True,True).eval(),cfg


def test_triples_match_incremental_and_ignore_the_future():
    net,_=small_model()
    rgb=torch.randint(256,(2,6,64,128,3),dtype=torch.uint8)
    prev=torch.randint(256,(2,8,32,64,3),dtype=torch.uint8)
    cached=features(net,rgb,prev,device="cpu")
    changed=rgb.clone()
    changed[:,3:]=255-changed[:,3:]
    other=features(net,changed,prev,device="cpu")
    for a,b in zip(cached,other):
        torch.testing.assert_close(a[[0,1,4,5]],b[[0,1,4,5]],rtol=2e-5,atol=1e-5)
    with torch.no_grad():
        state=net.init_state(2,"cpu")
        for frame in prev.unbind(1):
            _,state,_=net.step(video_only(frame[:,None]),state)
        for j in range(5):
            inp=detector(rgb[:,j].permute(0,3,1,2).float()/255.)
            y,state,info=net.step(video_only(inp[:,None]),state)
            if j==0:
                continue
            h=info["h_final"][:,0]
            packed=(*readout(net,h),net.ln_f(h))
            for v,u in zip(packed,cached):
                torch.testing.assert_close(v,u[[j-1,j+3]],rtol=1e-4,atol=1e-5)


@pytest.mark.parametrize("variant",["full","no_lrt","no_previous"])
def test_native_gradient_and_missing_inputs(variant):
    torch.manual_seed(35)
    model=NativeDecoder(32,variant)
    previous,current,target=torch.rand(3,1,3,64,128)
    field=torch.randn(1,4,8,16)
    proposal=torch.rand(1,3,32,64)
    hidden=torch.randn(1,32)
    y=model(previous,current,field,proposal,hidden)
    assert 0<=y.min() and y.max()<=1 and y.shape==current.shape
    loss,_=model.loss(previous,current,field,proposal,hidden,target)
    loss.backward()
    for branch in (model.local,*model.stages):
        gradients=[p.grad for p in branch.parameters()]
        assert all(torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum() for g in gradients)>0
    if variant=="no_lrt":
        torch.testing.assert_close(y,model(previous,current,field+2,1-proposal,-hidden),rtol=0,atol=0)
    elif variant=="no_previous":
        torch.testing.assert_close(y,model(1-previous,current,field,proposal,hidden),rtol=0,atol=0)
    else:
        assert not torch.equal(y,model(1-previous,current,field,proposal,hidden))
        assert not torch.equal(y,model(previous,current,-field,proposal,-hidden))


def test_lift_and_ssim():
    x=torch.zeros(1,3,64,128)
    x[:,:,12,40]=1
    v=torch.zeros(1,2,64,128)
    v[:,0]=1
    v[:,1]=-1
    torch.testing.assert_close(displaced(x,v),torch.roll(x,(-2,2),(-2,-1)))
    torch.testing.assert_close(scores(x,x),torch.tensor([[0.,0.,0.,1.]]))


def test_same_native_and_pose_inputs(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    net,cfg=small_model()
    torch.save(dict(settings=asdict(cfg),weights=net.state_dict()),tmp_path/"model.pt")
    source=tmp_path/"clip.mp4"
    rgb=np.random.default_rng(9).integers(0,256,(12,64,128,3),dtype=np.uint8)
    with movie(source,(128,64),24,lossless=True) as write:
        for frame in rgb:
            write(frame)
    data=movie_camera(source,"cpu")
    torch.testing.assert_close(data[0,2],detector(tensor(rgb[2],"cpu"))[0])
    out=tmp_path/"comparison"
    info=infer(tmp_path,out,source=source,device="cpu",interval=2)
    assert info["targets"]==11
    report=native_video(tmp_path,source,out/"native.mp4",device="cpu",compare=out/"prediction.npz")
    assert report["identical_sensor"] and report["max_pose_discrepancy"]<1e-5
    assert len(list(frames(out/"native.mp4")))==11
    with np.load(out/"prediction.npz") as z:
        assert z["target_frame"].tolist()==list(range(1,12))
        np.testing.assert_array_equal(z["detector"],data[0,:-1].numpy())
        y=torch.from_numpy(z["output"][:,SMALL:])
        err=(y-data[0,1:].reshape(-1,PIXELS)).abs().mean()
        assert info["metrics"]["rgb_mae"]==pytest.approx(float(err),abs=1e-6)

    
@torch.no_grad()
def test_preview_is_the_actual_coarse_model():
    from lrt.kerr.native import transport
    m,_=small_model()
    frame=torch.rand(2,3,32,64)
    frame[:,:,8:16,8:16]=0
    x=video_only(frame.permute(0,2,3,1)[:,None])
    y,_,info=m.step(x,m.init_state(2,"cpu"))
    expected=y[:,0,SMALL:].reshape(2,32,64,3).permute(0,3,1,2)
    fa,fb=readout(m,info["h_final"])
    measured=transport(frame,fa,fb,mask_tiles=True)
    torch.testing.assert_close(expected,measured,rtol=3e-5,atol=1.0e-5)
