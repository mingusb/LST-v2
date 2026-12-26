import math

import numpy as np
import torch
from torch.nn import functional as F

from lrt.kerr.deployment import Law,rollout,verify
from lrt.kerr.stationarity import correlations,motion,MOTION
from lrt.kerr.sensors import video_only,HEIGHT,WIDTH
from lrt.kerr.trajectory import Trajectory,fit_camera,residual
from lrt.kerr.vision import VideoLRT


def test_cone_intersection_and_conditional_block_gradient():
    torch.manual_seed(432)
    torch.set_num_threads(1)
    d=32
    sample=lambda:torch.randn(7,d,dtype=torch.float64)
    b=sample()
    ray=F.normalize(sample(),dim=-1)
    def around(v,t):
        w=sample()
        w=w-v*(w*v).sum(-1,keepdim=True)
        return v*t+F.normalize(w,dim=-1)*math.sqrt(1.-t*t)
    h=around(ray,.48)
    previous=around(ray,.55)
    zero=torch.zeros_like(b)
    ratio=.52
    m=around(ray,.96)*3.
    chosen=fit_camera(previous+.2*ray+.3*b*(b.norm(dim=-1,keepdim=True).reciprocal()),
                         h,previous,m,.48,.55,ratio)
    for x,w in [(h,.48),(previous,.55)]:
        torch.testing.assert_close(F.cosine_similarity(chosen,x),zero[:,0]+w,atol=1.e-10,rtol=1.e-10)
    gap=(m-chosen).norm(dim=-1)/(chosen.square().sum(-1)+1.e-5).sqrt()
    torch.testing.assert_close(gap,zero[:,0]+ratio,atol=1.e-10,rtol=1.e-10)
    w=sample().T.repeat(1,5)[:,:d]
    z=b.requires_grad_(True)
    v,g=residual(z,m+z@w.T,w)
    actual=torch.autograd.grad(v.sum(),z)[0]
    torch.testing.assert_close(g,actual,atol=1.e-11,rtol=1.e-11)


def test_replayed_motion_and_feedback_are_causal():
    torch.manual_seed(924)
    torch.set_num_threads(1)
    d=32
    variance=.8
    lag,_=correlations([.95,-.5,.05,.12,-.1,.3,-.1])
    target=motion(lag,d,variance)
    ref=dict(width=d,radius=math.sqrt(d*(variance-1.e-5)),lags=lag)
    point=np.full(50,.5)
    point[41]=.8
    point[27]=.89
    model=VideoLRT("closed_tangent",width=d,passes=1,matched=True,event=True).eval()
    for l in model.layers:
        l.marginal.calibrate([.28,.22,.18,.32])
    x=video_only(torch.rand(3,14,HEIGHT,WIDTH,3))
    for name in ("motion","block_power","block_full"):
        solver=Trajectory(model,ref,point,np.full(50,.1),name,steps=5)
        law=Law(group="trajectory_"+name,order=7)
        control,snaps=rollout(solver,x[:,:-1],law,every=2)
        shorter,_=rollout(solver,x[:,:10],law,every=0)
        assert torch.equal(shorter["output"],control["output"][:,:10])
        assert control["gate"].min()>0.
        assert (control["hidden"][0,8]-control["hidden"][1,8]).abs().max()>.01
        evidence=verify(solver,control,snaps,x)
        assert evidence["replay"].max()<2.e-5
        np.testing.assert_allclose(evidence["values"][:,np.subtract(MOTION,1)],
            np.broadcast_to(target,(len(snaps),len(target))),atol=2.e-5)
