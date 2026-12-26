"""No particles are generated. Point detail must follow the estimated motion."""
import torch

from lrt.kerr.native import grid
from lrt.kerr.stars import carry_sky,points,compare_points


def test_stars_move_with_the_predicted_flow():
    h,w=64,128
    c=torch.full((1,3,h,w),.024)
    c[:,2]+=.034
    c[:,:,16,45]=.93
    future=torch.roll(c,4,-1)
    flow=torch.zeros(1,2,h,w)
    flow[:,0]=2.
    middle=grid(h,w,c.device,c.dtype)
    smooth=torch.nn.functional.avg_pool2d(future,5,1,2)
    result=carry_sky(c,smooth,flow,middle)
    assert result[0,0,16,49]>.65 and result[0,0,16,45]<.1
    assert torch.equal(carry_sky(c,smooth,flow,middle,0.),smooth)
    assert compare_points(points(result),points(future),1).tolist()==[[1.,1.,1.,1.]]
    flat=c.clone()
    flat[:,:,16,45]=flat[:,:,16,44]
    assert torch.equal(carry_sky(flat,smooth,flow,middle),smooth)


def test_warm_edges_are_excluded():
    c=torch.zeros((1,3,32,64))
    c[:,0]=.7
    c[:,1]=.2
    c[:,0,8,18]=1.
    base=grid(32,64,c.device,c.dtype)
    y=carry_sky(c,c*.8,torch.zeros((1,2,32,64)),base)
    assert torch.equal(y,c*.8)


def test_alignment_recovers_observed_phase_for_positive_and_negative_moves():
    from lrt.kerr.stars import align_sky,local_phase
    torch.manual_seed(5876)
    h,w=160,320
    x=torch.rand((1,1,h,w))
    x=torch.where(x>.982,x*.66,0.)
    previous=x.expand(-1,3,-1,-1)+.06
    current=torch.roll(previous,shifts=[2,-4],dims=[-2,-1])
    target=torch.roll(current,shifts=[2,-4],dims=[-2,-1])
    phase=local_phase(current[:,:1]-.06,previous[:,:1]-.06)
    assert (phase[:,0]+4).abs().max()<.1
    assert (phase[:,1]-2).abs().max()<.1
    assert phase[:,2].min()>12.
    smooth=torch.nn.functional.avg_pool2d(target,5,1,2)
    got=align_sky(previous,current,smooth,torch.zeros(1,2,h,w),grid(h,w,x.device,x.dtype))
    assert float((got-target).abs().mean())<.52*float((smooth-target).abs().mean())
