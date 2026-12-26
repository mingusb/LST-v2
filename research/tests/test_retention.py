"""Retention claims use independent optimization, streams and reference inputs."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from lrt.kerr.assessment import stream
from lrt.kerr.retention import (ProbePlan,assert_lock,compare_weights,compare_observations,
                                medoid,reference_stats,run_plan,split_drift)
from lrt.kerr.sensors import HEIGHT,WIDTH,SMALL,POSE,video_only
from lrt.kerr.vision import VideoLRT
from lrt.operating import OperatingProfile


def test_locked_measurements_with_changed_readouts():
    torch.manual_seed(711)
    model=VideoLRT("fixed_core",width=32,passes=1,matched=True).eval()
    burn=deepcopy(model)
    trainable=model.lock_dynamics()
    assert all(k.startswith(("rgb.","transport.","extra_pose.")) for k in trainable)
    bank={"frames":torch.rand(1,23,HEIGHT,WIDTH,3)}
    x=video_only(bank["frames"])
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.006)
    model.train()
    out,_=model(x[:,:8])
    (out[...,:POSE].square().mean()+out[...,SMALL:].square().mean()).backward()
    optimizer.step()
    model.eval()
    assert_lock(compare_weights(burn,model))
    out1,_=model(x[:,:8])
    assert not torch.equal(out1[...,SMALL:],out[...,SMALL:])
    assert not torch.equal(out1[...,:POSE],out[...,:POSE])
    assert torch.equal(out1[...,POSE:SMALL],out[...,POSE:SMALL])
    plan=ProbePlan("tiny",1,stride=4)
    a=run_plan(burn,bank,plan)
    b=run_plan(model,bank,plan)
    assert compare_observations(a["values"],b["values"])["equal_metrics"]==50
    assert a["forecast_sha256"]!=b["forecast_sha256"]
    with torch.no_grad():
        model.unembed.weight[0,0].add_(1.)
    with pytest.raises(AssertionError):
        assert_lock(compare_weights(burn,model))


def test_self_fed_stream_has_no_future_exposures():
    torch.manual_seed(8712)
    model=VideoLRT("fixed_center",width=32,passes=1,matched=True).eval()
    frames=torch.rand(1,22,HEIGHT,WIDTH,3)
    z=video_only(frames)
    y,_=stream(model,z[:,:21],feedback_after=10)
    frames[:,10:]=0.
    new,_=stream(model,video_only(frames)[:,:21],feedback_after=10)
    assert torch.equal(y,new)
    with pytest.raises(ValueError):
        stream(model,z,feedback_after=0)
    a=run_plan(model,{"frames":frames},ProbePlan("tiny",1,"free",1))
    assert a["values"].shape==(12,50)
    np.testing.assert_array_equal(a["keys"][:,1],np.arange(10,22))
    frames[:,10:]=1.
    b=run_plan(model,{"frames":frames},ProbePlan("tiny",1,"free",1))
    assert compare_observations(a["values"],b["values"])["equal_metrics"]==49
    assert not np.array_equal(a["values"][:,42],b["values"][:,42])


def test_constant_point_and_shift_are_distinct():
    z=np.zeros((32,50))
    z[:,21]=1
    z[:,3]=np.arange(32)*.1
    profile=OperatingProfile.fit(z,32,{})
    i,c=medoid(z,profile)
    assert np.array_equal(z[i],c)
    stats=reference_stats(z,c,profile)
    assert stats["all_constant"]==49 and stats["all_exact"]==49
    assert compare_observations(z,z)["equal_metrics"]==50
    assert stats["always_within"]["0.1"]==49
    k=np.array([(j//16,(j//4)%4,j%4+1,4) for j in range(32)])
    dr=split_drift(z,k,profile)
    assert dr["flights"]==8
    assert abs(dr["signed"][3]-.2/profile.scale[3])<1.e-8
    assert dr["average_absolute_shift"]>0
    with pytest.raises(ValueError):
        compare_observations(z,z[:4])


def test_closed_rgb_loop_keeps_autonomous_measurements_after_pose_optimization():
    torch.manual_seed(808)
    m=VideoLRT("closed_regulated",width=32,passes=1,matched=True).eval()
    old=deepcopy(m)
    trainable=m.lock_dynamics()
    assert trainable and all(k.startswith("extra_pose.") for k in trainable)
    bank={"frames":torch.rand(1,23,HEIGHT,WIDTH,3)}
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.005)
    y,_=m(video_only(bank["frames"][:,:10]))
    y[...,:POSE].square().mean().backward()
    opt.step()
    plan=ProbePlan("test",1,"free",1)
    before=run_plan(old,bank,plan)
    after=run_plan(m,bank,plan)
    assert before["forecast_sha256"]==after["forecast_sha256"]
    assert before["pose_sha256"]!=after["pose_sha256"]
    assert np.array_equal(before["values"],after["values"])
