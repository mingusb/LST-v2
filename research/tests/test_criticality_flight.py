"""Probe comparability, surrogate leakage checks and joint target feasibility."""

import numpy as np
import pytest
import torch

from lrt.criticality import CriticalityEngine
from lrt.kerr.probes import replay
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.kerr.vision import VideoLRT
from lrt.operating import OperatingProfile


def setup_probe():
    torch.manual_seed(213)
    model=VideoLRT(width=32,passes=1,matched=True).eval()
    obs=video_only(torch.rand(1,9,HEIGHT,WIDTH,3))
    return model,obs,CriticalityEngine(32,aligned=True)


def test_same_live_and_training_metrics():
    model,x,engine=setup_probe()
    error,normalized=replay(model,x)
    assert error<1.e-5 and normalized.max()<.002
    before=engine.evaluate_metrics(model,x)
    assert torch.allclose(before[11],2*before[0])
    assert abs(float(before[21]-1+2*before[18]**2))<.001
    assert abs(float(before[2]-before[1].exp()))>1.e-6
    # A different next exposure may alter the post-hoc surprise alone.
    x[:,-1]=video_only(torch.rand(1,HEIGHT,WIDTH,3))
    after=engine.evaluate_metrics(model,x)
    keep=torch.arange(50)!=42
    torch.testing.assert_close(before[keep],after[keep])
    assert abs(float(before[42]-after[42]))>1.e-6
    with pytest.raises(ValueError):
        engine.evaluate_metrics(model,x[:,:8])


def test_linked_profile_fit_and_pcgrad(tmp_path):
    model,x,engine=setup_probe()
    row=engine.evaluate_metrics(model,x).numpy()
    data=row[None].repeat(33,0)
    data[:,2]+=np.linspace(-.01,.01,len(data))
    profile=OperatingProfile.fit(data,model.d_model,{"sample":"test"})
    assert any(np.array_equal(r,profile.center) for r in data)
    file=tmp_path/"cal.json"
    profile.save(file)
    trained=CriticalityEngine(model.d_model,profile=OperatingProfile.read(file))
    # Use a different probe from the calibration clip.
    ms,loss=trained.backward_pcgrad_criticality(model,x.flip(1))
    assert len(ms)==50 and np.isfinite(loss) and loss>0
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert model.layers[-1].attn.W_Q.weight.grad.abs().sum()>0
    with pytest.raises(ValueError):
        CriticalityEngine(64,profile=profile)
