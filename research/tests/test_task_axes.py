import torch
import pytest
from lrt.kerr.deployment import controlled,rollout,verify,Law
from lrt.kerr.task_axes import normal_matrix
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.kerr.vision import VideoLRT


def test_task_axes_are_independent_of_pose_and_inputs():
    torch.set_num_threads(1)
    torch.manual_seed(107)
    model=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    for layer in model.layers:
        layer.marginal.calibrate([.28,.22,.18,.32])
    metric=normal_matrix(model)
    torch.testing.assert_close(metric.trace(),metric.new_tensor(1.))
    assert torch.linalg.eigvalsh(metric).min()>-1.e-12
    law=Law(group="vision_off_shape_hill",protect=4,pin=2,safeguard=.25,
            quantile_width=.07,steps=6)
    p,_,_=controlled(model,[.27]*50,[.16]*50,law)
    assert p.size==25 and p.eye.size()==(25,25)
    axes=p.covectors[-4:]
    torch.testing.assert_close(axes@axes.T,torch.eye(4,dtype=axes.dtype))
    base=p.covectors[:12]
    assert (axes@(base-base.mean(-1,keepdim=True)).T).abs().max()<1.e-8
    with torch.no_grad():
        for w in model.extra_pose.parameters():
            w.add_(.07)
    other,_,_=controlled(model,[.27]*50,[.16]*50,law)
    assert torch.equal(other.covectors,p.covectors)
    x=video_only(torch.rand(3,12,HEIGHT,WIDTH,3))
    a,probes=rollout(p,x[:,:11],law)
    b,_=rollout(other,x[:,:11],law,every=0)
    assert torch.equal(a["hidden"],b["hidden"])
    assert not torch.equal(a["output"],b["output"])
    assert verify(p,a,probes,x)["replay"].max()<2.e-6
    bad=Law(group="vision_off_shape",protect=24)
    with pytest.raises(ValueError):
        controlled(model,[.27]*50,[.16]*50,bad)
