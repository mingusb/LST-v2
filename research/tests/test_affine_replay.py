import numpy as np
import pytest
import torch

from lrt.kerr.affine_replay import affine_partials,inspect_stream
from lrt.kerr.deployment import controlled,rollout,verify,Law
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only


@pytest.mark.parametrize("arm,law,free",[
    ("closed_tangent",Law(),None),
    ("closed_path",Law(group="servo_moments",steps=6,spread=True),None),
    ("closed_tangent",Law(group="dual_size",steps=3,arrival=.2,angular=True),10)])
def test_singleton_and_batched_affine_instruments_match(arm,law,free):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    point=np.full(50,.3)
    point[31]=.0203
    m=VideoLRT(arm,width=32,passes=1,matched=True,event=True).eval()
    for layer in m.layers:
        layer.marginal.calibrate([.364916712,.252961814,.169416726,.212704748])
    p,_,_=controlled(m,point,np.ones(50),law)
    x=video_only(torch.rand(3,13,HEIGHT,WIDTH,3))
    data,shots=rollout(p,x[:,:-1],law,every=1,feedback_after=free,all_members=True)
    result=inspect_stream(p,data,shots,x,full_check=True)
    for i,stream in enumerate(shots):
        out=verify(p,{k:v[i:i+1] for k,v in data.items()},stream,x[i:i+1])
        for k,value in out.items():
            if k!="replay":
                np.testing.assert_array_equal(value,result[k][i])
    assert result["replay"].max()<1.e-5
    shots[1][1].source_input[2]+=1.
    with pytest.raises(ArithmeticError):
        inspect_stream(p,data,shots,x)


def test_reject_ordinary_nonlinear_layer():
    m=VideoLRT("full",width=32,passes=1,matched=True,event=True).eval()
    with pytest.raises(ValueError):
        affine_partials(m)
