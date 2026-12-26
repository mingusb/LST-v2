"""A readout must use only the states the controller actually achieved."""
import math
import torch
import pytest
from lrt.kerr.stationarity import correlations
from lrt.kerr.vision import VideoLRT
from lrt.kerr.innovation import features,paired_states,Decoder,pose_prediction,innovation
from lrt.kerr.governor import GramMotion
from lrt.kerr.sensors import video_only


@torch.no_grad()
def test_training_features_replay_causal_control():
    torch.manual_seed(995)
    torch.set_num_threads(1)
    d=32
    v=d/(2*math.pi*math.e)*.55
    c,u=correlations([.93,-.6,-.3,.4,.2,-.1,.15])
    reference=dict(width=d,radius=math.sqrt(d*(v-1.e-5)),lags=c)
    model=VideoLRT("closed_tangent",width=d,passes=1,matched=True).eval()
    law=GramMotion(model,reference)
    s=law.initial(2)
    plain=model.init_state(2,"cpu")
    x=video_only(torch.rand(2,19,32,64,3))
    actual,teacher,error=paired_states(law,x)
    assert error<1.e-5
    held=features(actual,reference,7)
    for i in range(19):
        _,s,info=law.step(x[:,i:i+1],s)
        _,plain,_=model.step(x[:,i:i+1],plain)
        torch.testing.assert_close(teacher[:,i:i+1],plain.z_prev_s,rtol=5.e-5,atol=5.e-5)
        torch.testing.assert_close(actual[:,i:i+1],s.trunk.z_prev_s,rtol=5.e-5,atol=5.e-5)
        one=innovation(actual[:,:i+1],reference,7)
        torch.testing.assert_close(torch.nn.functional.normalize(one,dim=-1)*math.sqrt(d),held[:,i,-d:])
    changed=actual.clone()
    changed[:,10:]+=3.
    assert torch.equal(features(changed,reference,7)[:,:10],held[:,:10])
    decoder=Decoder(d=d,view="motion")
    code,delta=decoder(held)
    assert pose_prediction(model,code,delta).shape==(2,19,12)
    assert not torch.equal(teacher,actual)


@pytest.mark.parametrize("view",("state","innovation"))
def test_ablated_inputs_are_absent(view):
    torch.manual_seed(5638)
    m=Decoder(d=32,view=view).eval()
    x=torch.randn(4,128)
    y=x.clone()
    if view=="state":
        y[:,32:]*=3.
    else:
        y[:,:96]*=3.
    assert torch.equal(m(y)[0],m(x)[0])
