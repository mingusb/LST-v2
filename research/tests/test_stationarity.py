import math
import numpy as np
import torch

from lrt.criticality import CriticalityEngine
from lrt.kerr.governor import GramMotion,signals,DRIVEN
from lrt.kerr.stationarity import correlations,motion,implied_jerks,excluded,MOTION
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import video_only
from lrt.monitor import Snapshot,score_snapshot


def test_jerk_constraint_includes_both_variance_branches():
    p=np.zeros(50)
    i=np.array([24,30,45,47])-1
    p[i]=[.019574733451,.514405012131,.626255,.153317272663]
    s=np.ones(50)
    s[i]=[.016786,.370359,.152798,.107955]
    js=implied_jerks(p)
    np.testing.assert_allclose(js,[.476850,.616429,1.285609,.476937],rtol=1.e-5)
    assert excluded(p,s,.03)
    for jerk in js:
        p[29]=jerk
        assert not excluded(p,s,.000001)


@torch.no_grad()
def test_motion_target_is_repeatable_with_changing_inputs():
    torch.manual_seed(94)
    torch.set_num_threads(1)
    d=32
    v=d/(2*math.pi*math.e)*.55
    c,u=correlations([.93,-.6,-.3,.4,.2,-.1,.15])
    ref=dict(width=d,radius=math.sqrt(d*(v-1.e-5)),lags=c)
    expected=motion(c,d,v)
    model=VideoLRT("closed_tangent",width=d,passes=1,matched=True).eval()
    controller=GramMotion(model,ref)
    state=controller.initial(3)
    x=video_only(torch.rand(3,26,32,64,3))
    engine=CriticalityEngine(d,aligned=True)
    for j in range(25):
        token=x[:,j:j+1]
        pred,nxt,info=controller.step(token,state,True)
        observed,again,_=model.step_encoded(token,info["h_bu"],state.trunk)
        assert torch.equal(observed,pred) and torch.equal(again.z_prev_s,nxt.trunk.z_prev_s)
        h=info["h_src"][:,0]
        assert (h[0]-h[1]).abs().max()>.01
        assert info["target_error"].max()<.00001
        np.testing.assert_allclose(h.var(-1,unbiased=False)+1.e-5,v,rtol=5.e-6)
        if j>=7:
            q=signals(state.history,h,info["h_bu"][:,0],info["h_dest"][:,0],info["h_in"][:,0])
            np.testing.assert_allclose(q[:,[DRIVEN.index(k) for k in MOTION]],
                np.broadcast_to(expected,(len(x),len(expected))),atol=8.e-6)
            if j in (7,13,24):
                site=Snapshot.capture(j+1,state.trunk,token,pred,info,[*state.history[0],h[0]],
                                      state.previous_input[0,0])
                measured,_,error=score_snapshot(model,engine,site,x[:1,j+1:j+2])
                # As in test_homeostasis, the auditor extracts a single
                # sample from a batch of three. The CPU matmul kernels differ.
                assert error<2.e-5
                np.testing.assert_allclose(measured[np.subtract(MOTION,1)],expected,atol=8.e-6)
        state=nxt
    # Check that the controlled state still carries new information when
    # everything before this exposure is identical.
    first=controller.step(x[:,-1:],state)[1]
    last=controller.step(x[:,-1:].roll(1,0),state)[1]
    delta=(first.history[:,-1]-last.history[:,-1]).norm(dim=-1)
    assert (delta>.0001).all() and (delta<=2.*ref["radius"]*math.sqrt(u)+1.e-5).all()


def test_low_speed_matrix_matches_live_diagnostics_to_double_precision():
    # Small differences expose either missing stabilizer in the denominator.
    d=32
    eps=1.e-5
    corr=.99934**np.arange(8)
    v=.127
    i=np.arange(8)
    g=corr[np.abs(i[:,None]-i[None,:])]*d*(v-eps)
    Q=np.linalg.qr(np.c_[np.ones(d),np.eye(d)[:,:8]])[0][:,1:]
    h=torch.from_numpy(np.linalg.cholesky(g)@Q.T)
    window=h[None]
    measured=signals(window[:,:-1],window[:,-1],window[:,3],window[:,4],window[:,1])[0]
    expected=motion(corr,d,v)
    np.testing.assert_allclose(measured[[DRIVEN.index(k) for k in MOTION]].numpy(),expected,
                               rtol=1.e-10,atol=2.e-11)
    point=np.zeros(50)
    point[np.subtract(MOTION,1)]=expected
    point[44]=1.-v/(d/(2.*math.pi*math.e))
    np.testing.assert_allclose(implied_jerks(point,width=d)[0],expected[MOTION.index(30)],atol=1.e-11)
    assert not excluded(point,np.ones(50),1.e-10,width=d)
