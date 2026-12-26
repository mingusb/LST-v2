import pytest
import torch

from lrt.criticality import CriticalityEngine
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.kerr.governor import Governor,Settings,signals,DRIVEN
from lrt.monitor import Snapshot,score_snapshot


def sample():
    torch.set_num_threads(1)
    torch.manual_seed(58)
    model=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    for layer in model.layers:
        layer.marginal.calibrate([.28,.22,.18,.32])
    x=video_only(torch.rand(3,11,HEIGHT,WIDTH,3))
    return model,x


@torch.no_grad()
def test_governor_bypass_and_endogenous_readings():
    m,x=sample()
    governor=Governor(m,[0.]*50,[1.]*50,Settings(steps=0))
    state=governor.initial(3)
    plain=m.init_state(3,"cpu")
    engine=CriticalityEngine(m.d_model,aligned=True)
    for j in range(10):
        token=x[:,j:j+1]
        y,nxt,info=governor.step(token,state,True)
        a,plain,_=m.step(token,plain,True)
        assert torch.equal(y,a) and not info["intervention"].any()
        assert torch.equal(plain.z_prev_s,nxt.trunk.z_prev_s)
        if j>=7:
            v=signals(state.history,info["h_src"][:,0],info["h_bu"][:,0],
                      info["h_dest"][:,0],info["h_in"][:,0])
            hist=[*state.history[0],info["h_src"][0,0]]
            s=Snapshot.capture(j+1,state.trunk,token,y,info,hist,state.previous_input[0,0])
            raw,_,err=score_snapshot(m,engine,s,x[:,j+1:j+2])
            assert err<1.e-6
            torch.testing.assert_close(v[0],raw[[k-1 for k in DRIVEN]],rtol=2.e-5,atol=5.e-6)
        state=nxt


@pytest.mark.parametrize("keep",[0.,3.])
@torch.no_grad()
def test_adjustment_changes_real_dynamics_and_never_reads_a_future_input(keep):
    m,x=sample()
    cfg=Settings(limit=.18,steps=3,keep_pose=keep)
    g=Governor(m,[.7]*50,[1.]*50,cfg)
    state=g.initial(len(x))
    for j in range(7):
        _,state,info=g.step(x[:,j:j+1],state)
        assert not info["intervention"].any()
    packet=x[:,7:8]
    with pytest.raises(ValueError):
        g.step(x[:,7:9],state)
    y,nxt,info=g.step(packet,state,True)
    assert 0.<float(info["intervention"].min())<=float(info["intervention"].max())<=.180002
    pred,actual,detail=m.step_encoded(packet,info["h_bu"],state.trunk,True)
    assert torch.equal(y,pred) and torch.equal(actual.z_prev_s,nxt.trunk.z_prev_s)
    assert not torch.equal(y,info["original_prediction"])
    assert torch.equal(detail["h_src"],info["h_src"])
    proto=m.step(packet,state.trunk,True)[2]
    base=info["original_drive"][:,0]
    args=(state.history,proto["h_dest"][:,0],proto["h_in"][:,0],proto["h_src"][:,0])
    change=info["h_bu"][:,0]-base
    old=g._cost(g.residual(base,*args),torch.zeros_like(change))
    after=g._cost(g.residual(info["h_bu"][:,0],*args),change)
    assert torch.all(after<old)
    # A downstream readout is excluded from the feedback law even when
    # regularizing the frozen base pose proposal.
    m.extra_pose[-1].bias.add_(1.)
    x[:,8:]+=2.
    y2,nxt2,info2=g.step(x[:,7:8],state,True)
    assert torch.equal(info["h_bu"],info2["h_bu"])
    assert torch.equal(nxt.trunk.z_prev_s,nxt2.trunk.z_prev_s)
    assert not torch.equal(y,y2)
    for k,v in zip(nxt.trunk.kv_caches,nxt2.trunk.kv_caches):
        assert all(torch.equal(a,b) for a,b in zip(k,v))


def test_metric_jacobian_matches_differentiation_through_both_layers():
    model,x=sample()
    g=Governor(model,[.5]*50,[1.]*50,Settings(steps=1))
    state=g.initial(3)
    for i in range(7):
        state=g.step(x[:,i:i+1],state)[1]
    packet=x[:,7:8]
    with torch.no_grad():
        _,_,q=model.step(packet,state.trunk)
        estimate,_=g.grad(q["h_bu"][:,0],state.history,q["h_dest"][:,0],q["h_in"][:,0],q["h_src"][:,0])
    def whole(b):
        a=model.step_encoded(packet,b[:,None,:],state.trunk)[2]
        return signals(state.history,a["h_src"][:,0],b,a["h_dest"][:,0],a["h_in"][:,0]).sum(0)
    exact=torch.func.jacrev(whole)(q["h_bu"][:,0]).transpose(0,1)
    torch.testing.assert_close(estimate,exact,atol=5.e-5,rtol=1.e-4)

@pytest.mark.parametrize("subset",["variance","size","align","moments","shape","spread","scales"])
@torch.no_grad()
def test_projection_targets_actual_values_and_leaves_past_unchanged(subset):
    from lrt.kerr.levelset import LevelSet,Projection,GROUPS
    m,x=sample()
    g=LevelSet(m,[.8]*50,[1.]*50,Projection(group=subset,limit=.3,steps=3))
    state=g.initial(3)
    for i in range(7):
        _,state,_=g.step(x[:,i:i+1],state)
    old=state.history.clone()
    inp=x[:,7:8]
    _,_,q=m.step(inp,state.trunk)
    params=(state.history,q["h_dest"][:,0],q["h_in"][:,0],q["h_src"][:,0])
    before=g.residual(q["h_bu"][:,0],*params)
    y,post,a=g.step(inp,state,True)
    actual=signals(state.history,a["h_src"][:,0],a["h_bu"][:,0],a["h_dest"][:,0],a["h_in"][:,0])
    after=g.residual(a["h_bu"][:,0],*params)
    torch.testing.assert_close(after[:,:len(GROUPS[subset])],actual[:,g.slot]-.8,atol=4.e-6,rtol=2.e-5)
    assert (after.square().sum(-1)<before.square().sum(-1)).all()
    assert a["intervention"].max()<.30001 and torch.equal(old,state.history)
    assert torch.equal(post.history[:,-1],a["h_src"][:,0])
    assert torch.equal(m.step_encoded(inp,a["h_bu"],state.trunk)[0],y)

@pytest.mark.parametrize("protect",[0.,1.])
@torch.no_grad()
def test_two_real_drive_changes_are_recorded_and_needed_for_replay(protect):
    from lrt.kerr.dual import DualDrive,DualPlan
    from dataclasses import replace
    m,x=sample()
    law=DualPlan(limit=.6,group="moments",steps=4,safeguard=protect)
    g=DualDrive(m,[.48]*50,[1.]*50,law)
    state=g.initial(len(x))
    engine=CriticalityEngine(m.d_model,aligned=True)
    for i in range(9):
        token=x[:,i:i+1]
        y,post,info=g.step(token,state,True)
        if i>=7:
            assert info["gate_action"].min()>0. and info["visual_action"].min()>0.
            assert info["intervention"].max()<.60001
            augmented=m.step_driven(token,info["h_bu"],state.trunk,True,gate_drive=info["gate_drive"])
            assert torch.equal(y,augmented[0])
            assert torch.equal(augmented[1].z_prev_s,post.trunk.z_prev_s)
            hist=[*state.history[0],info["h_src"][0,0]]
            record=Snapshot.capture(i+1,state.trunk,token,y,info,hist,state.previous_input[0,0])
            obs,_,e=score_snapshot(m,engine,record,x[:,i+1:i+2])
            assert e<1.e-5
            fake=replace(record,gate_drive=None)
            assert score_snapshot(m,engine,fake,x[:,i+1:i+2])[2]>.0001
            act=signals(state.history,info["h_src"][:,0],info["h_bu"][:,0],info["h_dest"][:,0],info["h_in"][:,0])
            torch.testing.assert_close(obs[[k-1 for k in DRIVEN]],act[0],atol=5.e-6,rtol=5.e-6)
        else:
            assert "gate_drive" not in info
        state=post
