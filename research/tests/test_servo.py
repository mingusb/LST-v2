import pytest
import torch

from lrt.kerr.servo import Servo,ServoPlan
from lrt.kerr.deployment import controlled,rollout,verify,Law
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only


def network():
    torch.set_num_threads(1)
    torch.manual_seed(1111)
    m=VideoLRT("closed_tangent",width=32,passes=1,matched=True,event=True).eval()
    for layer in m.layers:
        layer.marginal.calibrate([.28,.22,.18,.32])
    return m


@pytest.mark.parametrize("group",["size_hill","shape_turn","shape_memory","shape_steady","moments_jerk","energy_turn","energy_jerk"])
def test_servo_differentiates_mixed_and_camera_commands(group):
    m=network()
    law=ServoPlan(group=group,safeguard=3.,leverage=.6)
    p=Servo(m,[.5]*50,[.12]*50,law)
    x=torch.randn(2,64,dtype=torch.float64)*.1
    args=[torch.randn(2,32,dtype=torch.float64) for _ in range(4)]
    args.append(torch.randn(2,7,32,dtype=torch.float64))
    v,j=p.evaluate(x,*args,gradient=True)
    actual=p.evaluate(x,*args)
    torch.testing.assert_close(v,actual,atol=1.e-13,rtol=1.e-13)
    grad=torch.autograd.functional.jacobian(lambda u:p.evaluate(u,*args).sum(0),x)
    torch.testing.assert_close(j,grad.transpose(0,1),atol=1.e-9,rtol=1.e-10)


@pytest.mark.parametrize("variant",["servo_shape","flow_short_shape"])
def test_servo_intervention_uses_real_caches_and_does_not_peek(variant):
    m=network()
    x=video_only(torch.rand(3,11,HEIGHT,WIDTH,3))
    cfg=Law(group=variant,safeguard=3.,leverage=.6,steps=6)
    p,_,_=controlled(m,[.27]*50,[.16]*50,cfg)
    data,observations=rollout(p,x[:,:10],cfg,every=1)
    short,_=rollout(p,x[:,:8],cfg,every=0)
    torch.testing.assert_close(data["output"][:,:8],short["output"],atol=0,rtol=0)
    assert data["correction"].min()>0 and data["gate"].min()>0
    result=verify(p,data,observations,x)
    assert result["replay"].max()<2.e-6
    assert result["values"].shape==(3,50)
    unc,_,_=controlled(m,[.27]*50,[.16]*50,Law())
    plain,_=rollout(unc,x[:,:10],Law(),every=0)
    assert torch.equal(data["hidden"][:,:7],plain["hidden"][:,:7])
    assert (data["hidden"][:,7:]-plain["hidden"][:,7:]).abs().max()>.01


def test_perturbation_propagates_through_history_and_readouts():
    from lrt.kerr.controlled_impulse import response,FIELDS
    from lrt.kerr.perturb import response as reference
    m=network()
    x=video_only(torch.rand(3,11,HEIGHT,WIDTH,3))
    kwargs=dict(step=7,horizon=2)
    p,_,_=controlled(m,[.27]*50,[.16]*50,Law())
    ordinary=reference(m,x,**kwargs)
    result=response(p,x,Law(),**kwargs)
    torch.testing.assert_close(result["trunk_ratio"],ordinary["ratio"],rtol=0,atol=0)
    assert result["duplicate_max"]==0
    assert result["gain"][...,FIELDS.index("action")].max()==0
    law=Law(group="servo_size",leverage=.5,steps=4)
    c,_,_=controlled(m,[.27]*50,[.16]*50,law)
    result=response(c,x,law,**kwargs)
    assert result["gain"][...,FIELDS.index("history")][:,:,0].max()==0
    assert result["gain"][...,FIELDS.index("history")][:,:,1].min()>0
    assert result["gain"][...,FIELDS.index("action")].max()>0
    assert result["driven"].shape==(4,3,3,18)


def test_prefix_control_binds_observations_without_changing_the_reference():
    from lrt.kerr.guided import hill_direction
    from lrt.kerr.servo import statistics
    m=network()
    x=video_only(torch.rand(2,11,HEIGHT,WIDTH,3))
    ref=[.27]*50
    cfg=Law(group="guided_shape_hill_roll",steps=6,quantile_width=.07,safeguard=.25)
    p,r,_=controlled(m,ref,[.16]*50,cfg)
    assert r.tolist()==ref
    a,probes=rollout(p,x[:,:10],cfg,every=1)
    b,_=rollout(p,x[:,:8],cfg,every=0)
    assert torch.equal(a["output"][:,:8],b["output"])
    p0,_,_=controlled(m,ref,[.16]*50,Law())
    z,_=rollout(p0,x[:,:8],Law(),every=0)
    assert torch.equal(a["hidden"][:,0],z["hidden"][:,0])
    assert (a["hidden"][:,1]-z["hidden"][:,1]).abs().max()>.01
    assert verify(p,a,probes,x)["replay"].max()<2.e-6
    h=torch.randn(5,96,dtype=torch.float64)
    y,g=statistics(h,None,(17,),True)
    for scale in (.0,.012,.2):
        err=torch.full_like(y[17],scale)
        grad=hill_direction(h,y[17],err,.07)
        assert grad.isfinite().all()
        torch.testing.assert_close(grad.sum(-1),h.new_zeros(5))
        if not scale:
            torch.testing.assert_close(grad,g[17],atol=1.e-10,rtol=1.e-10)


def test_first_frame_and_variable_length_window():
    from lrt.kerr.guided import window_spread
    m=network()
    for k in (1,2,5,6):
        x=torch.randn(3,32,dtype=torch.float64,requires_grad=True)
        history=torch.randn(3,k,32,dtype=x.dtype)
        y,grad=window_spread(x,history)
        jac=torch.autograd.grad(y.sum(),x)[0]
        torch.testing.assert_close(jac,grad)
    x=video_only(torch.rand(2,11,HEIGHT,WIDTH,3))
    cfg=Law(group="fill_full_hill_roll",steps=6,quantile_width=.07,safeguard=.25)
    p,r,_=controlled(m,[.27]*50,[.16]*50,cfg)
    plain,_,_=controlled(m,[.27]*50,[.16]*50,Law())
    states,probes=rollout(p,x[:,:10],cfg,every=1)
    z,_=rollout(plain,x[:,:8],Law(),every=0)
    assert (z["hidden"][:,0]-states["hidden"][:,0]).abs().max()>.01
    short,_=rollout(p,x[:,:8],cfg,every=0)
    assert torch.equal(short["output"],states["output"][:,:8])
    assert verify(p,states,probes,x)["replay"].max()<2.e-6


def test_smooth_search_preserves_tail_statistic_and_finishes_with_exact_gradient():
    from lrt.kerr.guided import smooth_hill_gradient
    m=network()
    cfg=Law(group="anneal_100_off_shape_hill",spread="narrow",
            quantile_width=.024,pin=3,steps=7,safeguard=.25)
    ref=[.27]*50
    ref[31]=.005
    p,target,_=controlled(m,ref,[.16]*50,cfg)
    assert target.tolist()==ref
    x=torch.randn(3,64,dtype=torch.float64)*.02
    params=[torch.randn(3,32,dtype=x.dtype) for _ in range(4)]
    params.append(torch.randn(3,7,32,dtype=x.dtype))
    slot=p.active.index(17)
    expected=p.evaluate(x,*params)
    coarse,approx=p.linearize(2,x,*params)
    fine,exact=p.linearize(3,x,*params)
    torch.testing.assert_close(coarse,expected,atol=0,rtol=0)
    torch.testing.assert_close(fine,expected,atol=0,rtol=0)
    actual=torch.autograd.functional.jacobian(lambda u:p.evaluate(u,*params).sum(0),x)
    torch.testing.assert_close(exact,actual.transpose(0,1),atol=1.e-9,rtol=1.e-10)
    assert (approx[:,slot]-exact[:,slot]).abs().max()>.01
    other=[i for i in range(len(p.active)) if i!=slot]
    torch.testing.assert_close(approx[:,other],exact[:,other],atol=0,rtol=0)
    h=params[3]
    value=h.new_full((3,1),1.5)
    g=smooth_hill_gradient(h,value,.024)
    assert g.isfinite().all()
    torch.testing.assert_close(g.sum(-1),h.new_zeros(3))
    torch.testing.assert_close(smooth_hill_gradient(-h,value,.024),-g)
    assert smooth_hill_gradient(h*0,value,.024).count_nonzero()==0


@pytest.mark.parametrize("initial",["off","energy"])
def test_annealing_is_causal_and_replayed_on_actual_states(initial):
    m=network()
    cfg=Law(group=f"anneal_100_{initial}_hill_roll",spread="narrow",
            quantile_width=.024,pin=3,steps=7,safeguard=.25)
    ref=[.27]*50
    ref[31]=.005
    p,_,_=controlled(m,ref,[.16]*50,cfg)
    x=video_only(torch.rand(2,11,HEIGHT,WIDTH,3))
    full,probes=rollout(p,x[:,:10],cfg,every=1)
    prefix,_=rollout(p,x[:,:8],cfg,every=0)
    assert torch.equal(prefix["output"],full["output"][:,:8])
    assert torch.equal(prefix["hidden"],full["hidden"][:,:8])
    assert verify(p,full,probes,x)["replay"].max()<2.e-6


def test_log_product_guidance_and_exact_solver_share_the_residual():
    from lrt.kerr.guided import smooth_product_gradient
    from lrt.kerr.servo import statistics
    model=network()
    h=torch.randn(5,32,dtype=torch.float64)
    actual,derivative=statistics(h,None,(16,),True)
    torch.testing.assert_close(smooth_product_gradient(h,actual[16],.001),derivative[16],
                               atol=1.e-10,rtol=1.e-10)
    smooth=smooth_product_gradient(h,actual[16],.009)
    assert smooth.norm()<derivative[16].norm()
    torch.testing.assert_close(smooth.sum(-1),h.new_zeros(5))
    cfg=Law(group="softlog_4_off_shape_hill",quantile_width=.024,pin=4,steps=10,safeguard=.25)
    policy,_,_=controlled(model,[.28]*50,[.16]*50,cfg)
    change=torch.randn(3,64,dtype=h.dtype)*.03
    params=[torch.randn(3,32,dtype=h.dtype) for _ in range(4)]
    params.append(torch.randn(3,7,32,dtype=h.dtype))
    e0,j0=policy.linearize(3,change,*params)
    e1,j1=policy.linearize(4,change,*params)
    torch.testing.assert_close(e0,e1,atol=0,rtol=0)
    for k in (16,17):
        idx=policy.active.index(k)
        assert not torch.allclose(j0[:,idx],j1[:,idx])
    grad=torch.autograd.functional.jacobian(lambda x:policy.evaluate(x,*params).sum(0),change)
    torch.testing.assert_close(j1,grad.transpose(0,1),atol=1.e-9,rtol=1.e-10)


def test_bounded_recovery_accepts_no_cross_flight_changes():
    """One impossible row must leave its feasible neighbor bit identical."""
    from lrt.kerr.recovery import with_recovery
    net=network()
    p=Servo(net,[.5]*50,[.1]*50,ServoPlan(group="moments",keep_pose=0.,limit=1.))
    q=with_recovery(p)
    assert q is p
    with pytest.raises(ValueError):
        with_recovery(q)
    raw=torch.randn(1,64)
    raw[:,32:]=0.
    history=torch.randn(1,7,32)
    mixed,first,h=(torch.randn(1,32) for _ in range(3))
    p.goal.zero_()
    back=(raw[:,:32],mixed,first,h,history)
    p.goal.copy_((p.evaluate(raw.double()*0,*(v.double() for v in back))*p.units)[0])
    inp=[v.repeat(2,*([1]*(v.ndim-1))) for v in (raw,history,mixed,first,h)]
    inp[-1][1]+=.11*torch.randn(32)
    p.recovery.original=lambda obs,*unused:obs
    out=p.correction(*inp)
    assert p.recovery.hits==1 and p.recovery.calls==2
    assert torch.equal(out[0],raw[0])
    altered=p.recovery.coordinates(out,inp[0][:,:32].double())
    assert (altered.norm(dim=-1)<=inp[0][:,:32].norm(dim=-1)+1.e-5).all()
    args=tuple(t.double() for t in (inp[0][:,:32],inp[2],inp[3],inp[4],inp[1]))
    before=p.evaluate(altered*0,*args)
    after=p.evaluate(altered,*args)
    assert after[1].abs().max()<before[1].abs().max()
    torch.testing.assert_close(after[0],before[0],rtol=0,atol=0)


def test_recovery_uses_only_present_and_past_and_preserves_reference():
    m=network()
    ref=[.27]*50
    x=video_only(torch.rand(2,11,HEIGHT,WIDTH,3))
    cfg=Law(group="repair:flow_short_shape",steps=4,safeguard=.25)
    c,r,_=controlled(m,ref,[.16]*50,cfg)
    assert r.tolist()==ref
    full,probes=rollout(c,x[:,:10],cfg,every=1)
    prefix,_=rollout(c,x[:,:8],cfg,every=0)
    assert torch.equal(full["hidden"][:,:8],prefix["hidden"])
    assert torch.equal(full["output"][:,:8],prefix["output"])
    assert c.recovery.hits>0
    assert verify(c,full,probes,x)["replay"].max()<2.e-6
