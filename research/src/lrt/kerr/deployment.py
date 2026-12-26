"""Composable closed-loop interventions and independent observation audits."""
import copy
from dataclasses import dataclass
import math
import numpy as np
import torch

from ..criticality import CriticalityEngine
from ..monitor import Snapshot,score_snapshot
from .arrival import settlement,with_arrival,AngularSettling
from .governor import Governor,Settings,signals,DRIVEN
from .dual import DualDrive,DualPlan
from .isometric import ShapeController,ShapePlan,SUBSETS,burn_radius
from .levelset import LevelSet,Projection
from .specialization import specialize
from .pose_history import read_pose
from .trajectory import Trajectory
from .servo import Servo,ServoPlan,FlowServo
from .sensors import SMALL,POSE,WIDTH,HEIGHT,video_only
from .stationarity import MOTION,stationary_reference,from_lags


@dataclass(frozen=True)
class Law:
    group: str="off"
    order: int=0
    steps: int=12
    spread: bool | str=False
    arrival: float=0.
    angular: bool=False
    freedom: float=.32
    radius_limit: float=1.
    protect: int=0
    pin: int=0
    quantile_width: float=0.
    leverage: float=1.
    safeguard: float=0.
    pose: float=1.
    independent: bool=False


def controlled(model,point,scales,law):
    """Build a genuine alternate forward law without touching the reference model."""
    if model.training or not model.sealed:
        raise ValueError("Require the post-burn closed RGB model in evaluation mode")
    if law.group.startswith(("project:","project_more:")):
        from dataclasses import replace
        from .alignment import with_alignment
        mode,group=law.group.split(":",1)
        policy,ref,motion=controlled(model,point,scales,replace(law,group=group))
        ceiling=1.5 if mode=="project_more" else 1.
        return with_alignment(policy,ceiling=ceiling),ref,motion
    if law.group.startswith(("repair:","margin:")):
        from dataclasses import replace
        from .recovery import with_recovery
        base=replace(law,group=law.group.split(":",1)[1])
        policy,ref,motion=controlled(model,point,scales,base)
        ceiling=1.5 if law.group.startswith("margin:") else 1.
        return with_recovery(policy,ceiling=ceiling),ref,motion
    net=copy.deepcopy(model).requires_grad_(False)
    if law.spread:
        prior={True:0.,"narrow":.025,"broad":.10,"reverse":-.10}[law.spread]
        specialize(net,point[31],orientation=prior)
    if law.angular:
        if not (0.<law.arrival<=1.):
            raise ValueError("A bounded outcome update must contribute to subsequent predictions")
        with_arrival(net,point)
    reference=np.array(point,dtype=float,copy=True)
    motion=None
    if law.group=="off":
        policy=Governor(net,point,scales,Settings(steps=0))
    elif law.group.startswith("rank_"):
        from .rank_flow import RankFlow
        _,gain,initial,targets=law.group.split("_",3)
        spec=ServoPlan(group=targets,steps=law.steps,limit=law.radius_limit,
                       keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        policy=RankFlow(net,point,scales,spec,initial=initial,width=law.quantile_width,
                        end=law.pin,damping=int(gain)/100.)
    elif law.group.startswith(("kernel_","anneal_","softlog_")):
        from .guided import GuidedFlow,FillFlow
        _,gain,initial,targets=law.group.split("_",3)
        spec=ServoPlan(group=targets,steps=law.steps,limit=law.radius_limit,
                       keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        if initial=="off":
            policy=GuidedFlow(net,point,scales,spec,pace="short",span=law.quantile_width)
        else:
            policy=FillFlow(net,point,scales,spec,span=law.quantile_width,kind=initial)
        if law.group.startswith("softlog_"):
            floor,_,damping=gain.partition("x")
            policy.log_floor=int(floor)/1000.
            policy.kernel_gain=int(damping)/100. if damping else 1.
            if policy.kernel_gain<=0. or policy.log_floor<=0.:
                raise ValueError("Expected positive search direction scales")
        else:
            policy.kernel_gain=int(gain)/100.
        if law.group.startswith(("anneal_","softlog_")):
            policy.sharpen_at=law.pin
    elif law.group.startswith("vision_"):
        from .task_axes import protect_axes
        from .guided import GuidedFlow,FillFlow
        _,initial,targets=law.group.split("_",2)
        spec=ServoPlan(group=targets,steps=law.steps,limit=law.radius_limit,
                       keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        if initial=="off":
            policy=GuidedFlow(net,point,scales,spec,pace="short",span=law.quantile_width)
        else:
            policy=FillFlow(net,point,scales,spec,span=law.quantile_width,kind=initial)
        protect_axes(policy,law.protect,law.pin)
    elif law.group.startswith("fill_"):
        from .guided import FillFlow
        _,kind,targets=law.group.split("_",2)
        spec=ServoPlan(group=targets,steps=law.steps,limit=law.radius_limit,
             keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        policy=FillFlow(net,point,scales,spec,span=law.quantile_width,kind=kind)
    elif law.group.startswith("guided_"):
        from .guided import GuidedFlow
        _,primer,targets=law.group.split("_",2)
        spec=ServoPlan(group=targets,steps=law.steps,limit=law.radius_limit,
             keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        prep={"off":None,"shape":"shape","past":"shape_past","size":"size_shape",
              "energy":"shape_energy"}[primer]
        policy=GuidedFlow(net,point,scales,spec,pace="short",primer=prep,span=law.quantile_width)
    elif law.group.startswith("flow_"):
        _,pace,targets=law.group.split("_",2)
        spec=ServoPlan(group=targets,steps=law.steps,limit=law.radius_limit,
             keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        policy=FlowServo(net,point,scales,spec,pace=pace)
    elif law.group in ("window_turn","window_jerk"):
        from .repeatable import window_plan
        if (getattr(net,"objective_set","all50")!="all50" or law.order!=7
                or net.d_model!=96):
            raise ValueError("Window trials require the full 96-channel, seven-lag protocol")
        change=30 if law.group=="window_turn" else 47
        fresh,motion=window_plan(point,scales,change=change,width=net.d_model)
        reference=np.asarray(fresh,dtype=float)
        # Build the lag geometry from the first exposure. Score the whole
        # first window, without an unreported convergence period.
        policy=Trajectory(net,motion,reference,scales,"block_power",steps=law.steps,
                          width=law.quantile_width,protect=law.protect,fraction=law.radius_limit)
        policy.minimum_history=0
        policy.refine_camera=True
        motion.update(first_action=1,first_score=8,project_camera=True)
    elif law.group in ("match_turn","match_jerk"):
        from .repeatable import proposed
        if getattr(net,"objective_set","all50")!="all50":
            raise ValueError("This motion experiment uses the original 50-row training protocol")
        change=30 if law.group=="match_turn" else 47
        fresh,motion=proposed(point,scales,change=change,width=net.d_model)
        reference=np.asarray(fresh,dtype=float)
        group="energy_turn" if change==30 else "energy_jerk"
        spec=ServoPlan(group=group,steps=law.steps,limit=law.radius_limit,
                       keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        policy=Servo(net,reference,scales,spec)
        # At target 8 the preceding displacement must already be regulated.
        # One earlier action supplies it. Keep that action in the archive.
        policy.minimum_history=6
        motion.update(first_action=7,first_score=8,active=list(policy.active))
    elif law.group.startswith("servo_"):
        spec=ServoPlan(group=law.group.removeprefix("servo_"),steps=law.steps,limit=law.radius_limit,
                       keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard)
        policy=Servo(net,point,scales,spec)
    elif law.group.startswith("dual_"):
        spec=DualPlan(group=law.group.removeprefix("dual_"),steps=law.steps,limit=law.radius_limit,
                      keep_pose=law.pose,leverage=law.leverage,safeguard=law.safeguard,
                      independent=law.independent)
        policy=DualDrive(net,point,scales,spec)
    elif law.group.startswith("drive_"):
        projection=Projection(group=law.group.removeprefix("drive_"),steps=law.steps,limit=law.radius_limit)
        policy=LevelSet(net,point,scales,projection)
    elif law.group.startswith(("jointref_","multi_")):
        from hashlib import sha256
        import json
        _,label,mode=law.group.split("_",2)
        if law.order!=7 or law.freedom!=int(label)/1000.:
            raise ValueError("Expected the frozen seven-lag profile for this amount of shrinkage")
        file=model.shapes_location/(label+".json")
        blob=file.read_bytes()
        cfg=json.loads(blob)
        identity=cfg["spec"]
        if (identity["lags"]!=model.measured_lags["sha256"] or identity["rows"]!=[10,48]
            or identity["law"]["freedom"]!=law.freedom or not np.array_equal(identity["scale"],scales)
            or not np.array_equal(identity["reference"],point)
            or cfg["digest"]!=sha256(file.with_suffix(".npz").read_bytes()).hexdigest()):
            raise ValueError("Inconsistent calibration files")
        motion=from_lags(point,scales,model.measured_lags["lags"],width=net.d_model,shrink=law.freedom)
        reference[np.subtract(MOTION,1)]=motion["values"]
        reference[[9,47]]=cfg["values"]
        if not np.array_equal(reference,cfg["requested"]):
            raise ValueError("Expected the original target everywhere else")
        motion.update(profile=identity["lags"],channel_file=sha256(blob).hexdigest(),
                  channel_rows=identity["rows"],channel_shift=cfg["shift"])
        from .continuation import Continuation
        controller=Continuation if law.group.startswith("multi_") else Trajectory
        policy=controller(net,motion,reference,scales,mode,steps=law.steps,width=law.quantile_width,
                          protect=law.protect,fraction=law.radius_limit)
    elif law.group.startswith("empirical_"):
        if law.order!=7 or not hasattr(model,"measured_lags"):
            raise ValueError("Freeze the calibration lag profile for this checkpoint first")
        motion=from_lags(point,scales,model.measured_lags["lags"],width=net.d_model,shrink=law.freedom)
        motion["profile"]=model.measured_lags["sha256"]
        reference[np.subtract(MOTION,1)]=motion["values"]
        policy=Trajectory(net,motion,point,scales,law.group.removeprefix("empirical_"),
                          steps=law.steps,width=law.quantile_width,protect=law.protect,
                          fraction=law.radius_limit)
    elif law.group.startswith("trajectory_"):
        if law.order!=7:
            raise ValueError("The compatible motion controller requires all seven lags")
        motion=stationary_reference(point,scales,width=net.d_model,freedom=law.freedom)
        reference[np.subtract(MOTION,1)]=motion["values"]
        policy=Trajectory(net,motion,point,scales,law.group.removeprefix("trajectory_"),
                          steps=law.steps,width=law.quantile_width)
    elif law.group in SUBSETS:
        spec=ShapePlan(group=law.group,steps=law.steps,order=law.order,keep_mean=law.order==0,
                       protect=law.protect,pin=law.pin,quantile_width=law.quantile_width)
        d=net.d_model
        motion=stationary_reference(point,scales,width=d,freedom=law.freedom) if law.order else dict(
                width=d,lags=[1.],radius=burn_radius(point,d))
        policy=ShapeController(net,motion,point,scales,spec)
        # Targets are declared before any trajectory. Unmodified reference
        # distances must be reported as well as any motion-adjusted values.
        if law.order==7:
            reference[np.subtract(MOTION,1)]=motion["values"]
        elif law.order:
            raise ValueError("Use full lag geometry or variance alone in this comparison")
    else:
        raise ValueError(law.group)
    return policy,reference,motion


@torch.no_grad()
def rollout(policy,x,law,*,feedback_after=None,every=1,all_members=False):
    """Run left to right. No expected future or flight labels enter."""
    if x.ndim!=3 or x.size(1)<8:
        raise ValueError("Require eight states")
    n=len(x)
    model=policy.model
    state=policy.initial(n)
    forecast=[]
    probes=[[] for _ in range(n if all_members else 1)]
    intervene=[]
    warmup=[]
    incoming=[]
    auxiliary=[]
    drives=[]
    hidden=[]
    for t in range(x.size(1)):
        observed=feedback_after is None or t<feedback_after
        if observed:
            packet=x[:,t:t+1]
        else:
            packet=video_only(forecast[-1][...,SMALL:].reshape(n,1,HEIGHT,WIDTH,3))
        arrival=None
        if t and law.arrival:
            arrival=settlement(model,packet,state.trunk.z_prev_s,forecast[-1],law.arrival,observed=observed)
        record=bool(every and t>=7 and ((t-7)%every==0 or t==x.size(1)-1)
                    and (not feedback_after or t+1>=feedback_after))
        y,new,info=policy.step(packet,state,record,arrival=arrival)
        y=read_pose(policy,y,state,info,t)
        forecast.append(y)
        if record:
            for member,stream in enumerate(probes):
                seq=[*state.history[member],info["h_src"][member,0]]
                stream.append(Snapshot.capture(t+1,state.trunk,packet,y,info,seq,
                             state.previous_input[member,0],member=member))
        hidden.append(info["h_src"][:,0])
        if t<7 and getattr(policy,"minimum_history",7)<=t:
            warmup.append(info["intervention"])
        if t>=7:
            intervention=info["intervention"]
            incoming.append(torch.zeros_like(intervention) if arrival is None else
                arrival[:,0].norm(dim=-1)/info["original_drive"][:,0].norm(dim=-1).clamp_min(1.e-8))
            auxiliary.append(info.get("gate_action",torch.zeros_like(intervention)))
            intervene.append(intervention)
            drives.append(signals(state.history,info["h_src"][:,0],info["h_bu"][:,0],
                                    info["h_dest"][:,0],info["h_in"][:,0]))
        state=new
    stack=lambda a:torch.stack(a,dim=1)
    entries=dict(output=torch.cat(forecast,1),correction=stack(intervene),gate=stack(auxiliary),
         innovation=stack(incoming),driven=stack(drives),hidden=stack(hidden))
    if warmup:
        entries["warmup"]=stack(warmup)
    if not all(v.isfinite().all() for v in entries.values()):
        raise ArithmeticError("Nonfinite control record")
    return entries,probes if all_members else probes[0]


@torch.no_grad()
def verify(policy,entries,probes,truth):
    """Recompute every sampled row from the true recurrence after prediction."""
    net=policy.model
    engine=CriticalityEngine(net.d_model,aligned=True)
    counter=net.generec_coupler
    if isinstance(counter,AngularSettling):
        counter=counter.original
    results=[]
    natural=[]
    discrepancy=[]
    thumbnail=[]
    for s in probes:
        outcome=truth[:1,s.step:s.step+1]
        actual,_,err=score_snapshot(net,engine,s,outcome)
        torch.testing.assert_close(actual[np.subtract(DRIVEN,1).tolist()],
              entries["driven"][0,s.step-8],rtol=2.e-4,atol=2.e-5)
        results.append(actual)
        discrepancy.append(err)
        h=s.history[-1].reshape(1,1,-1)
        delta=net.outcome_error(outcome,s.prediction)
        old=counter.clamp_plus_source(h,delta)
        natural.append((old-h).norm()/torch.sqrt(h.square().sum()+engine.eps))
        thumbnail.append(delta[...,POSE:].abs().mean())
    out=dict(frames=torch.tensor([s.step for s in probes]),
             values=torch.stack(results),replay=torch.stack(discrepancy),
             original_displacement=torch.stack(natural),outcome_mae=torch.stack(thumbnail))
    if out["replay"].max()>.002 or not all(t.isfinite().all() for t in out.values()):
        raise ArithmeticError("Replay failure")
    if not isinstance(net.generec_coupler,AngularSettling):
        torch.testing.assert_close(out["values"][:,42],out["original_displacement"],atol=1.e-7,rtol=1.e-6)
    return {k:v.detach().cpu().numpy() for k,v in out.items()}
