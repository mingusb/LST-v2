"""Calibration screens for predictive quality and regulated measurements."""
from dataclasses import asdict
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from lrt.kerr.assessment import inputs,metrics,summarize
from lrt.kerr.corpus import load_bank
from lrt.kerr.deployment import Law,controlled,rollout,verify
from lrt.kerr.governor import DRIVEN
from lrt.kerr.device_plan import reference_path,readout_root
from lrt.kerr.sensors import PIXELS,video_only
from lrt.kerr.training import load_net,dump
from control_drive import decode,digest
from control_readout import load_adapter


CASES={
    "plain":Law(),
    "heads":Law(spread=True),
    "incoming":Law(arrival=.2),
    "angle":Law(arrival=.2,angular=True),
    "both":Law(spread=True,arrival=.2,angular=True),
}
for g in ("norm","tails","smooth","spectrum","shape","local","rolling","all"):
    CASES[g]=Law(group=g)
    CASES["plus_"+g]=Law(group=g,spread=True,arrival=.2,angular=True)
    CASES["lag_"+g]=Law(group=g,order=7)
    CASES["free_"+g]=Law(group=g,order=7,freedom=.62)
for g in ("size","align","shape","moments"):
    CASES["drive_"+g]=Law(group="drive_"+g,steps=15)
    CASES["plus_drive_"+g]=Law(group="drive_"+g,steps=15,spread=True,arrival=.2,angular=True)


for g in ("norm","spectrum","smooth","shape","local","rolling","all"):
    q=.055 if g in ("shape","all") else 0.
    CASES["pose_"+g]=Law(group=g,protect=12,quantile_width=q,steps=18)
    CASES["rigid_"+g]=Law(group=g,protect=12,pin=6,quantile_width=q,steps=18)
    CASES["pins_"+g]=Law(group=g,pin=6,quantile_width=q,steps=18)
    CASES["head_"+g]=Law(group=g,protect=12,pin=6,quantile_width=q,steps=18,spread=True)
    CASES["max_"+g]=Law(group=g,protect=12,pin=6,quantile_width=q,steps=24,spread=True,arrival=.2,angular=True)


for g in ("variance","size","align","moments","shape","spread","scales","size_moments",
          "size_shape","size_tails","drive_cos","past_cos","directions","norm_shape","norm_power",
          "shape_drive","shape_past","shape_aligned","size_power","size_kurtosis"):
    for mode,leverage,guard,pose in (("two",1.,0.,1.),("light",.3,0.,1.),("freegate",1.,0.,0.),
                                    ("fair",1.,1.,1.)):
        CASES[mode+"_"+g]=Law(group="dual_"+g,leverage=leverage,safeguard=guard,pose=pose,steps=14)
    CASES["two_max_"+g]=Law(group="dual_"+g,steps=18,spread=True,arrival=.2,angular=True)
    for name,k in (("separate",1.),("soft",.30),("close",.1)):
        CASES[name+"_"+g]=Law(group="dual_"+g,steps=15,independent=True,leverage=k)


from lrt.kerr.trajectory import LOCAL
for local in LOCAL:
    for group in (local,"block_"+local):
        for mode,frac in (("traj",.32),("wide",.62),("open",.84)):
            CASES[mode+"_"+group]=Law(group="trajectory_"+group,order=7,spread=True,
                    steps=20,quantile_width=.05,freedom=frac)
            CASES["act_"+mode+"_"+group]=Law(group="trajectory_"+group,order=7,spread=True,
                    steps=20,quantile_width=.05,freedom=frac,angular=True,arrival=.12)


from lrt.kerr.servo import TARGETS
for g in TARGETS:
    for mode,lever,guard,pose in (("fast",1.,0.,1.),("mild",.5,0.,1.),("guard",.65,2.,1.),
                                  ("safe",.75,8.,1.),("lightest",.5,6.,0.),("flex",1.,0.,0.)):
        CASES[mode+"_"+g]=Law(group="servo_"+g,steps=24,leverage=lever,safeguard=guard,pose=pose)
        CASES[mode+"_heads_"+g]=Law(group="servo_"+g,steps=24,leverage=lever,safeguard=guard,
                                    pose=pose,spread=True)


for g in ("past_rolling","shape_past_rolling","moments_rolling","shape_roll",
          "shape_past","shape","moments","past_moments",
          "shape_past_hill","past_moments_hill","shape_hill"):
    # More line searches within the same budget for the size of the command.
    for mode,gain,weight,pose in (("room",1.,0.,1.),("gentle",.75,.18,1.),
                          ("damped",1.,1.5,1.),("easy",.7,.8,0.)):
        CASES[mode+"_"+g]=Law(group="servo_"+g,steps=48,spread=True,leverage=gain,
                                safeguard=weight,pose=pose,radius_limit=1.)


# Let near-singular steps converge before falling back. The cap on
# the actual change to the recurrent drive remains unchanged.
for g in ("past_rolling","shape_past_rolling","moments_rolling","shape_roll",
          "shape_past","shape","moments","past_moments",
          "shape_past_hill","past_moments_hill","shape_hill"):
    for mode,weight in (("patient",0.),("quiet",.12),("still",.48),("firm",1.5)):
        CASES[mode+"_"+g]=Law(group="servo_"+g,steps=144,spread=True,leverage=1.,
                              safeguard=weight,pose=1.,radius_limit=1.)


for g in TARGETS:
    for pace,steps in (("wide",72),("short",96),("fine",144)):
        for label,guard in (("flow",0.),("soft",.25),("smooth",1.5)):
            CASES[label+"_"+pace+"_"+g]=Law(group="flow_"+pace+"_"+g,steps=steps,
                spread=True,safeguard=guard)


for g in ("shape_past","past_moments","moments","shape","past_rolling","shape_past_rolling",
          "moments_rolling","shape_roll","past_moments_hill","shape_past_hill"):
    for shape in ("narrow","broad","reverse"):
        CASES[shape+"_"+g]=Law(group="servo_"+g,steps=56,spread=shape)
        CASES["sheltered_"+shape+"_"+g]=Law(group="flow_short_"+g,steps=96,
                    spread=shape,safeguard=.25)


for g in ("motion","power","moments","iso","moving","both","full"):
    for label,shrink in (("measured",0.),("loose",.004),("brisk",.018),("jump",.055)):
        for block in ("","block_"):
            CASES[label+"_"+block+g]=Law(group="empirical_"+block+g,order=7,spread=True,
                   steps=24,freedom=shrink,quantile_width=.05)


for g in ("motion","power","moments","iso","both","full"):
    for label,shrink in (("loose",.004),("brisk",.018),("jump",.055),("leap",.12)):
        for block in ("","block_"):
            for protect,cap in ((12,.60),(12,.87),(6,.79),(3,.84)):
                tag=f"reserve{protect}x{round(100*cap)}_"
                CASES[tag+label+"_"+block+g]=Law(group="empirical_"+block+g,order=7,
                     spread="narrow",steps=24,freedom=shrink,quantile_width=.05,
                     protect=protect,radius_limit=cap)


for g in ("shape_hill","shape_roll","shape_past_rolling","shape_energy","shape_turn",
          "shape_speed","shape_memory","shape_branch","shape_storage","shape_shell",
          "hill_roll","hill_energy","hill_speed","hill_turn","hill_memory"):
    for primer in ("off","shape","past","size","energy"):
        for label,q in (("early",0.),("local",.07),("widehill",.28)):
            if "hill" not in g and label!="early":
                continue
            CASES[label+"_"+primer+"_"+g]=Law(group="guided_"+primer+"_"+g,steps=128,
                      spread="narrow",safeguard=.25,quantile_width=q)


for g in ("shape_roll","shape_hill","shape_energy","shape_turn","hill_roll","hill_energy",
          "hill_speed","hill_turn","hill_memory","shape_memory"):
    for initial in ("local","steady","energy","paced","full","power"):
        for name,guard,protect in (("fill",.25,1.),("openfill",.25,0.),("fit",.0,1.)):
            CASES[name+"_"+initial+"_"+g]=Law(group="fill_"+initial+"_"+g,steps=128,
                 spread="narrow",safeguard=guard,pose=protect,quantile_width=.07)


for g in ("shape","moments","shape_past","shape_roll","shape_hill","hill_roll","shape_energy","hill_energy"):
    for initial in ("off","full","power"):
        for rank,weight in ((0,1),(0,5),(0,20),(4,0),(8,0),(16,0),(24,0),(8,2)):
            CASES[f"vision{rank}p{weight}_"+initial+"_"+g]=Law(group="vision_"+initial+"_"+g,
                 steps=112,spread="narrow",safeguard=.25,protect=rank,pin=weight,quantile_width=.07)


for g in ("shape_hill","shape_past_hill","hill_roll","hill_energy"):
    for initial in ("off","power","energy","full"):
        for width in (12,24,48,80):
            for gain in (100,140,185):
                tag=f"kernel{width}x{gain}_"
                CASES[tag+initial+"_"+g]=Law(group=f"kernel_{gain}_"+initial+"_"+g,steps=128,
                       spread="narrow",safeguard=.25,quantile_width=width/1000.)


for g in ("shape_hill","shape_past_hill","hill_roll","hill_energy"):
    for initial in ("off","power","energy","full"):
        for width in (12,24,48,80):
            for start in (14,28,48):
                for gain in (100,140):
                    tag=f"anneal{width}x{gain}t{start}_"
                    CASES[tag+initial+"_"+g]=Law(group=f"anneal_{gain}_"+initial+"_"+g,steps=112,
                         spread="narrow",safeguard=.25,pin=start,quantile_width=width/1000.)


for g in ("shape","shape_hill","hill_roll","shape_roll","shape_energy","hill_energy"):
    for initial in ("off","power","energy","full","paced"):
        for width in (16,24,32) if "hill" in g else (24,):
            for start in (14,32):
                for floor in (2,4,9):
                    tag=f"log{floor}x{width}t{start}_"
                    CASES[tag+initial+"_"+g]=Law(group=f"softlog_{floor}_"+initial+"_"+g,
                         steps=112,spread="narrow",safeguard=.25,pin=start,
                         quantile_width=width/1000.)


# A steeper trial Jacobian for row 17 takes a smaller step. The acceptance
# residual is still the actual unsmoothed order statistic and logarithm.
for initial,group in (("energy","hill_roll"),("power","hill_roll"),("off","shape_hill")):
    for width in (16,24,32):
        for gain in (120,140,180):
            for orient,style in (("narrow","level"),("broad","levelb")):
                tag=f"{style}{width}x{gain}_{initial}_{group}"
                CASES[tag]=Law(group=f"margin:softlog_4x{gain}_"+initial+"_"+group,
                       steps=96,spread=orient,safeguard=.25,pin=32,quantile_width=width/1000.)


# Use the same smooth channel product update and seven-state start-up.
# Vary only the extra motion constraint. The two alternatives preserve
# either pose and activation shape, or activation shape alone during fitting.
for suffix in ("energy_roll","energy_motion","turn_roll","speed_energy","spread_roll",
               "ratio_roll","lag_roll","storage_roll","jerk_roll","bend_roll",
               "lag_ratio_roll","slope_roll","speed_roll","lag_spread_roll","ratio_spread_roll",
               "lag_ratio_spread","lag_ratio_spread_roll","ratio_speed_roll","lag_speed_roll",
               "spread_speed_roll","full_speed_roll"):
    for init in ("energy","power"):
        for label,protect in (("joint",1.),("relaxed",0.)):
            target="shape_"+suffix
            CASES[f"{label}_{init}_{suffix}"]=Law(group="margin:softlog_4_"+init+"_"+target,
                steps=96,spread="narrow",safeguard=.25,pin=32,quantile_width=.024,pose=protect)


for init in ("energy","power","local"):
    for target in ("hill_roll","hill_energy","shape_hill","hill_speed"):
        for width in (1,2,3,4):
            for gain in (100,135):
                for end in (20,36):
                    name=f"rank{width}x{gain}t{end}_{init}_{target}"
                    CASES[name]=Law(group=f"margin:rank_{gain}_{init}_{target}",
                        steps=96,spread="narrow",safeguard=.25,pin=end,quantile_width=width)


# Combined motion and channelwise calibration. All nine adjustments are
# named, and these cases are excluded from the original controller ranking.
for code in (18,25,35,45,55,65,85,120,175):
    for fit in ("full","both","spread","moments","iso"):
        for n,room in ((0,.8),(12,.50),(6,.70),(12,.78)):
            for extra,arrival in (("",0.),("angle_",.05)):
                name=f"jointref{code}_{extra}{n}x{round(room*100)}_{fit}"
                CASES[name]=Law(group=f"jointref_{code}_block_{fit}",order=7,steps=36,
                      spread="narrow",angular=bool(arrival),arrival=arrival,freedom=code/1000.,
                      quantile_width=.037,protect=n,radius_limit=room)


for logged,law in list(CASES.items()):
    if logged.startswith("jointref") and logged.endswith("_full"):
        from dataclasses import replace
        CASES[logged.replace("jointref","multi")]=replace(law,group=law.group.replace("jointref","multi"))


# Both variants freeze one scalar replacement before the first packet.
# "match_turn" preserves the measured angle and implies a compatible jerk.
# "match_jerk" preserves the measured jerk and implies a compatible angle.
CASES["match_turn"]=Law(group="match_turn",steps=24,spread=True)
CASES["match_jerk"]=Law(group="match_jerk",steps=24,spread=True)
# Independent seven-row calibration. Retain the original 50-score comparison.
CASES["window_turn"]=Law(group="window_turn",order=7,steps=24,spread=True)
CASES["window_jerk"]=Law(group="window_jerk",order=7,steps=24,spread=True)


def add_recovery_cases():
    from dataclasses import replace
    for name in ("fast_heads_moments","fast_heads_moments_rolling","match_turn","match_jerk"):
        base=CASES[name]
        for mode in ("project","project_more"):
            CASES[mode+"_"+name]=replace(base,group=mode+":"+base.group)
    for name in ("match_turn","match_jerk","fast_heads_moments","sheltered_narrow_shape","soft_short_shape",
                 "fill_energy_shape_roll","log4x24t32_power_shape_roll","log4x24t32_energy_shape_roll",
                 "log4x24t32_off_shape_hill","log4x24t32_energy_hill_roll"):
        base=CASES[name]
        for mode in ("repair","margin"):
            CASES[mode+"_"+name]=replace(base,group=mode+":"+base.group)


add_recovery_cases()


def source(folder,profile,device,weights,*,refit=None):
    pinned=None
    if refit:
        pinned=torch.load(refit,weights_only=True,map_location="cpu").get("calibration_device","cpu")
    path,calibration=reference_path(folder,device,pinned=pinned)
    data=decode(path)
    sig=dict(data["signature"],calibration_sha256=digest(path))
    if sig["device"]!=calibration or sig["precision"]!="highest":
        raise ValueError("Inconsistent controller calibration")
    if (digest(folder/"model.pt")!=sig["final"] or digest(profile)!=sig["profile"]
           or digest(folder/"after_burn.pt")!=sig["after_burn"]):
        raise ValueError("The matched post-burn reference or the deployed weights changed")
    model,cfg=load_net(folder,device,weights)
    path=folder/"lag_profile.json"
    if path.exists():
        lags=decode(path)
        if lags["after_burn"]!=sig["after_burn"] or lags["profile"]!=sig["profile"]:
            raise ValueError("Incompatible empirical lag calibration")
        model.measured_lags=dict(lags,sha256=digest(path))
        model.shapes_location=folder/"shape_targets"
    profile_data=decode(profile)
    return model,cfg,np.asarray(data["burn_point"]),np.asarray(profile_data["scale"]),sig


def packets(bank,kind,n):
    if n>len(bank["frames"]) or n>32:
        raise ValueError("Require at most the first shard of 32 flights")
    part={k:v[:n] for k,v in bank.items()}
    ref=video_only(part["frames"])
    if kind=="free":
        x=torch.cat((ref[:,:10],torch.zeros_like(ref[:,10:21])),1)
    elif kind=="clean":
        x=ref[:,:-1]
    elif kind in ("nav","rgb_gap"):
        x=inputs({k:v[:32] for k,v in bank.items()},kind)[0][:n]
    else:
        raise ValueError(kind)
    return x,part,ref


def deviations(values,point,scale):
    gap=np.abs((np.asarray(values,dtype=np.float64)-point)/scale)
    if not np.isfinite(gap).all():
        raise ValueError("Bad control record")
    gap=gap.reshape(-1,len(point))
    worst=gap.max(0)
    average=gap.mean(0)
    return dict(exact=int(np.sum(worst==0)),tight=int((worst<=1.e-5).sum()),
            near=int((worst<=.1).sum()),n=len(gap),mae=float(gap.mean()),max=float(worst.max()),
            fraction=float((gap<=.1).mean()),per_metric=average.tolist(),worst=worst.tolist())


def simulate(model,point,scale,law,x,part,ref,mode,every):
    policy,goal,motion=controlled(model,point,scale,law)
    prefix=10 if mode=="free" else None
    t0=time.perf_counter()
    entries,probes=rollout(policy,x,law,feedback_after=prefix,every=every)
    wall=time.perf_counter()-t0
    evidence=verify(policy,entries,probes,ref)
    y=entries["output"]
    series=metrics(y,x,part)
    cut=(prefix or 8)-1
    blind=x[:,cut:,PIXELS]==0 if mode!="free" else None
    brief,paths=summarize({k:v[:,cut:] for k,v in series.items()},blind)
    rows=entries["driven"][:,cut-7:].cpu().numpy()
    idx=np.subtract(DRIVEN,1)
    action=entries["correction"][:,cut-7:]
    obs=entries["innovation"][:,cut-7:]
    take=deviations(evidence["values"],goal,scale)
    natural=evidence["values"].copy()
    natural[:,42]=evidence["original_displacement"]
    driven=deviations(rows,goal[idx],scale[idx])
    raw=deviations(evidence["values"],point,scale)
    comparison=dict(config=asdict(law),motion=motion,reference=point.tolist(),
       setpoint=goal.tolist(),scale=scale.tolist(),score=brief,first_target=cut+1,
       forecasts=len(x)*(y.shape[1]-cut),flights=len(x),peak_error=float(evidence["replay"].max()),
       sampled=take,unmodified=raw,original_coupler=deviations(natural,point,scale),
       driven=driven,channels=list(DRIVEN),raw_driven=deviations(rows,point[idx],scale[idx]),
       drive_average=float(action.mean()),drive_max=float(action.max()),
       gate_average=float(entries["gate"][:,cut-7:].mean()),gate_max=float(entries["gate"][:,cut-7:].max()),
       observation_average=float(obs.mean()),observation_max=float(obs.max()),
       outcome_error=float(evidence["outcome_mae"].mean()),duration=wall)
    arrays={**paths,**evidence,"driven":rows,"correction":action.cpu().numpy(),
            "innovation":obs.cpu().numpy(),"gate":entries["gate"][:,cut-7:].cpu().numpy(),
            "hidden":entries["hidden"].cpu().numpy()}
    if "warmup" in entries:
        arrays["warmup"]=entries["warmup"].cpu().numpy()
        comparison["warmup_max"]=float(arrays["warmup"].max())
    return comparison,arrays


def run(a):
    model,cfg,point,scale,identity=source(a.folder,a.profile,a.device,a.checkpoint,refit=a.refit)
    if a.refit:
        if len(a.cases)!=1 or a.checkpoint!="model.pt":
            raise ValueError("Use a refit with its deployed controller only")
        key=a.cases[0]
        identity=load_adapter(model,a.refit,identity,CASES[key],key)
    if a.out is None:
        a.out=Path("results/refitted_path" if a.refit else "results/path")
    root=readout_root(a.out,a.device)/str(cfg.seed)/cfg.variant/a.checkpoint.removesuffix(".pt")
    for scene in a.splits:
        name=a.data/(scene+".npz")
        bank=load_bank(name,a.device)
        file_hash=digest(name)
        for mode in a.modes:
            directory=root/f"{scene}_{mode}_{a.n}_{a.every}"
            directory.mkdir(parents=True,exist_ok=True)
            x,part,ref=packets(bank,mode,a.n)
            for key in a.cases:
                law=CASES[key]
                signature=dict(model=identity,bank=file_hash,device=a.device,scene=scene,mode=mode,
                    n=a.n,every=a.every,law=asdict(law),weights=a.checkpoint)
                log=directory/(key+".json")
                if not a.refresh and log.exists() and (directory/(key+".npz")).exists():
                    stored=decode(log)["identity"]
                    stored["law"]=asdict(Law(**stored["law"]))
                    if stored!=signature:
                        raise ValueError("Different replay at "+str(log))
                    continue
                result,arrays=simulate(model,point,scale,law,x,part,ref,mode,a.every)
                np.savez_compressed(directory/(key+".npz"),**arrays)
                dump(log,dict(identity=signature,**result))
                b,d=result["score"],result["driven"]
                s=result["sampled"]
                print(scene,mode,key,"bearing %.2f rgb %.4f action %.2f MAE18 %.4f d1e5 %d sample1e5 %d sample0.1 %d %.1fs"%(
                    b["angle_deg"],b["rgb_mae"],result["drive_average"],result["raw_driven"]["mae"],
                    d["tight"],s["tight"],s["near"],result["duration"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--out",type=Path)
    p.add_argument("--refit",type=Path)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    p.add_argument("--checkpoint",default="model.pt",choices=["after_burn.pt","model.pt"])
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--every",type=int,default=8)
    p.add_argument("--splits",nargs="+",default=["calibration"])
    p.add_argument("--modes",nargs="+",default=["clean"])
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=["plain","norm","shape","lag_norm","lag_shape"])
    p.add_argument("--refresh",action="store_true")
    args=p.parse_args()
    if args.every<1 or args.n<1:
        p.error("Require positive sample counts")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(args)
