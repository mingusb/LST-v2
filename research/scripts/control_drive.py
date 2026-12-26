"""Can a visual input controller keep a fixed point as the flight changes?"""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from lrt.criticality import CriticalityEngine
from lrt.monitor import Snapshot,score_snapshot
from lrt.kerr.assessment import inputs,metrics,summarize
from lrt.kerr.corpus import load_bank
from lrt.kerr.governor import Governor,Settings,signals,DRIVEN
from lrt.kerr.levelset import LevelSet,Projection,GROUPS
from lrt.kerr.sensors import PIXELS,SMALL,video_only,WIDTH,HEIGHT
from lrt.kerr.training import load_net,dump


REGIMES={
    "bypass":Settings(steps=0),
    "light":Settings(.65,.14,3),
    "ordinary":Settings(),
    "preserve":Settings(.20,.22,5,keep_pose=5.),
    "guided":Settings(.06,.30,7,keep_pose=8.),
    "tight":Settings(.065,.26,7,keep_pose=24.),
    "tight_large":Settings(.018,.42,10,keep_pose=24.),
    "strong":Settings(.015,.40,8),
    "unrestricted":Settings(.005,.90,12),
    **{key:Projection(group=key) for key in GROUPS},
    **{key+"_open":Projection(group=key,keep_pose=0.) for key in GROUPS},
    **{key+"_deep":Projection(group=key,steps=14,limit=.9) for key in GROUPS},
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decode(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def operate(device,x,*,free=False,collect=0):
    """Only the current exposure and previous state enter step()."""
    state=device.initial(len(x))
    pred=[]
    drive=[]
    trail=[]
    probes=[]
    for t in range(x.size(1)):
        if free and t>=10:
            packet=video_only(pred[-1][...,SMALL:].reshape(len(x),1,HEIGHT,WIDTH,3))
        else:
            packet=x[:,t:t+1]
        sample=bool(collect and t>=7 and ((t-7)%collect==0 or t==x.size(1)-1))
        y,following,info=device.step(packet,state,sample)
        if t>=7:
            drive.append(info["intervention"])
            trail.append(signals(state.history,info["h_src"][:,0],info["h_bu"][:,0],
                          info["h_dest"][:,0],info["h_in"][:,0]))
        if sample:
            seq=[*state.history[0],info["h_src"][0,0]]
            probes.append(Snapshot.capture(t+1,state.trunk,packet,y,info,seq,state.previous_input[0,0]))
        pred.append(y)
        state=following
    return torch.cat(pred,1),torch.stack(drive,1),torch.stack(trail,1),probes


def exercise(gov,x,truth,bank,mode,path,every):
    start=time.perf_counter()
    y,drive,raw,probes=operate(gov,x,free=mode=="free",collect=every)
    engine=CriticalityEngine(gov.model.d_model,aligned=True)
    all_rows=[]
    replay=0.
    for site in probes:
        z,_,err=score_snapshot(gov.model,engine,site,truth[:1,site.step:site.step+1])
        replay=max(replay,float(err))
        if replay>5.e-4:
            raise ArithmeticError("Replay discrepancy")
        torch.testing.assert_close(z[[i-1 for i in DRIVEN]],raw[0,site.step-8],atol=1.e-5,rtol=1.e-4)
        all_rows.append(z.detach().cpu().numpy())
    series=metrics(y,x,bank)
    gaps=x[...,PIXELS]==0
    avg,task=summarize(series,None if mode=="free" else gaps)
    cutoff=9 if mode=="free" else 7
    filtered,_=summarize({k:v[:,cutoff:] for k,v in series.items()},
                          None if mode=="free" else gaps[:,cutoff:])
    shift=(raw-gov.point)/gov.scale
    absval=shift.abs()
    if not torch.isfinite(absval).all() or not torch.isfinite(y).all() or drive.max()>gov.settings.limit+.00001:
        raise ArithmeticError("Nonfinite predictions, diagnostics or action above budget")
    values=dict(task=avg,after_warmup=filtered,first_target=cutoff+1,
        controlled=list(getattr(gov,"active",DRIVEN)),measurements=list(DRIVEN),settings=asdict(gov.settings),
        flights=len(x),targets=y.shape[1],point_samples=shift.shape[1]*len(x),
        scaled=float(absval.mean()),rms=float(shift.square().mean().sqrt()),
        p95=float(torch.quantile(absval,.95)),p99=float(torch.quantile(absval,.99)),
        worst=float(absval.max()),share_01=float((absval<.1).float().mean()),
        per_metric=absval.mean((0,1)).tolist(),maxima=absval.amax((0,1)).tolist(),
        drive=float(drive.mean()),peak=float(drive.max()),replay=replay,
        time=time.perf_counter()-start)
    np.savez_compressed(path,**task,values=raw.cpu().numpy(),action=drive.cpu().numpy(),
        steps=np.array([p.step for p in probes]),sampled=np.asarray(all_rows),
        point=gov.point.cpu().numpy(),scale=gov.scale.cpu().numpy())
    return values


def run(a):
    model,cfg=load_net(a.folder,a.device,a.checkpoint)
    if not model.sealed:
        raise ValueError("Use a frozen closed-loop deployment for the controller comparison")
    r=decode(a.folder/"retention_dev/report.json")
    if (digest(a.folder/"model.pt")!=r["signature"]["final"] or
          digest(a.folder/"after_burn.pt")!=r["signature"]["after_burn"] or
          digest(a.profile)!=r["signature"]["profile"]):
        raise ValueError("Calibration provenance changed")
    profile=decode(a.profile)
    model.requires_grad_(False)
    if a.specialize:
        from lrt.kerr.specialization import specialize
        specialize(model,r["burn_point"][31])
    root=a.output/str(cfg.seed)/cfg.variant/a.checkpoint.removesuffix(".pt")
    if a.specialize:
        root=root/"specialization"
    for split in a.splits:
        full=load_bank(a.data/(split+".npz"),a.device)
        if len(full["frames"])<a.n:
            raise ValueError("Not enough flights")
        bank={k:v[:a.n] for k,v in full.items()}
        ref=video_only(bank["frames"])
        for mode in a.modes:
            if mode=="clean":
                x=ref[:,:-1]
            elif mode=="free":
                x=torch.cat((ref[:,:10],torch.zeros_like(ref[:,10:21])),1)
            else:
                x,_=inputs({k:v[:32] for k,v in full.items()},mode)
                x=x[:a.n]
            dest=root/f"{split}_{mode}_{a.n}"
            dest.mkdir(parents=True,exist_ok=True)
            log=dest/"scores.json"
            signature=dict(model=digest(a.folder/a.checkpoint),audit=digest(a.folder/"retention_dev/report.json"),
                bank=digest(a.data/(split+".npz")),profile=r["signature"]["profile"],
                device=a.device,variant=cfg.variant,seed=cfg.seed,split=split,n=a.n,mode=mode,interval=a.every)
            if a.specialize:
                signature["attention_js"]=r["burn_point"][31]
            report=dict(signature=signature,results={})
            if log.exists() and not a.refresh:
                report=decode(log)
                if report["signature"]!=signature:
                    raise ValueError("Stale measurements")
            for key in a.regimes:
                save=dest/(key+".npz")
                if key in report["results"] and save.exists() and not a.refresh:
                    if report["results"][key]["settings"]!=asdict(REGIMES[key]):
                        raise ValueError("Different intervention settings")
                    continue
                policy=LevelSet if isinstance(REGIMES[key],Projection) else Governor
                g=policy(model,r["burn_point"],profile["scale"],REGIMES[key])
                res=exercise(g,x,ref,bank,mode,save,a.every)
                report["results"][key]=res
                dump(log,report)
                print(cfg.variant,split,mode,key,"%.1fs drive %.3f MAE18 %.3f p95 %.3f share10 %.3f"%(
                     res["time"],res["drive"],res["scaled"],res["p95"],res["share_01"]),
                     "RGB %.4f angle %.2f radius %.2f"%(res["task"]["rgb_mae"],res["task"]["angle_deg"],
                     res["task"]["radius_pct"]),"post angle %.2f"%res["after_warmup"]["angle_deg"],
                     "max",[(k,"%.2e"%res["maxima"][DRIVEN.index(k)]) for k in res["controlled"]]
                     if isinstance(g,LevelSet) else "",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_lagged"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--checkpoint",choices=["after_burn.pt","model.pt"],default="model.pt")
    p.add_argument("--output",type=Path,default=Path("results/control"))
    p.add_argument("--regimes",nargs="+",choices=list(REGIMES),default=list(REGIMES))
    p.add_argument("--splits",nargs="+",default=["calibration"])
    p.add_argument("--modes",nargs="+",default=["clean"],choices=["clean","nav","free","rgb_gap"])
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--specialize",action="store_true")
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--every",type=int,default=8)
    args=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    run(args)
