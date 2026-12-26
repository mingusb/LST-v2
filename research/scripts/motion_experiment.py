"""Test causal lag-geometry interventions against an unchanged LRT checkpoint."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from control_drive import digest,decode,operate
from lrt.kerr.governor import DRIVEN,Governor,GramMotion,Settings
from lrt.kerr.training import load_net,dump
from lrt.kerr.assessment import metrics,summarize,inputs
from lrt.kerr.corpus import load_bank
from lrt.kerr.sensors import video_only,PIXELS
from lrt.criticality import CriticalityEngine
from lrt.monitor import score_snapshot


@torch.no_grad()
def compare(model,order,ref,profile,x,bank,mode,every,dest):
    start=time.perf_counter()
    if order==-1:
        law=Governor(model,profile["center"],profile["scale"],Settings(steps=0))
    else:
        law=GramMotion(model,ref,order)
    prediction,action,values,probes=operate(law,x,free=mode=="free",collect=every)
    # Index from the first forecast based on all eight states. Report free
    # predictions from the tenth real observation through the twelfth output.
    first=9 if mode=="free" else 7
    frames=video_only(bank["frames"])
    scores=metrics(prediction,x,bank)
    task={k:float(scores[k][:,first:].mean()) for k in ("rgb_mae","angle_deg","radius_pct")}
    engine=CriticalityEngine(model.d_model,aligned=True)
    rows=[]
    error=0.
    for s in probes:
        vals,_,err=score_snapshot(model,engine,s,frames[:1,s.step:s.step+1])
        error=max(error,float(err))
        torch.testing.assert_close(vals[[i-1 for i in DRIVEN]],values[0,s.step-8],rtol=1.e-4,atol=2.e-5)
        rows.append(vals.cpu().numpy())
    if error>.0004:
        raise ArithmeticError("Replayed hidden state mismatch")
    z=values[:,first-7:].cpu().double().numpy()
    shape=z[:,:,[DRIVEN.index(j) for j in ref["rows"]]]
    deviation=np.abs(shape-ref["values"])
    pilot=np.asarray(profile["center"])[np.subtract(DRIVEN,1)]
    scale=np.asarray(profile["scale"])[np.subtract(DRIVEN,1)]
    spread=(z.std(axis=(0,1))/scale)
    dist=np.abs(z-pilot)/scale
    case=dict(task=task,action=float(action.mean()),max_action=float(action.max()),order=order,
        steps=shape.shape[1],flights=shape.shape[0],duration=time.perf_counter()-start,
        maximum_deviation=deviation.max(axis=(0,1)).tolist(),average_deviation=deviation.mean(axis=(0,1)).tolist(),
        mean_dispersion=spread.mean(),by_measure_dispersion=spread.tolist(),rows=list(DRIVEN),
        within_1e_minus_5=int((dist.max(axis=(0,1))<.00001).sum()),mae18=float(dist.mean()),
        independent_metrics=len(rows),replay_max=error)
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest,metrics=z,action=action.cpu().numpy(),raw=np.asarray(rows),
                       times=np.array([s.step for s in probes]),**{k:v.cpu().numpy() for k,v in scores.items()})
    return case


def run(a):
    profile=decode(a.profile)
    frozen=decode(a.motion)
    if digest(a.profile)!=frozen["profile"]:
        raise ValueError("Inconsistent pilot")
    model,cfg=load_net(a.model,a.device,a.checkpoint)
    model.requires_grad_(False)
    ref=frozen["candidate"]
    site=a.out/str(cfg.seed)/cfg.variant/a.checkpoint.split(".")[0]
    for scene in a.splits:
        data=a.data/(scene+".npz")
        full=load_bank(data,a.device)
        if len(full["frames"])<a.n:
            raise ValueError("Too few flights")
        bank={k:v[:a.n] for k,v in full.items()}
        for mode in a.modes:
            report=dict(checkpoint=digest(a.model/a.checkpoint),motion=digest(a.motion),bank=digest(data),
                        seed=cfg.seed,scene=scene,mode=mode,device=a.device,every=a.every,n=a.n,
                        variant=cfg.variant,results={})
            dest=site/f"{scene}_{mode}_{a.n}"
            log=dest/"scores.json"
            if log.exists() and not a.refresh:
                stored=decode(log)
                if {**stored,"results":{}}!=report:
                    raise ValueError("Stale intervention")
                report=stored
            x=video_only(bank["frames"][:,:-1])
            if mode=="free":
                x=torch.cat((x[:,:10],torch.zeros_like(x[:,10:21])),1)
            if mode=="nav":
                x=inputs({k:v[:32] for k,v in full.items()},"nav")[0][:a.n]
            for k in a.orders:
                path=dest/(str(k)+".npz")
                if path.exists() and str(k) in report["results"] and not a.refresh:
                    continue
                d=compare(model,k,ref,profile,x,bank,mode,a.every,path)
                report["results"][str(k)]=d
                dump(log,report)
                print(scene,mode,k,"err",np.array(d["maximum_deviation"]).round(6),"action %.3f RGB %.4f bearing %.2f radius %.2f"%(
                    d["action"],d["task"]["rgb_mae"],d["task"]["angle_deg"],d["task"]["radius_pct"]),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model",type=Path,default=Path("results/video/p1/101/closed_lagged"))
    a.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    a.add_argument("--data",type=Path,default=Path("data/kerr"))
    a.add_argument("--motion",type=Path,default=Path("results/motion_point.json"))
    a.add_argument("--out",type=Path,default=Path("results/gram"))
    a.add_argument("--checkpoint",default="model.pt",choices=["model.pt","after_burn.pt"])
    a.add_argument("--splits",nargs="+",default=["calibration"])
    a.add_argument("--modes",nargs="+",default=["clean"],choices=["nav","free","clean"])
    a.add_argument("--orders",type=int,nargs="+",default=[-1,0,1,2,7])
    a.add_argument("--n",type=int,default=8)
    a.add_argument("--every",type=int,default=8)
    a.add_argument("--refresh",action="store_true")
    a.add_argument("--device",default="cpu")
    args=a.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(args)
