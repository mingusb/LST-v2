"""Fit the residual pose MLP or a causal history extension. Keep RGB frozen."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audit_controller import member_probes,sha
from control_drive import digest
from control_path import CASES,source
from control_readout import validate_feature,load_adapter
from controlled_states import TRAIN,SETUP
from lrt.kerr.deployment import controlled,rollout
from lrt.kerr.device_plan import readout_root
from lrt.kerr.probes import fixed_clips
from lrt.kerr.pose_history import attach,LAGS,offline
from lrt.kerr.sensors import POSE,SMALL
from lrt.kerr.training import dump


@torch.no_grad()
def features(a,root,net,law,identity):
    h=[]
    pose=[]
    samples=[]
    importance=[]
    if len(set(a.sets))!=len(a.sets):
        raise ValueError("No duplicate training paths")
    for spec in a.sets:
        split,n,mode=spec.split(":")
        if split not in TRAIN:
            raise ValueError("Training flights only")
        n=int(n)
        first=0
        folder=root/"states"/spec.replace(":","_")
        original=digest(a.data/(split+".npz"))
        while first<n:
            chunk=folder/f"{first:04d}.pt"
            item=torch.load(chunk,weights_only=True,map_location="cpu")
            index=item["signature"]
            stop=index["stop"]
            validate_feature(index,identity,law,a.case,split,n,mode,original,first,stop)
            if not first<stop<=n or item["h"].shape[:2]!=item["pose"].shape[:2] or len(item["h"])!=stop-first:
                raise ValueError("Bad fitting shard")
            samples.append(dict(index,state_digest=digest(chunk)))
            # The free-running bank begins two samples later. Omit its
            # unavailable lags from supervision rather than fabricating them.
            start=max(LAGS) if mode=="free" and a.history else 0
            hidden=item["h"]
            if hidden.ndim!=3 or hidden.size(-1)!=net.d_model or hidden.size(1)<=start:
                raise ValueError("Unexpected trajectory shape")
            if a.history:
                hidden=offline(net.ln_f(hidden.to(a.device)))
            x=hidden[:,start:].flatten(0,1)
            y=item["pose"][:,start:].flatten(0,1)
            if y.size(-1)!=POSE or not (x.isfinite().all() and y.isfinite().all()):
                raise ValueError("Invalid training vectors")
            h.append(x)
            pose.append(y)
            w={"train":1.,"whirl_train":1.5,"dense_train":1.,"polar_train":1.}[split]
            if mode=="free":
                w*=2.
            if a.balance=="navigation":
                # Dense movies have many correlated frames per flight. Limit
                # their influence, keeping all seven acquisition conditions.
                w={"train":1.,"whirl_train":.36,"dense_train":.34,"polar_train":.15}[split]
                w*={"nav":1.95,"clean":1.,"free":3.25,"rgb_gap":1.25}[mode]
            importance.append(torch.full((len(x),),w))
            first=stop
    z=torch.cat(h).to(a.device)
    if not a.history:
        z=net.ln_f(z)
    base=net.unembed(z[:,:net.d_model])[...,:POSE].contiguous()
    labels=torch.cat(pose).to(a.device)
    return z,base,labels,torch.cat(importance),samples


@torch.no_grad()
def probe(policy,law,clips):
    data,shots=rollout(policy,clips[:,:-1],law,every=1,all_members=True)
    measured=member_probes(policy,data,shots,clips)
    out=data["output"]
    return dict(rgb=sha(out[...,SMALL:]),hidden=sha(data["hidden"]),thumb=sha(out[...,POSE:SMALL]),
              pose=sha(out[...,:POSE]),replay=float(measured["replay"].max()),
              values=measured["values"][:,0].tolist())


def unchanged(first,current):
    for key in ("values","hidden","thumb","rgb"):
        if first[key]!=current[key]:
            raise ArithmeticError("Pose refitting altered "+key)
    if current["pose"]==first["pose"]:
        raise ArithmeticError("No change in pose readout")


def error(pred,y,weight,coefficient):
    state=F.smooth_l1_loss(pred,y,reduction="none",beta=.22)
    cosine=F.cosine_similarity(pred[:,2:4],y[:,2:4],dim=-1)
    return (weight*state).mean()+coefficient*(1.-cosine).mean()


def fit(a):
    torch.manual_seed(a.seed)
    model,cfg,point,scale,identity=source(a.folder,a.profile,a.device,"model.pt")
    root=readout_root(a.root,a.device)/str(cfg.seed)/cfg.variant/a.case
    out=root/a.name
    out.mkdir(exist_ok=True,parents=True)
    law=CASES[a.case]
    policy,_,_=controlled(model,point,scale,law)
    net=policy.model
    if not net.sealed or net.extra_pose is None:
        raise ValueError("Only the closed readout can be refitted")
    z,base,y,w,training=features(a,root,net,law,identity)
    head=(attach(policy) if a.history else net.extra_pose).requires_grad_(True)
    params=list(head.parameters())
    expected=set() if a.history else {id(p) for p in params}
    if expected!={id(p) for p in net.parameters() if p.requires_grad}:
        raise ValueError("Unexpected trainable weights")
    controls=dict(version=1,base=identity["final"],profile=identity["profile"],case=a.case,
                  calibration_device=identity["device"],calibration_sha256=identity["calibration_sha256"],
                  law=asdict(law),training=training,steps=a.steps,batch=a.batch,lr=a.lr,
                  seed=a.seed,direction=a.direction,device=a.device,samples=len(z),balance=a.balance,
                  lags=LAGS if a.history else (),free_start=max(LAGS) if a.history else 0)
    print(a.case,len(z),"training targets",sum(p.numel() for p in params),"readout weights",flush=True)
    clips=fixed_clips(a.data,a.device)
    measurements=[dict(step=0,**probe(policy,law,clips))]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.012)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=a.lr*.05)
    gen=torch.Generator().manual_seed(a.seed)
    draws=torch.multinomial(w,a.batch*a.steps,True,generator=gen).reshape(a.steps,a.batch).to(a.device)
    t0=perf_counter()
    for i,s in enumerate(draws,1):
        pred=base[s]+head(z[s])
        loss=error(pred,y[s],net.pose_weight,a.direction)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i in (1,a.steps//4,a.steps//2,3*a.steps//4,a.steps):
            current=probe(policy,law,clips)
            unchanged(measurements[0],current)
            with torch.no_grad():
                pred=base+head(z)
                angle=torch.rad2deg(torch.acos(F.cosine_similarity(pred[:,2:4],y[:,2:4]).clamp(-1.,1.))).mean()
                value=error(pred,y,net.pose_weight,a.direction).item()
            measurements.append(dict(step=i,loss=value,angle=float(angle),**current))
            print(i,"full training loss %.5f bearing %.2f all %d clip measurements unchanged, %.1fs"%(
                 value,float(angle),50*len(clips),perf_counter()-t0),flush=True)
    weights=out/"readout.pt"
    tmp=weights.with_suffix(".part")
    torch.save(dict(controls,head={k:v.detach().cpu() for k,v in head.state_dict().items()}),tmp)
    test,_,_=controlled(model,point,scale,law)
    signature=load_adapter(test.model,tmp,identity,law,a.case,policy=test)
    check=probe(test,law,clips)
    if any(check[k]!=measurements[-1][k] for k in check):
        raise AssertionError("Saved pose adapter replay failed")
    tmp.replace(weights)
    dump(out/"training.json",dict(setup=controls,state=signature,clips=sha(clips),records=measurements))
    print("Reloaded",weights,"and matched all predictions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--root",type=Path,default=Path("results/calibrated_readout"))
    p.add_argument("--case",choices=list(CASES),default="two_size_shape")
    p.add_argument("--sets",nargs="+",default=SETUP)
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--seed",type=int,default=34827)
    p.add_argument("--lr",type=float,default=.0012)
    p.add_argument("--direction",type=float,default=.30)
    p.add_argument("--name",default="first")
    p.add_argument("--balance",choices=["frames","navigation"],default="frames")
    p.add_argument("--history",action="store_true")
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    fit(args)
