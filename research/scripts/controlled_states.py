"""Collect hidden states from a fixed, causal controller for pose refitting.

Only train scenes enter the fitting bank. Inputs to the pose head are
identical to normal inference. No additional observation or label is used.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from control_drive import digest
from control_readout import canonical
from control_path import CASES,source
from lrt.kerr.assessment import inputs
from lrt.kerr.device_plan import readout_root
from lrt.kerr.corpus import load_bank
from lrt.kerr.deployment import controlled,rollout
from lrt.kerr.sensors import encode_pose,video_only

TRAIN=("train","dense_train","whirl_train","polar_train")
SETUP=["train:256:nav","train:256:clean","train:128:free","whirl_train:32:clean",
       "whirl_train:32:nav","dense_train:16:clean","polar_train:16:clean"]


@torch.no_grad()
def collect(a,root,policy,law,identity,spec):
    split,n,mode=spec.split(":")
    if split not in TRAIN or mode not in ("clean","nav","rgb_gap","free"):
        raise ValueError("Controlled readout fitting requires a training scene")
    n=int(n)
    folder=root/spec.replace(":","_")
    folder.mkdir(parents=True,exist_ok=True)
    path=a.data/(split+".npz")
    bank=load_bank(path,"cpu")
    if not 0<n<=len(bank["frames"]):
        raise ValueError("Insufficient flights in "+split)
    signature=dict(source=digest(path),variant=a.case,init=identity["final"],calibration=identity["profile"],
          calibration_device=identity["device"],calibration_sha256=identity["calibration_sha256"],
          law=asdict(law),device=a.device,split=split,mode=mode,n=n,batch=a.batch,version=1)
    start=perf_counter()
    for k in range(0,n,a.batch):
        stop=min(n,k+a.batch)
        index=dict(signature,first=k,stop=stop)
        record=folder/f"{k:04d}.pt"
        if record.exists():
            old=torch.load(record,weights_only=True,map_location="cpu")
            old["signature"]["law"]=canonical(old["signature"]["law"])
            if old["signature"]!=index:
                raise RuntimeError("Different training features present at "+str(record))
            continue
        if getattr(a,"reuse",False):
            # Prefixes match exactly if the input bank, batch size, weights,
            # policy, device and shard endpoints are identical. The noise
            # seed in inputs() depends just on the start of the shard.
            for candidate in root.glob(f"{split}_*_{mode}/{k:04d}.pt"):
                old=torch.load(candidate,weights_only=True,map_location="cpu")
                prior=old["signature"]
                if dict(prior,n=n,law=canonical(prior["law"]))!=index:
                    continue
                tmp=record.with_suffix(".tmp")
                torch.save(dict(old,signature=index,reused_from=digest(candidate)),tmp)
                tmp.replace(record)
                break
            if record.exists():
                continue
        chunk={key:v[k:stop].to(a.device) for key,v in bank.items()}
        if mode in ("clean","free"):
            x=video_only(chunk["frames"][:,:-1])
        else:
            x=inputs(chunk,mode,seed=41297+k)[0]
        prefix=10 if mode=="free" else None
        if prefix:
            x=torch.cat((x[:,:prefix],torch.zeros_like(x[:,prefix:21])),dim=1)
        data,_=rollout(policy,x,law,feedback_after=prefix,every=0)
        left=9 if prefix else 7
        right=x.shape[1]
        # Every field below this line is used in the *offline* fitting set.
        # The only input tensor stored for the trainable head is the state.
        h=data["hidden"][:,left:right].contiguous().cpu()
        labels=encode_pose(chunk)[:,left+1:right+1].contiguous().cpu()
        if h.shape[:2]!=labels.shape[:2] or not (h.isfinite().all() and labels.isfinite().all()):
            raise ArithmeticError("Invalid supervised record")
        tmp=record.with_suffix(".tmp")
        torch.save(dict(signature=index,h=h,pose=labels),tmp)
        tmp.replace(record)
        print(a.case,spec,stop,"of",n,"%.1fs"%(perf_counter()-start),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--root",type=Path,default=Path("results/calibrated_readout"))
    p.add_argument("--case",choices=list(CASES),default="two_size_shape")
    p.add_argument("--sets",nargs="+",default=SETUP)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--reuse",action="store_true",help="Reuse matching training prefixes")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model,cfg,point,scale,sig=source(a.folder,a.profile,a.device,"model.pt")
    root=readout_root(a.root,a.device)/str(cfg.seed)/cfg.variant/a.case/"states"
    law=CASES[a.case]
    policy,_,_=controlled(model,point,scale,law)
    for spec in a.sets:
        collect(a,root,policy,law,sig,spec)
