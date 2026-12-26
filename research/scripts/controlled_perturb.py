"""Check all updated memories after a perturbed exposure in a controlled model."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from control_drive import digest
from control_path import CASES,source,deviations
from control_readout import load_adapter
from lrt.kerr.controlled_impulse import response,FIELDS
from lrt.kerr.deployment import controlled
from lrt.kerr.governor import DRIVEN
from lrt.kerr.perturb import MODES
from lrt.kerr.sensors import video_only
from lrt.kerr.training import dump
from perturb_memory import summarize


def run(a):
    if a.refit and len(a.cases)!=1:
        raise ValueError("Refit only the matching pose readout")
    model,cfg,point,scale,signature=source(a.folder,a.profile,a.device,"model.pt",refit=a.refit)
    index=np.subtract(DRIVEN,1)
    for split in a.splits:
        path=a.data/(split+".npz")
        with np.load(path) as sample:
            x=video_only(torch.as_tensor(sample["frames"][:16],device=a.device))
        for key in a.cases:
            law=CASES[key]
            policy,_,_=controlled(model,point,scale,law)
            sig=load_adapter(policy.model,a.refit,signature,law,key,policy=policy) if a.refit else signature
            out={k:v.cpu().numpy() for k,v in response(policy,x,law,step=a.at-1,horizon=30).items()}
            summary=summarize(out)
            for i,mode in enumerate(MODES):
                r=out["trunk_ratio"][i]
                summary[mode].update(trunk_median_ratio=np.median(r,axis=0).tolist(),
                       trunk_max_ratio=r.max(axis=0).tolist())
            check=deviations(out["driven"],point[index],scale[index])
            summary.update(split=split,seed=cfg.seed,variant=cfg.variant,case=key,law=asdict(law),
                   exposure=a.at,n=len(x),horizon=30,fields=FIELDS,flights_sha256=digest(path),
                   device=a.device,duplicate_max=float(out["duplicate_max"]),signature=sig,
                   driven=check,channels=DRIVEN)
            root=a.output/str(cfg.seed)/cfg.variant/key/a.device/("refit" if a.refit else "base")/split/str(a.at)
            root.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(root/"traces.npz",fields=FIELDS,modes=MODES,**out)
            dump(root/"summary.json",summary)
            print(key,split,"active rows at tolerance",check["tight"],"duplicate",summary["duplicate_max"],flush=True)
            for k in MODES:
                print(k,"median 1,4,12,30",np.array(summary[k]["median_ratio"])[[1,4,12,30]],
                      "largest at 30",summary[k]["max_ratio"][-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--output",type=Path,default=Path("results/controlled_response"))
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=["plain","fast_size_shape"])
    p.add_argument("--splits",nargs="+",default=["dev","whirl_dev"])
    p.add_argument("--at",type=int,default=8)
    p.add_argument("--refit",type=Path)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(a)
