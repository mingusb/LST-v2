"""Early rejection screen for the first complete window of a new controller.

Change exposure eight on development trajectories and continue for two
further frames. This screen never qualifies an intervention. Full trajectory,
forecast and 30-step perturbation checks are separate.
"""
from dataclasses import asdict
from pathlib import Path
import argparse
import time

import numpy as np
import torch

from control_path import CASES, source
from control_drive import digest
from lrt.kerr.controlled_impulse import response
from lrt.kerr.deployment import controlled
from lrt.kerr.governor import DRIVEN
from lrt.kerr.sensors import video_only
from lrt.kerr.training import dump


@torch.no_grad()
def check(a):
    model,cfg,ref,scale,identity=source(a.folder,a.profile,"cpu","model.pt")
    index=np.subtract(DRIVEN,1)
    root=a.out/str(cfg.seed)/cfg.variant
    for split in a.splits:
        path=a.data/(split+".npz")
        with np.load(path) as data:
            x=video_only(torch.from_numpy(data["frames"][:16,:10]))
        sig=digest(path)
        folder=root/split
        folder.mkdir(exist_ok=True,parents=True)
        for name in a.cases:
            start=time.perf_counter()
            law=CASES[name]
            control,goal,_=controlled(model,ref,scale,law)
            if not np.array_equal(ref,goal) or law.angular:
                raise ValueError("Only unaltered calibration targets in this screen")
            active=control.active
            wanted=np.asarray([DRIVEN.index(k) for k in active])
            out=response(control,x,law,step=7,horizon=2)
            v=out["driven"].double().numpy()
            departure=np.abs((v-ref[index])/scale[index])
            peak=departure[...,wanted].max(-1)
            u=out["ratio"].numpy()
            stamp=dict(split=split,case=name,law=asdict(law),bank=sig,model=identity["final"],
                    calibration=identity["profile"],active=active,n=len(x),channels=DRIVEN,
                    reference=ref.tolist(),scale=scale.tolist(),trials=int(peak.size),
                    misses=(peak>1.e-5).sum(axis=(1,2)).tolist(),
                    max_error=float(peak.max()),max_ratio=u[:,:,-1].max(-1).tolist(),
                    tight=int((departure.max(axis=(0,1,2))<=1.e-5).sum()))
            np.savez_compressed(folder/(name+".npz"),values=v,ratio=u)
            dump(folder/(name+".json"),stamp)
            print(split,name,stamp["tight"],"of",len(active),"misses",stamp["misses"],
                  "worst %.3g"%stamp["max_error"],"%.1fs"%(time.perf_counter()-start),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",nargs="+",required=True,choices=list(CASES))
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_path"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--out",type=Path,default=Path("results/prefix"))
    p.add_argument("--splits",nargs="+",choices=["dev","whirl_dev"],default=["dev","whirl_dev"])
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(p.parse_args())
