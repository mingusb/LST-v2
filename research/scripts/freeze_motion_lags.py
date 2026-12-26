"""Estimate a joint reference from post-burn hidden trajectories, prior to trials."""
import argparse
from pathlib import Path

import numpy as np
import torch
from control_drive import digest,decode
from control_path import source
from lrt.kerr.deployment import Law,controlled,rollout
from lrt.kerr.sensors import video_only
from lrt.kerr.stationarity import empirical_lags,from_lags
from lrt.kerr.training import dump


@torch.no_grad()
def estimate(folder,profile,data):
    raw,cfg,point,scale,sig=source(folder,profile,"cpu","after_burn.pt")
    law=Law()
    policy,_,_=controlled(raw,point,scale,law)
    families={}
    for bank in ("calibration","whirl_calibration"):
        filename=data/(bank+".npz")
        with np.load(filename) as batch:
            inputs=video_only(torch.from_numpy(batch["frames"][:32,:-1]))
        states,_=rollout(policy,inputs,law,every=0)
        h=states["hidden"].numpy()
        # Drop the first seven starts as in the live scoring protocol.
        series=h[:,7:]
        families[bank]=dict(source=digest(filename),flights=len(h),exposures=series.shape[1],
                           lags=empirical_lags(series).tolist())
    c=np.mean([f["lags"] for f in families.values()],axis=0)
    result=from_lags(point,scale,c,width=raw.d_model)
    info=dict(after_burn=sig["after_burn"],profile=sig["profile"],seed=cfg.seed,
              variant=cfg.variant,measurements=families,lags=c.tolist(),joint=result)
    path=folder/"lag_profile.json"
    if path.exists():
        if info!=decode(path):
            raise ValueError("Refusing to modify a frozen lag calibration")
    else:
        dump(path,info)
    print(path,"lags",c.round(5),"response fraction",round(result["adjustable_fraction"],4),
         "largest target shift",np.max(np.abs(result["shift"])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",nargs="+",type=Path,required=True)
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for folder in a.folders:
        estimate(folder,a.profile,a.data)
