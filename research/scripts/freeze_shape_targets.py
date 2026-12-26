"""Calibrate two channelwise temporal diagnostics on real, post-burn windows.

This is a separate target experiment. First derive motion from frozen lags.
Run a reference policy with the lag constraints and channel moments but no
constraint on row 10 or 48. Use the medians of those two observations as the
new targets. No development, test or newly generated input enters the fit.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from control_drive import decode,digest
from control_path import source
from lrt.kerr.governor import DRIVEN
from lrt.kerr.deployment import Law,controlled,rollout
from lrt.kerr.sensors import video_only
from lrt.kerr.training import dump


@torch.no_grad()
def calibrate(folder,profile,data,codes):
    model,cfg,base,s,signature=source(folder,profile,"cpu","after_burn.pt")
    if not hasattr(model,"measured_lags"):
        raise ValueError("Calibrate the seven lags on this checkpoint first")
    inputs=data/"calibration.npz"
    with np.load(inputs) as raw:
        x=video_only(torch.from_numpy(raw["frames"][:16,:-1]))
    rows=[10,48]
    index=np.subtract(rows,1)
    loc=[DRIVEN.index(r) for r in rows]
    directory=folder/"shape_targets"
    directory.mkdir(parents=True,exist_ok=True)
    for code in codes:
        shrink=code/1000.
        law=Law(group="empirical_block_moments",order=7,spread="narrow",steps=24,freedom=shrink)
        policy,point,motion=controlled(model,base,s,law)
        label=dict(seed=cfg.seed,variant=cfg.variant,checkpoint=signature["after_burn"],
               profile=signature["profile"],lags=motion["profile"],data=digest(inputs),
               reference=base.tolist(),scale=s.tolist(),law=asdict(law),rows=rows)
        output=directory/(str(code)+".json")
        file=output.with_suffix(".npz")
        if output.exists():
            old=decode(output)
            if old["spec"]!=label or old["digest"]!=digest(file):
                raise ValueError("Refusing to overwrite a different calibration")
            print(code,"verified",old["values"],flush=True)
            continue
        entries,_=rollout(policy,x,law,every=0)
        observations=entries["driven"][:,:,loc].cpu().double().numpy()
        if observations.shape!=(16,40,2) or not np.isfinite(observations).all():
            raise ArithmeticError("Require all eligible calibration measurements")
        center=np.median(observations,axis=(0,1))
        shift=(center-base[index])/s[index]
        point[index]=center
        np.savez_compressed(file,observations=observations)
        item=dict(spec=label,digest=digest(file),motion=motion,values=center.tolist(),
                   shift=shift.tolist(),n=observations.shape[0]*observations.shape[1],
                   lower=np.min(observations,axis=(0,1)).tolist(),
                   upper=np.max(observations,axis=(0,1)).tolist(),requested=point.tolist())
        dump(output,item)
        print(cfg.seed,code,"channels",center.round(5),"moved",shift.round(3),
             "max lag shift",round(max(np.abs(motion["shift"])),3),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--codes",type=int,nargs="+",default=[55,35,85])
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for folder in a.folders:
        calibrate(folder,a.profile,a.data,a.codes)
