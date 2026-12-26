"""Trigger a single fixed impulse from causal predictions, then propagate it."""

import argparse
from pathlib import Path

import numpy as np
import torch

from lrt.kerr.assessment import inputs
from lrt.kerr.corpus import load_bank
from lrt.kerr.mission import deorbit,evaluate_trigger,tracker_and_gyro
from lrt.kerr.training import dump


def data_and_baselines(data,split):
    bank=load_bank(Path(data)/f"{split}.npz")
    eligible=~bank["plunge"]
    if not eligible.any():
        raise ValueError("Need at least one stable initial orbit")
    # Reconstruct exactly the synthetic instrument realization used to score
    # all networks, including for flights that will be filtered out.
    streams=[]
    batch=min(32,max(1,4608//bank["frames"].size(1)))
    for i in range(0,len(eligible),batch):
        sub={k:v[i:i+batch].cuda() for k,v in bank.items()}
        x,_=inputs(sub,"nav",seed=9361+i)
        streams.append(tracker_and_gyro(x).cpu())
        del x,sub
    selected={k:v[eligible] for k,v in bank.items() if k!="frames"}
    baseline=dict(oracle=selected["pose"][:,1:,2],inertial=torch.cat(streams)[eligible])
    # For command zero, a bearing estimate of zero triggers at arming.
    baseline["fixed"]=torch.zeros_like(baseline["oracle"])
    return eligible,selected,baseline


def run(args):
    eligible,bank,controls=data_and_baselines(args.data,args.split)
    ids=torch.where(eligible)[0]
    command=torch.zeros(len(ids),dtype=torch.float64)
    trials=[]
    for name,pred in controls.items():
        trials.append(("controls/"+name,evaluate_trigger(pred,command,bank)))
    for folder in args.folders:
        name="/".join(folder.parts[-3:])
        for mode in args.modes:
            with np.load(folder/"scores"/f"{args.split}_{mode}.npz") as archive:
                p=torch.from_numpy(archive["encoded_pose"])[eligible]
                forecast=torch.atan2(p[...,3],p[...,2])
            trials.append((name+"/"+mode,evaluate_trigger(forecast,command,bank)))
    # Duplicate launches are physically identical. Only integrate each once.
    event=torch.stack([trial["when"] for name,trial in trials])
    keys=torch.arange(len(ids))[None]*bank["state"].shape[1]+event
    unique,back=torch.unique(keys.flatten(),return_inverse=True)
    rows=unique//bank["state"].shape[1]
    post=deorbit(bank["state"].flatten(0,1)[unique],bank["a"][rows],step=args.step)
    output=args.out/args.split
    output.mkdir(parents=True,exist_ok=True)
    report=dict(command_deg=0,armed_frame=5,early_rad=.14,late_rad=.32,step=args.step,
                impulse_inward=.26,impulse_retrograde=.155,flights=len(ids),
                unique_launches=len(unique),policies={})
    for j,(name,trial) in enumerate(trials):
        selection=back.view_as(keys)[j]
        detail={k:v[selection] for k,v in post.items()}
        ok=detail["captured"]
        summary=dict(mean_deg=trial["error_deg"].mean().item(),
                     median_deg=trial["error_deg"].quantile(.5).item(),
                     p90_deg=trial["error_deg"].quantile(.90).item(),
                     within_15=int((trial["error_deg"]<=15).sum()),timeouts=int(trial["timeout"].sum()),
                     captured=int(ok.sum()),max_shell_error=detail["shell_error"].max().item(),
                     crossing_radius_error=detail["radius_residual"][ok].abs().max().item() if ok.any() else None)
        report["policies"][name]=summary
        print(f"{name:34s} {summary['mean_deg']:6.2f} deg, {summary['within_15']}/{len(ids)} within 15, "
              f"{summary['captured']} captured",flush=True)
        path=output/(name+".npz")
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,flight=ids.numpy(),**{k:v.numpy() for k,v in {**trial,**detail}.items()})
    dump(output/"mission.json",report)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folders",type=Path,nargs="+",required=True)
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--split",choices=("test","dev"),default="test")
    ap.add_argument("--out",type=Path,default=Path("results/mission"))
    ap.add_argument("--step",type=float,default=.012)
    ap.add_argument("--modes",nargs="+",default=["clean","nav","rgb_gap"])
    ap.add_argument("--threads",type=int,default=1)
    args=ap.parse_args()
    if args.threads<1:
        ap.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    run(args)


if __name__=="__main__":
    main()
