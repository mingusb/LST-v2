"""Coverage of pilot intervals on identical probes and independent live flights."""

import argparse
import csv
import hashlib
from pathlib import Path
import json

import numpy as np
import torch

from lrt.kerr.corpus import load_bank
from lrt.kerr.probes import record_flights
from lrt.kerr.training import dump,load_net
from lrt.operating import OperatingProfile


def evaluate(folder,profile_path,data,device,live=True):
    folder=Path(folder)
    log=json.loads((folder/"training.json").read_text(encoding="utf-8"))
    profile=OperatingProfile.read(profile_path)
    digest=hashlib.sha256(Path(profile_path).read_bytes()).hexdigest()
    if log["settings"]["profile_hash"]!=digest or not log["settings"]["matched"]:
        raise ValueError("Mismatched profile or probe protocol")
    samples={k:np.asarray(v,dtype=float) for k,v in log["phases"].items()}
    counts={}
    if live:
        model,_=load_net(folder,device)
        first=[]
        second=[]
        for split,take in [("test",16),("whirl_test",8),("dense_test",4),("polar_test",2)]:
            path=folder/("probe_"+split+".npz")
            bank=load_bank(Path(data)/(split+".npz"),device)
            length=bank["frames"].size(1)
            if not path.exists():
                keys,metrics,err=record_flights(model,bank,range(take),interval=max(8,length//12))
                np.savez_compressed(path,keys=keys,metrics=metrics,errors=err)
            with np.load(path) as z:
                keys,metrics,err=z["keys"],z["metrics"],z["errors"]
            if np.max(err)>.002 or not np.isfinite(metrics).all():
                raise ArithmeticError("Invalid replay or nonfinite diagnostic")
            counts[split]=dict(flights=take,observations=len(keys),max_replay=float(np.max(err)))
            print(folder,split,counts[split],flush=True)
            before=keys[:,1]<=length//2
            first.append(metrics[before])
            second.append(metrics[~before])
        samples["early"]=np.concatenate(first)
        samples["late"]=np.concatenate(second)
        samples["live"]=np.concatenate(first+second)
    report=summarize(samples,profile)
    name="audit" if live else "training_audit"
    dump(folder/(name+".json"),dict(live_banks=counts,**report))
    with (folder/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
        table=csv.DictWriter(stream,fieldnames=list(report["per_metric"][0]))
        table.writeheader()
        table.writerows(report["per_metric"])
    return report


def summarize(samples,profile):
    lower=np.array(profile.lower)
    upper=np.array(profile.upper)
    scale=np.array(profile.scale)
    rows=[dict(name=name,lo=lo,hi=hi,observed_center=cen,loss_scale=s)
          for name,lo,hi,cen,s in zip(profile.names,lower,upper,profile.center,scale)]
    summary={}
    coverage={}
    for key,x in samples.items():
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite trained model probe")
        in_range=(x>=lower)&(x<=upper)
        share=in_range.mean(0)
        coverage[key]=share
        d=np.maximum(0,np.maximum(lower-x,x-upper))/scale
        summary[key]=dict(samples=len(x),mean_coverage=float(share.mean()),
                          median_coverage=float(np.median(share)),outside_scaled=float(d.mean()),
                          within_80=int((share>=.8).sum()),within_90=int((share>=.9).sum()))
        for i,row in enumerate(rows):
            a=x[:,i]
            row[key+"_mean"]=float(a.mean())
            row[key+"_median"]=float(np.median(a))
            row[key+"_p05"]=float(np.quantile(a,.05))
            row[key+"_p95"]=float(np.quantile(a,.95))
            row[key+"_coverage"]=float(share[i])
    phases=[k for k in coverage if k not in ("initial","live")]
    worst=np.min(np.stack([coverage[p] for p in phases]),axis=0)
    for i,row in enumerate(rows):
        row["worst_phase_coverage"]=float(worst[i])
        if "live" in coverage:
            row["early_to_late_shift"]=float((row["late_median"]-row["early_median"])/scale[i])
    return dict(criterion="Share of observations between the pilot 5th and 95th percentiles",
                minimum_over=phases,summary=summary,
                all_phases_80=int((worst>=.8).sum()),all_phases_90=int((worst>=.9).sum()),
                per_metric=rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folders",nargs="+",type=Path,required=True)
    ap.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--training-only",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    for folder in args.folders:
        r=evaluate(folder,args.profile,args.data,args.device,not args.training_only)
        print(folder,r["summary"],r["all_phases_80"],r["all_phases_90"],flush=True)


if __name__=="__main__":
    main()
