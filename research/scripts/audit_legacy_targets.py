"""Test each original target separately on independent Lorenz-96 pilot runs."""

import argparse
from pathlib import Path
import csv
import json
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/calibration"))
    args=parser.parse_args()
    base=args.root
    config=json.loads((base/"targets.json").read_text())
    def read(phase,kind="real"):
        return np.concatenate([np.load(base/str(s)/f"probes_{phase}.npz")[kind]
                               for s in config["pilot_seeds"]],axis=0)
    probes={phase:read(phase) for phase in ["initial","after_burn","after_task"]}
    samples=[]
    for seed in config["pilot_seeds"]:
        for file in sorted((base/str(seed)).glob("calibration_*.npz")):
            with np.load(file) as d:
                samples.append(d["metrics"])
    full=np.stack(samples)
    probes["early"]=full[:,1:41,:].reshape(-1,50)
    probes["late"]=full[:,-40:,:].reshape(-1,50)
    target=np.asarray(config["default"])
    scale=np.asarray(config["loss_scales"])
    rows=[]
    for j,label in enumerate(config["names"]):
        record=dict(metric=label,target=target[j],scale=scale[j])
        for key,x in probes.items():
            if not np.isfinite(x).all():
                raise ArithmeticError(key)
            record[key+"_mean"]=x[:,j].mean(dtype=np.float64)
            record[key+"_sd"]=x[:,j].std(dtype=np.float64)
            record[key+"_within"]=float((np.abs(x[:,j]-target[j])<=.25*scale[j]).mean())
        record["late_shift_scaled"]=(record["late_mean"]-record["early_mean"])/scale[j]
        record["stayed"]=all(record[p+"_within"]>=.90 for p in ("after_burn","after_task","early","late"))
        record["note"]={0:"Exact half of 12",1:"03 is exp(02) in this version",
            2:"Single query in this version",11:"Exact double of 01",
            18:"Linked by definition to 22",21:"Linked by definition to 19",
            42:"Historical training used a window, deployment used one step"}.get(j,"")
        rows.append(record)
    with (base/"legacy_audit.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def count(tolerance):
        passing={key:(np.abs(x-target)<=tolerance*scale).mean(0)>=.9 for key,x in probes.items()}
        stayed=passing["after_burn"]&passing["after_task"]&passing["early"]&passing["late"]
        return dict(**{k:int(v.sum()) for k,v in passing.items()},stayed=int(stayed.sum()),
                    stayed_ids=(np.where(stayed)[0]+1).tolist())
    report=dict(reference="Original objectives, independent calibration pilots, actual trajectory probes",
                observations={k:len(x) for k,x in probes.items()},
                criterion="At least 90% of samples within tolerance times the original loss scale",
                sensitivity={str(v):count(v) for v in [.1,.25,.5,1.]},
                skew_vs_trace_target=float(1-2*target[18]**2),
                actual_trace_target=target[21],
                exact_multiple_residual=float(np.max(np.abs(full[...,11]-2*full[...,0]))),
                max_one_query_birkhoff_residual=float(np.max(np.abs(full[...,2]-np.exp(full[...,1])))),
                skew_trace_identity_residual=float(np.max(np.abs(full[...,21]-(1-2*full[...,18]**2)))))
    (base/"legacy_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=="__main__":
    main()
