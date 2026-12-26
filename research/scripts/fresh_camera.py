"""Frozen camera-only comparison of two policies with and without recovery.

The bank did not exist at selection. None of the 96 flights is used to set
the trigger, ceiling, metric scales, model weights or pose readout. The
ordinary test and the previously inspected diagnostic are kept separate.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from report_confirmation import load,signature,verify_head

ROOT=Path("results/controlled_confirm")
OUT=Path("results/fresh_camera")
SOURCE=Path("data/kerr/reserve_test.npz")
LOCK=OUT/"design.json"
PARENTS=("path_moments","path_shape")
PROTOCOL=dict(split="reserve_test",n=96,t=48,seed=736273,kind="both",ss=2,
              training_seeds=["101","202","303"],mode="clean",block=32,
              parents=list(PARENTS),methods=["original","reserve"],epochs=[8,47],
              trigger=.000004,ceiling=1.5,tolerance=.00001,
              criterion="Count rows within tolerance on every forecast from 8 to 47. "
                  "Compare RGB and angle within each paired flight, including every failure.")
RECOVERY=Path("src/lrt/kerr/recovery.py")


def design():
    return dict(protocol=PROTOCOL,locks={n:signature(ROOT/n/"frozen.json") for n in PARENTS},
                recovery=signature(RECOVERY))


def freeze():
    if SOURCE.exists() or LOCK.exists():
        raise FileExistsError("The plan is defined once before obtaining inputs")
    OUT.mkdir(parents=True,exist_ok=True)
    with LOCK.open("x",encoding="utf8") as file:
        json.dump(dict(time=datetime.now(timezone.utc).isoformat(),**design()),file,indent=2)
    print("Registered",signature(LOCK),flush=True)


def verify():
    stored=load(LOCK)
    stamp=datetime.fromisoformat(stored.pop("time"))
    if stored!=design():
        raise ValueError("Protocol, controller locks or source changed")
    if SOURCE.exists() and SOURCE.stat().st_mtime<=stamp.timestamp():
        raise ValueError("Unexpected pre-existing inputs")


def render():
    verify()
    from lrt.kerr.corpus import SPLITS,generate
    import torch
    torch.set_num_threads(1)
    p=PROTOCOL
    if tuple(p[k] for k in ("n","t","seed","kind"))!=SPLITS[p["split"]]:
        raise ValueError("Bank design mismatch")
    if sum(s[2]==p["seed"] for s in SPLITS.values())!=1:
        raise ValueError("Seed collision")
    generate(SOURCE.parent,p["split"],batch=64,ss=p["ss"])
    with (OUT/"source.json").open("x",encoding="utf8") as stream:
        json.dump(dict(lock=signature(LOCK),data=signature(SOURCE),meta=signature(SOURCE.with_suffix(".json"))),stream)
    print("Fresh inputs",signature(SOURCE),flush=True)

def output_root(device):
    # The v1 record is immutable. New series, including explicit CPU
    # replications, are evaluated and reported in their own directories.
    if device=="archive":
        return OUT
    if device not in ("cuda","cpu"):
        raise ValueError("Invalid execution device")
    return OUT/"replications"/device


def load_trial(name,seed,method,device):
    from lrt.kerr.live import activate,PROFILE
    from lrt.kerr.recovery import with_recovery
    ck=load(ROOT/name/"frozen.json")
    arm=ck["variant"]
    variant=ck["setup"]["case"]
    kind=ck.get("readout","history")
    weights=Path("results/video/p1")/seed/arm
    baseline=load(weights/"retention_dev/report.json")
    head=Path("results/calibrated_readout")/seed/arm/variant/kind/"readout.pt"
    active=verify_head(seed,arm,variant,ck,baseline["signature"])
    if active!=signature(head) or not np.array_equal(load(PROFILE)["scale"],ck["scale"]):
        raise ValueError("Unpaired pose readout or measurement scale")
    models=[]
    for burn in (True,False):
        agent=activate(weights,head,burn=burn,device=device)
        if method=="reserve":
            policy=with_recovery(agent.policy,ceiling=PROTOCOL["ceiling"])
            if policy.recovery.threshold!=PROTOCOL["trigger"]:
                raise ValueError("Recovery trigger changed")
        models.append(agent)
    return models,baseline["burn_point"],ck["scale"],active


def verify_data():
    verify()
    config=load(SOURCE.with_suffix(".json"))
    certificate=load(OUT/"source.json")
    if (not all(config[k]==PROTOCOL[k] for k in ("split","n","t","seed","kind","ss")) or
            signature(SOURCE)!=certificate["data"] or signature(LOCK)!=certificate["lock"] or
            signature(SOURCE.with_suffix(".json"))!=certificate["meta"]):
        raise ValueError("Unexpected camera inputs")


def trajectory(name,seed,method,flights,first,device):
    import torch
    from lrt.kerr.training import dump
    from lrt.kerr.sensors import video_only
    from audit_controller import measure,sha
    from control_path import deviations
    folder=output_root(device)/name/seed/method
    folder.mkdir(exist_ok=True,parents=True)
    models,point,scale,readout=load_trial(name,seed,method,device)
    target=video_only(flights["frames"])
    x=target[:,:-1]
    for model in models:
        model._check_device(x)
    header=dict(input_sha=sha(x),images=sha(target),lock=signature(LOCK),first=first,n=len(x),
                checkpoints=[m.provenance for m in models],readout=readout,method=method,
                point=point,scale=scale,seed=seed,name=name)
    header=json.loads(json.dumps(header))
    meta=folder/f"{first:04d}.json"
    raw=meta.with_suffix(".npz")
    if meta.is_file():
        old=load(meta)
        if header!=old["header"] or old["digest"]!=signature(raw):
            raise ValueError("Mismatched source or cached trajectories")
        return old
    t0=perf_counter()
    signals=[]
    for model in models:
        events=[]
        if method=="reserve":
            controller=model.policy.recovery
            def record(rows,initial,corrected,v0,v1,r):
                tick=controller.calls//len(x)+7
                cap=PROTOCOL["ceiling"]
                for i,j in enumerate(rows.tolist()):
                    events.append(dict(row=first+j,frame=tick,start=float(initial[i].norm()/r[i,0])*cap,
                         end=float(corrected[i].norm()/r[i,0])*cap,old=float(v0[i]),new=float(v1[i])))
            controller.on_event=record
        with torch.no_grad():
            hashes,stats,data=measure(model.policy,model.rule,x,target,flights,"clean",True)
        if data["values"].shape!=(len(x),40,50) or not np.isfinite(data["values"]).all():
            raise AssertionError("Unscored trajectory")
        signals.append((hashes,stats,data,events))
        print(name,seed,method,first,"after burn" if len(signals)==1 else "deployed",
              len(events),"retries",round(perf_counter()-t0,1),"s",flush=True)
    hashes,_,burn,attempts=signals[0]
    late,forecast,end,events=signals[1]
    if (not np.array_equal(burn["values"],end["values"]) or events!=attempts or
            any((hashes[k]==late[k])==(k=="pose") for k in hashes)):
        raise AssertionError("Readout changed the trajectory or was not activated")
    if events and max(max(item["start"],item["end"]) for item in events)>PROTOCOL["ceiling"]+1.e-5:
        raise AssertionError("Reserve limit violated")
    diff=deviations(end["values"],np.asarray(point),np.asarray(scale))
    tmp=raw.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,burn=burn["values"],**end)
    tmp.replace(raw)
    record=dict(header=header,digest=signature(raw),hashes=late,events=events,
                forecast=forecast,departure=diff)
    dump(meta,record)
    print("Steady",diff["tight"],"bearing",round(forecast["angle_deg"],3),flush=True)
    return record


def run(args):
    import torch
    from lrt.kerr.corpus import load_bank
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    verify_data()
    bank=load_bank(SOURCE,args.device)
    block=PROTOCOL["block"]
    for name in args.names:
        for seed in args.seeds:
            for first in range(0,PROTOCOL["n"],block):
                flights={k:v[first:first+block] for k,v in bank.items()}
                base,extra=[trajectory(name,seed,key,flights,first,args.device) for key in PROTOCOL["methods"]]
                if not extra["events"] and base["hashes"]!=extra["hashes"]:
                    raise ArithmeticError("Unrequested change to an already converged batch")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","render","run"])
    parser.add_argument("--seeds",nargs="+",default=["101"],choices=PROTOCOL["training_seeds"])
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--names",nargs="+",default=["path_moments"],choices=PARENTS)
    args=parser.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="render":
        render()
    else:
        run(args)
