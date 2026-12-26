"""Independently stream after-burn and deployment checkpoints on identical flights."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lrt.kerr.corpus import load_bank
from lrt.kerr.retention import (CAL,DEV,LIVE,ProbePlan,compare_observations,
    compare_weights,assert_lock,medoid,reference_stats,run_plan,split_drift,tabulate)
from lrt.kerr.training import dump,load_net
from lrt.operating import OperatingProfile


def digest(path):
    h=sha256()
    with open(path,"rb") as source:
        for chunk in iter(lambda:source.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def paired_models(folder,device,log,say=print):
    """Use an original or independently verified reconstruction of the burn."""
    final,cfg=load_net(folder,device)
    burn_file=folder/"after_burn.pt"
    recovered=False
    if burn_file.is_file():
        burn,initial=load_net(folder,device,"after_burn.pt")
        if initial!=cfg:
            raise ValueError("Mismatched training runs")
    elif (folder/"reproduction/verified.json").is_file():
        archive=folder/"reproduction"
        burn_file=archive/"after_burn.pt"
        verified=json.loads((archive/"verified.json").read_text(encoding="utf-8"))
        if (verified["sha256"]!=digest(burn_file) or verified["original"]!=digest(folder/"training.json")
             or verified["settings"]!=log["settings"] or verified["burn"]!=log["burn"]
             or any(verified["phases"][k]!=log["phases"][k] for k in ("initial","after_burn"))):
            raise ValueError("Inconsistent reproduction archive")
        burn,initial=load_net(archive,device,"after_burn.pt")
        if initial!=cfg:
            raise ValueError("Mismatched settings")
        recovered=True
        say("Reproduced every logged initial and after-burn value in a separate archive")
    elif cfg.variant=="full" and cfg.seed==101:
        # The first joint run predated checkpoint serialization. Its paired
        # rerun initializes identically and adds only a zero-output pose head.
        # Require bit equality of every logged diagnostic and loss during burn.
        from copy import deepcopy
        archive=folder.parent/"fixed_core"
        alternate=json.loads((archive/"training.json").read_text(encoding="utf-8"))
        for phase in ("initial","after_burn"):
            if alternate["phases"][phase]!=log["phases"][phase]:
                raise ValueError("Paired rerun did not reproduce the original burn")
        if alternate["burn"]!=log["burn"] or alternate["settings"]!={**log["settings"],"variant":"fixed_core"}:
            raise ValueError("Incompatible logged burn trace or settings")
        replica,_=load_net(archive,device,"after_burn.pt")
        burn=deepcopy(final)
        burn.load_state_dict({k:v for k,v in replica.state_dict().items() if not k.startswith("extra_pose.")})
        burn_file=archive/"after_burn.pt"
        say("Using independently reproduced burn, all logged metrics and losses exactly matched")
        recovered=True
        del replica
    else:
        raise FileNotFoundError(burn_file)
    return burn,final,cfg,burn_file,recovered


def evaluate(folder,args):
    t0=perf_counter()
    def say(*msg):
        print(folder,f"{perf_counter()-t0:.1f}s",*msg,flush=True)
    tag="retention_cuda" if args.device.startswith("cuda") else "retention"
    site=folder/(tag+"_dev" if args.dev else tag)
    site.mkdir(exist_ok=True)
    log=json.loads((folder/"training.json").read_text(encoding="utf-8"))
    profile=OperatingProfile.read(args.profile)
    fingerprint=digest(args.profile)
    if not (log["settings"]["matched"] and log["settings"]["profile_hash"]==fingerprint):
        raise ValueError("Require the original matched calibration profile")
    profile.validate(log["settings"]["width"])
    burn,final,cfg,burn_file,recovered=paired_models(folder,args.device,log,say)
    counts=compare_weights(burn,final)
    if log.get("locked"):
        assert_lock(counts)
        if final.sealed:
            old=burn.state_dict()
            for name,new in final.state_dict().items():
                if not name.startswith("extra_pose.") and not torch.equal(new,old[name]):
                    raise AssertionError(f"Feedback loop parameter moved after burn {name}")
    signature=dict(after_burn=digest(burn_file),reconstructed_core=recovered,
                   final=digest(folder/"model.pt"),
                   profile=fingerprint,log=digest(folder/"training.json"),version=2,
                   device=args.device,precision=torch.get_float32_matmul_precision(),
                   capture=not args.eager,torch=torch.__version__)
    if args.device.startswith("cuda"):
        signature["gpu"]=torch.cuda.get_device_name()
    say("changed tensors",counts)
    traces={}
    data={}
    caches=[{},{}]
    def compare(name,plans,*,both=True):
        samples=[]
        for index,plan in enumerate(plans):
            path=args.data/(plan.split+".npz")
            batch=load_bank(path,args.device)
            identity=digest(path)
            pair={}
            key=None
            for j,model in enumerate((burn,final) if both else (burn,)):
                phase=("after_burn","final")[j]
                file=site/(phase+"_"+name+"_"+plan.split+".npz")
                code=sha256(json.dumps(dict(split=vars(plan),phase=phase,weights=signature[phase],
                       flight_sha=identity,profile=fingerprint,device=args.device,
                       version=signature["version"],capture=not args.eager,torch=torch.__version__),
                       sort_keys=True).encode()).hexdigest()
                record=None
                # Calibration before development and the final audit uses the
                # very same after-burn weights, exposures, precision and code.
                # Never copy deployed observations or another arm's probes.
                sources=[file]
                if name=="calibration" and not args.dev:
                    sources.append(folder/(tag+"_dev")/file.name)
                for source in sources:
                    if args.refresh or not source.is_file():
                        continue
                    with np.load(source) as stored:
                        if str(stored["signature"])==code:
                            record={k:stored[k] for k in stored.files if k!="signature"}
                            break
                if record is None or source!=file:
                    if record is None:
                        record=run_plan(model,batch,plan,caches[j],capture=not args.eager)
                    else:
                        say("Reusing matching calibration",source.name)
                    tmp=file.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp,signature=code,**record)
                    tmp.replace(file)
                replay=float(record["errors"].max())
                if not np.isfinite(replay) or replay>.002:
                    raise ArithmeticError("Invalid probe replay")
                if key is not None and not np.array_equal(key,record["keys"]):
                    raise ValueError("Mismatched sampled flights")
                key=record["keys"]
                pair[phase]=record["values"]
                traces[file.stem]=dict(samples=len(key),split=plan.split,flight_sha=identity,
                    max_replay=replay,forecast_sha256=str(record["forecast_sha256"]),
                    pose_sha256=str(record.get("pose_sha256","")))
                say(phase,name,plan.split,len(key),"probes, replay",replay)
            samples.append(dict(keys=np.column_stack((np.full(len(key),index),key)),**pair))
            del batch
        data[name]={k:np.concatenate([sample[k] for sample in samples]) for k in samples[0]}
        return data[name]

    # Fix the point before scoring the first live test trajectory. Use the
    # same burn checkpoint on calibration for both development and test.
    cal=compare("calibration",CAL,both=False)
    i,point=medoid(cal["after_burn"],profile)
    center=cal["after_burn"].astype(float).mean(0)
    dump(site/"setpoint.json",dict(checkpoint=signature["after_burn"],index=i,point=point.tolist(),
                                key=cal["keys"][i].tolist(),mean=center.tolist()))
    compare("clean",DEV if args.dev else LIVE)
    split="dev" if args.dev else "test"
    compare("nav",(ProbePlan(split,16,"nav",4),))
    compare("free",(ProbePlan(split,16,"free",1),))
    keys=data["clean"]["keys"]
    first=keys[:,2]<=keys[:,3]//2
    phases=log["phases"]
    samples=dict(calibration=cal["after_burn"],early=data["clean"]["final"][first],
                 late=data["clean"]["final"][~first],**phases,
                 **{k:v["final"] for k,v in data.items() if k!="calibration"})
    paired={k:compare_observations(v["after_burn"],v["final"]) for k,v in data.items()
            if k!="calibration"}
    paired.update(teacher=compare_observations(phases["after_burn"],phases["after_teacher"]),
                  student=compare_observations(phases["after_burn"],phases["after_student"]))
    report=dict(signature=signature,locked=log.get("locked",False),sealed=final.sealed,variant=cfg.variant,seed=cfg.seed,
          weights=counts,records=traces,burn_point=point.tolist(),burn_mean=center.tolist(),
          point_index=i,reference="One actual post-burn calibration observation nearest the median in fixed pilot units",
          paired=paired,point={k:reference_stats(v,point,profile) for k,v in samples.items()},
          shift=split_drift(data["clean"]["final"],keys,profile))
    rows=tabulate(report,profile)
    dump(site/"report.json",report)
    with (site/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for k,v in paired.items():
        say(k,v["equal_metrics"],"exact metrics;",v["equal_values"],"/",v["values"],
            "unchanged. Maximum absolute change",v["max_abs"])
    for k in ("calibration","clean","early","late","nav","free"):
        v=report["point"][k]
        say(k,"constant",v["all_constant"],"within 0.1",round(v["within"]["0.1"],4),
            "MAE",round(v["mean_abs_scaled"],4),"pilot coverage",round(v["pilot_band_fraction"],4))
    if log.get("locked"):
        conditions=("teacher","student","clean","nav")
        for k in conditions+(("free",) if final.sealed else ()):
            if paired[k]["equal_metrics"]!=50:
                raise AssertionError(f"Post-burn replay changed at {k}. See {site}")
        for plan in DEV if args.dev else LIVE:
            a,b=(traces[j+"_clean_"+plan.split]["forecast_sha256"] for j in ("after_burn","final"))
            if final.sealed:
                c,d=(traces[j+"_clean_"+plan.split]["pose_sha256"] for j in ("after_burn","final"))
                if a!=b or c==d:
                    raise AssertionError("Sealed deployment should preserve RGB and update pose")
            elif a==b:
                raise AssertionError("Expected newly trained pixel forecasts")
        if final.sealed and paired["free"]["equal_metrics"]!=50:
            raise AssertionError("Self-fed forecasts changed after sealing the complete loop")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folders",type=Path,nargs="+",required=True)
    parser.add_argument("--data",type=Path,default=Path("data/kerr"))
    parser.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--eager",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--dev",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    for folder in args.folders:
        evaluate(folder,args)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
