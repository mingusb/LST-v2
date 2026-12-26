"""Verify independent controller evidence and publish the completed cohorts.

Read the frozen specification first. Selection is never repeated here.
A missing comparison or perturbation experiment cannot count as a pass.
"""
import argparse
import csv
import re
from pathlib import Path
import json
from hashlib import sha256

import numpy as np


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def signature(p):
    with p.open("rb") as f:
        return sha256(f.read()).hexdigest()


def comparable(spec):
    # Each seed has its own network and calibration target. The sampling
    # and terminal-head training schedules must agree across checkpoints.
    clean={k:v for k,v in spec.items() if k not in ("base","case","law","training")}
    clean["sets"]=[{k:v for k,v in s.items() if k not in ("variant","law","init","state_digest")}
                   for s in spec["training"]]
    return clean


def verify_head(seed,variant,case,lock,identity):
    folder=Path("results/calibrated_readout")/seed/variant/case/lock.get("readout","history")
    setup=load(folder/"training.json")["setup"]
    if (comparable(setup)!=comparable(lock["setup"]) or setup["case"]!=case
           or setup["base"]!=identity["final"] or setup["profile"]!=identity["profile"]):
        raise ValueError("Controller architecture or readout training schedule changed")
    if case!="plain" and setup["law"]!=lock["setup"]["law"]:
        raise ValueError("The controller law differs from the frozen candidate")
    # The hidden-state files must match their own controller. They contain
    # different trajectories by design, even with the same training schedule.
    if case=="plain" and (setup["law"]["group"]!="off" or setup["law"]["spread"] or
                          setup["law"]["arrival"] or setup["law"]["angular"]):
        raise ValueError("Unexpected correction in the history control")
    for s in setup["training"]:
        chunk=folder.parent/"states"/f'{s["split"]}_{s["n"]}_{s["mode"]}'/f'{s["first"]:04d}.pt'
        if (s["init"]!=identity["final"] or s["variant"]!=case or s["law"]!=setup["law"]
            or s["calibration"]!=identity["profile"] or signature(chunk)!=s["state_digest"]):
            raise ValueError("Unmatched training trajectory")
    head=signature(folder/"readout.pt")
    if case!="plain" and seed=="101" and head!=lock["head"]:
        raise ValueError("The discovery readout was replaced")
    return head


def read_trial(root,lock,seed,variant,kind,case,ref,units,identity):
    site=root/kind/seed/variant/case/"cpu"
    if not (site/"confirmation.json").is_file():
        return None
    r=load(site/"confirmation.json")
    if r["scenes"]!=lock["cohorts"]:
        raise ValueError("Incorrect confirmation cohorts")
    expected=verify_head(seed,variant,case,lock,identity) if kind in ("history","nav_history") else None
    phases=[]
    largest=[]
    medians=[]
    for cohort in lock["cohorts"]:
        bank,number,mode=cohort.split(":")
        n=int(number)
        path=site/cohort.replace(":","_")
        report=r["summary"][cohort]
        if report!=load(path/"full.json") or report["archive"]!=signature(path/"all.npz"):
            raise ValueError("Stale or altered trajectory evidence")
        e=report["experiment"]
        weights=e["weights"]
        if (any(weights[k]!=identity[k] for k in ("after_burn","final","profile","log"))
                or weights.get("readout")!=expected or e["bank"]!=lock["bank_hashes"][bank]
                or e["count"]!=n or e["mode"]!=mode or e["split"]!=bank):
            raise ValueError("Wrong model, head or test flight bank")
        spec=e["spec"]
        if case=="plain":
            if spec["group"]!="off" or spec["spread"]:
                raise ValueError("Intervention in the baseline")
        elif spec!=lock["setup"]["law"]:
            raise ValueError("Unexpected intervention in confirmation")
        end=22 if mode=="free" else load(Path("data/kerr")/(bank+".json"))["t"]
        grid=np.arange(10 if mode=="free" else 8,end)
        with np.load(path/"all.npz") as trial:
            a,b=trial["burn"],trial["values"]
            if (a.shape!=(n,len(grid),50) or not np.isfinite(b).all()
                  or not np.array_equal(trial["frames"],np.broadcast_to(grid,a.shape[:2]))
                  or not np.array_equal(trial["actual_reference"],ref)
                  or not np.array_equal(trial["requested"],ref)
                  or not np.array_equal(trial["scale"],units)
                  or np.array_equal(trial["pose"],trial["burn_pose"])
                  or not np.array_equal(a,b) or report["paired"]["equal_values"]!=b.size):
                raise AssertionError("Invalid pairing, calibration or frame sequence")
            diff=abs((b.astype(float)-ref)/units)
            worst=diff.max(axis=(0,1))
            location=np.argmax(diff.reshape(-1,50),axis=0)
            outside=(diff>1.e-5).sum(axis=(0,1))
            failed=(diff>1.e-5).sum(axis=-1)
            np.testing.assert_array_equal(worst,report["operating"]["worst"])
            largest.append(worst)
            medians.append(np.median(diff,axis=(0,1)))
            summary={k:float(trial[k].mean()) for k in ("angle_deg","rgb_mae","radius_pct","hold_mae")}
            for k,v in summary.items():
                np.testing.assert_allclose(v,report["forecast"][k],rtol=1.e-5,atol=2.e-7)
            phases.append(dict(cohort=cohort,flights=n,frames=len(grid),vectors=b.size//50,paired=b.size,
                    tight=int((worst<=1.e-5).sum()),exact=int((worst==0).sum()),
                    action=float(trial["thrust"].mean()),peak=float(trial["thrust"].max()),
                    worst=worst.tolist(),median=medians[-1].tolist(),
                    misses=outside.tolist(),flight=(location//len(grid)).tolist(),
                    target=grid[location%len(grid)].tolist(),worst_held=int(50-failed.max()),
                    typical_held=float(np.median(50-failed)),**summary))
    worst=np.max(largest,0)
    total=sum(v["vectors"] for v in phases)
    if (r["paired"]!=50*total or r["vectors"]!=total or r["tight"]!=int((worst<=1.e-5).sum())
          or r["exact"]!=int((worst==0).sum())):
        raise ValueError("Inconsistent pooled estimates")
    return dict(seed=seed,head=expected,weights=identity["final"],case=case,kind=kind,
              exact=r["exact"],tight=r["tight"],vectors=total,paired=r["paired"],cohorts=phases,
              names=report["metrics"],worst=worst.tolist(),source=signature(site/"confirmation.json"))


def impulse(seed,lock,identity):
    output=[]
    for split in ("test","whirl_test"):
        root=(Path("results/controlled_response")/seed/lock["variant"]/
              lock["setup"]["case"]/"cpu/base"/split/"8")
        if not (root/"summary.json").exists():
            return None
        r=load(root/"summary.json")
        if (r["n"]!=16 or r["exposure"]!=8 or r["horizon"]!=30 or r["duplicate_max"]>1.e-6
              or r["flights_sha256"]!=lock["bank_hashes"][split]
              or r["signature"]["final"]!=identity["final"] or r["law"]!=lock["setup"]["law"]):
            raise ValueError("Incompatible impulse suite")
        with np.load(root/"traces.npz") as z:
            values=z["ratio"]
        if values.shape!=(2,16,31) or not np.isfinite(values).all():
            raise ValueError("Corrupt distance ratios")
        for mode,dist in zip(("one_level","different_view"),values):
            output.append(dict(bank=split,change=mode,worst=float(dist[:,-1].max()),
                 median=float(np.median(dist[:,-1])),count=len(dist),peak=float(dist.max()),
                 remaining=int((dist[:,-1]>=1.).sum())))
    return dict(maximum=max(i["worst"] for i in output),results=output)


def export(name,out,original_run="path_moments"):
    if not re.fullmatch("[a-z0-9_]+",name):
        raise ValueError("Use a plain run name")
    title="confirmation" if name=="path_moments" else "confirmation_"+name
    root=Path("results/controlled_confirm")/name
    lock=load(root/"frozen.json")
    variant=lock["variant"]
    key=lock["setup"]["case"]
    kind=lock.get("readout","history")
    if kind not in ("history","nav_history"):
        raise ValueError("Bad readout")
    shared=root.parent/original_run
    other=load(shared/"frozen.json")
    if any(other[k]!=lock[k] for k in ("variant","cohorts","bank_hashes","scale")):
        shared=root
    records=[]
    for seed in map(str,lock["seeds"]):
        site=root/kind/seed/variant/key/"cpu"
        if not (site/"confirmation.json").is_file():
            continue
        base=Path("results/video/p1")/seed/variant
        ledger=load(base/"retention_dev/report.json")
        identity=ledger["signature"]
        ref=np.array(ledger["burn_point"])
        units=np.array(lock["scale"])
        if (identity["profile"]!=lock["setup"]["profile"] or not ledger["locked"] or
                seed=="101" and not np.array_equal(ref,lock["reference"])):
            raise ValueError("Unmatched post-burn measurements")
        policy=read_trial(root,lock,seed,variant,kind,key,ref,units,identity)
        original=read_trial(shared,lock,seed,variant,"base","plain",ref,units,identity)
        history=read_trial(shared if kind=="history" else root,lock,seed,variant,kind,"plain",ref,units,identity)
        ratios=None if original is None else [p[field]/b[field] for p,b in
             zip(policy["cohorts"][:3],original["cohorts"][:3]) for field in ("angle_deg","rgb_mae")]
        stress=impulse(seed,lock,identity)
        records.append(dict(seed=seed,controlled=policy,original=original,history=history,impulse=stress,
                 target=ref.tolist(),accuracy=max(ratios) if ratios else None))
        print(name,seed,"eligible",policy["vectors"],"steady",policy["tight"],
            "accuracy",records[-1]["accuracy"],"impulse",stress and stress["maximum"],flush=True)
    if not records:
        raise ValueError("No complete controlled test runs")
    summary=dict(trial=name,controller=key,readout=kind,file=title,variant=variant,stamp=signature(root/"frozen.json"),
                 seeds=lock["seeds"],units=lock["scale"],cohorts=lock["cohorts"],records=records)
    common=np.max([x["controlled"]["worst"] for x in records],axis=0)
    summary.update(intersection=int((common<=1.e-5).sum()),maximum=common.tolist(),
                   paired=sum(x["controlled"]["paired"] for x in records))
    blob=json.dumps(summary,allow_nan=False,separators=(",",":"))
    out.mkdir(exist_ok=True,parents=True)
    (out/(title+".json")).write_text(blob+"\n",encoding="utf8")
    prefix="window.confirmation=" if title=="confirmation" else "(window.replications??=[]).push("
    suffix=";" if title=="confirmation" else ");"
    (out/(title+".js")).write_text(prefix+blob+suffix+"\n",encoding="utf8")
    with (out/(title+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["seed","cohort","model","metric","pilot scale","burn reference",
                         "median absolute deviation in scales","largest absolute deviation in scales",
                         "within 1e-5 on all frames","observations","out of tolerance",
                         "worst flight (one based)","worst target (zero based)"])
        for item in records:
            for label in ("controlled","original","history"):
                record=item[label]
                if record:
                    for phase in record["cohorts"]:
                        for j,title in enumerate(record["names"]):
                            writer.writerow([item["seed"],phase["cohort"],label,title,summary["units"][j],
                                 item["target"][j],phase["median"][j],phase["worst"][j],
                                 phase["worst"][j]<=1.e-5,phase["vectors"],
                                 phase["misses"][j],phase["flight"][j]+1,phase["target"][j]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="path_moments")
    p.add_argument("--out",type=Path,default=Path("viewer/data/controllers"))
    p.add_argument("--original-run",default="path_moments")
    args=p.parse_args()
    export(args.name,args.out,args.original_run)
