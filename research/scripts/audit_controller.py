"""Independent full-trajectory audits for a fixed deployment law.

Each checkpoint sees one batch of identically ordered camera streams.
No trajectory or step subsampling. A score is a failure when the worst
absolute discrepancy exceeds the predeclared numerical threshold.
"""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from control_drive import decode,digest
from compare_targets import target_comparison
from control_readout import load_adapter,canonical
from control_path import CASES,deviations,packets,source
from lrt.criticality import METRIC_NAMES
from lrt.kerr.assessment import metrics,summarize
from lrt.kerr.affine_replay import inspect_stream
from lrt.kerr.corpus import load_bank
from lrt.kerr.deployment import controlled,rollout,verify
from lrt.kerr.retention import compare_observations,compare_weights,assert_lock
from lrt.kerr.sensors import PIXELS,POSE,SMALL
from lrt.kerr.training import dump


def sha(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def member_probes(policy,entries,records,reference):
    samples=[]
    for j,trajectory in enumerate(records):
        part={k:v[j:j+1] for k,v in entries.items()}
        measurements=verify(policy,part,trajectory,reference[j:j+1])
        samples.append(measurements)
    return {k:np.stack([s[k] for s in samples]) for k in samples[0]}


@torch.no_grad()
def measure(policy,law,x,truth,bank,mode,analytic=False):
    prefix=10 if mode=="free" else None
    stop=x.shape[1]+1
    cut=(prefix or 8)-1
    data,probes=rollout(policy,x,law,feedback_after=prefix,every=1,all_members=True)
    check=inspect_stream if analytic else member_probes
    evidence=check(policy,data,probes,truth)
    if not np.array_equal(evidence["frames"],np.broadcast_to(
            np.arange(cut+1,stop),(len(x),stop-1-cut))):
        raise ArithmeticError("An eligible frame was skipped")
    y=data["output"]
    arrays=metrics(y,x,bank)
    task,paths=summarize({k:v[:,cut:] for k,v in arrays.items()},None if prefix else x[:,cut:,PIXELS]==0)
    output={**evidence,**paths,"thrust":data["correction"][:,cut-7:].cpu().numpy(),
        "gate":data["gate"][:,cut-7:].cpu().numpy(),"arrival":data["innovation"][:,cut-7:].cpu().numpy(),
        "pose":y[:,:,:POSE].cpu().numpy()}
    if "warmup" in data:
        output["warmup"]=data["warmup"].cpu().numpy()
    proof={k:sha(v) for k,v in data.items() if k!="output"}
    proof.update(rgb=sha(y[:,:,SMALL:]),thumbnail=sha(y[:,:,POSE:SMALL]),pose=sha(y[:,:,:POSE]))
    return proof,task,output


def flatten(z):
    return z.reshape(-1,z.shape[-1])


def conduct(a,models,meta,point,scale,spec,law,name,root,profile):
    split,n,mode=spec.split(":")
    n=int(n)
    bank_path=a.data/(split+".npz")
    policy0,policy1,goal,motion=models
    identifier=dict(split=split,count=n,mode=mode,bank=digest(bank_path),spec=asdict(law),
            device=a.device,dtype="float32",torch=str(torch.__version__),weights=meta,version=1)
    if a.analytic:
        identifier["method"]="affine replay with AD verification at endpoints"
    directory=root/spec.replace(":","_")
    log=directory/"full.json"
    store=directory/"all.npz"
    directory.mkdir(exist_ok=True,parents=True)
    if log.exists() and store.exists() and not a.refresh:
        old=decode(log)
        old["experiment"]["spec"]=canonical(old["experiment"]["spec"])
        if (old["experiment"]!=identifier or old["archive"]!=digest(store) or
                not np.array_equal(old["requested"],goal) or not np.array_equal(old["reference"],point) or
                not np.array_equal(old["scale"],scale)):
            raise ValueError("Stale deployment proof")
        print(name,spec,"verified existing files",flush=True)
        return old
    bank=load_bank(bank_path,a.device)
    x,part,truth=packets(bank,mode,n)
    del bank
    stages=[]
    projections=[]
    hashes=[]
    tasks=[]
    t0=time.perf_counter()
    for policy in (policy0,policy1):
        if hasattr(policy,"alignment"):
            policy.alignment.reset()
        evidence,score,data=measure(policy,law,x,truth,part,mode,a.analytic)
        if hasattr(policy,"alignment"):
            projections.append(policy.alignment.report())
        stages.append(data)
        hashes.append(evidence)
        tasks.append(score)
        print(name,spec,"after burn" if len(stages)==1 else "deployed",round(time.perf_counter()-t0,1),
           "seconds",len(flatten(data["values"])),"observations",flush=True)
    paired=compare_observations(*(flatten(d["values"]) for d in stages))
    if paired["equal_metrics"]!=50:
        raise AssertionError("Paired replay failure")
    if any((hashes[0][k]==hashes[1][k])==(k=="pose") for k in hashes[0]):
        raise AssertionError("Expected the hidden path, actions, thumbnails, RGB to coincide and pose to change")
    after,final=stages
    values=final["values"]
    alt=values.copy()
    alt[:,:,42]=final["original_displacement"]
    gap=deviations(values,point,scale)
    selected=deviations(values,goal,scale)
    primary=deviations(alt,point,scale)
    original=np.asarray(profile["center"])
    report=dict(experiment=identifier,motion=motion,reference=point.tolist(),requested=goal.tolist(),
          pilot_point=original.tolist(),scale=scale.tolist(),paired=paired,metrics=METRIC_NAMES,
          forecast=tasks[-1],post_burn_forecast=tasks[0],hashes=hashes,operating=gap,
          stationary=selected,reference_coupler=primary,pilot=deviations(values,original,scale),
          average_drive=float(final["thrust"].mean()),largest_drive=float(final["thrust"].max()),
          average_gate=float(final["gate"].mean()),average_arrival=float(final["arrival"].mean()),
          hidden_replay=max(float(d["replay"].max()) for d in stages),
          unrounded_thumbnail_mae=float(final["outcome_mae"].mean()))
    if projections:
        if len(projections)!=2 or projections[0]!=projections[1]:
            raise AssertionError("Projection choices changed after burn")
        report["projection"]=projections[-1]
    if "warmup" in final:
        report["warmup_max"]=float(final["warmup"].max())
    tmp=store.with_suffix(".part.npz")
    np.savez_compressed(tmp,**final,burn=after["values"],burn_pose=after["pose"],
            actual_reference=point,requested=goal,scale=scale,names=METRIC_NAMES)
    tmp.replace(store)
    report["archive"]=digest(store)
    dump(log,report)
    print(name,spec,paired["equal_values"],"paired. Fixed",gap["exact"],"tight",gap["tight"],
        "original response",primary["tight"],"mean %.4f, bearing %.2f, RGB %.5f"%(
            gap["mae"],tasks[1]["angle_deg"],tasks[1]["rgb_mae"]),flush=True)
    return report


def combined(rows,root,title):
    sets=list(rows.values())
    worst=np.max([row["operating"]["worst"] for row in sets],0)
    counter=np.max([row["reference_coupler"]["worst"] for row in sets],0)
    stats=dict(name=title,scenes=list(rows),vectors=sum(x["operating"]["n"] for x in sets),
         paired=sum(x["paired"]["equal_values"] for x in sets),exact=int((worst==0.).sum()),
         tight=int((worst<=1.e-5).sum()),near=int((worst<=.1).sum()),
         unchanged_coupler=int((counter<=1.e-5).sum()),
         tight_rows=[j+1 for j,x in enumerate(worst) if x<=1.e-5],worst=worst.tolist(),
         physical_max=max(x["hidden_replay"] for x in sets),summary=rows)
    compared=target_comparison(sets)
    if compared["changed"]:
        stats["proposed_target"]=compared
        print("Original and proposed target counts",stats["tight"],compared["tight"],
              "rows with a new target",compared["changed"],flush=True)
    dump(root/(title+".json"),stats)
    with (root/(title+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        write=csv.writer(f)
        write.writerow(["Diagnostic","Fixed measurement","Scale","Largest departure in scales",
                        "Original coupler maximum",*rows.keys(),
                        *(["Proposed target","Largest deviation from proposed target"] if compared["changed"] else [])])
        for j,label in enumerate(METRIC_NAMES):
            write.writerow([label,sets[0]["reference"][j],sets[0]["scale"][j],worst[j],counter[j],
                           *(r["operating"]["worst"][j] for r in sets),
                           *([compared["requested"][j],compared["worst"][j]] if compared["changed"] else [])])
    print(title,"over",stats["vectors"],"vectors",stats["exact"],stats["tight"],stats["near"],flush=True)


def run(a):
    inputs=[]
    for ck in ("after_burn.pt","model.pt"):
        inputs.append(source(a.folder,a.profile,a.device,ck,refit=a.refit))
    first,last=inputs
    if first[1]!=last[1] or first[4]!=last[4] or not np.array_equal(first[2],last[2]):
        raise ValueError("Unpaired calibration or model")
    cfg,point,scale,meta=first[1:]
    assert_lock(compare_weights(first[0],last[0]))
    profile=decode(a.profile)
    if a.refit and len(a.cases)!=1:
        raise ValueError("Refit and verify a single controller at a time")
    if a.output is None:
        a.output=Path("results/controlled_refit" if a.refit else "results/controlled")
        if cfg.objective_set!="all50":
            a.output=a.output/cfg.objective_set
    for name in a.cases:
        root=a.output/str(cfg.seed)/cfg.variant/name/a.device
        law=CASES[name]
        burn,goal,motion=controlled(first[0],point,scale,law)
        final,other,_=controlled(last[0],point,scale,law)
        if a.refit:
            meta=load_adapter(final.model,a.refit,meta,law,name,policy=final)
            assert_lock(compare_weights(burn.model,final.model))
        if not np.array_equal(goal,other):
            raise ArithmeticError("The requested setpoint changed after burn")
        models=(burn,final,goal,motion)
        records={}
        for spec in a.scenes:
            records[spec]=conduct(a,models,meta,point,scale,spec,law,name,root,profile)
        combined(records,root,a.title)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--output",type=Path)
    p.add_argument("--refit",type=Path)
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=["two_size_shape"])
    p.add_argument("--title",default="development")
    p.add_argument("--scenes",nargs="+",default=["calibration:8:clean","dev:16:clean","dev:16:nav","dev:16:free"])
    p.add_argument("--device",default="cuda")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--analytic",action="store_true",help="Verified fast path for affine delayed layers")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(a)
