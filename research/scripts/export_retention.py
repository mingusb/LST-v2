"""Export measured trajectories with exact float values for the offline lab."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

import numpy as np
from choose_video import report as development
from lrt.kerr.continuity import inspect,related

NAMES={"full":"Joint training","fixed_core":"Lock after first burn","fixed_warm":"Lock after warm burn",
       "fixed_center":"Lock on pilot center","fixed_balanced":"Task-aware burn","fixed_regulated":"Controlled feedback",
       "lagged":"Delayed content","fixed_lagged":"Delayed content + lock",
       "fixed_marginal":"Calibrated attention","fixed_path":"Every-window calibration",
       "tangent":"Pilot derivatives","fixed_tangent":"Pilot derivatives + lock"}
NAMES.update({k.replace("fixed_","closed_"):v+" · RGB locked" for k,v in list(NAMES.items())
              if k.startswith("fixed_") and k!="fixed_core"})
NAMES.update({"original_targets":"Historical targets","no_criticality":"No burn or anchors",
              "no_burn":"Anchors only","no_anchor":"Initial burn only","bands_burn":"Intervals only",
              "point_targets":"Single pilot point","strong_anchor":"Stronger anchors"})
SCENES={"":"Ordinary","whirl_":"Inclined","dense_":"Dense","polar_":"Polar"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path,field,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(field+"="+json.dumps(value,separators=(",",":"),allow_nan=False,ensure_ascii=False)+";\n",
                    encoding="utf-8")


def pack(folder,stage,profile_hash):
    report=read(folder/"report.json")
    params=read(folder.parent/"training.json")
    sig=report["signature"]
    if sig["profile"]!=profile_hash or sig["log"]!=hashlib.sha256((folder.parent/"training.json").read_bytes()).hexdigest():
        raise ValueError(f"Mismatched calibration or training logs at {folder}")
    modes={}
    for mode in ("clean","nav","free"):
        cases=[]
        for kind,label in (SCENES.items() if mode=="clean" else [("","Ordinary")]):
            base=f"{mode}_{kind}{stage}.npz"
            with np.load(folder/("after_burn_"+base)) as pre,np.load(folder/("final_"+base)) as post:
                k=pre["keys"]
                if not np.array_equal(k,post["keys"]):
                    raise ValueError("Timing mismatch")
                for j in np.unique(k[:,0]):
                    take=k[:,0]==j
                    cases.append(dict(name=f"{label} {int(j)+1:02d}",frame=k[take,1].tolist(),
                         length=int(k[take,2][0]),a=pre["values"][take].tolist(),b=post["values"][take].tolist()))
        modes[mode]=cases
        diff=np.vstack([np.subtract(q["a"],q["b"]) for q in cases])
        if int((diff==0).sum())!=report["paired"][mode]["equal_values"]:
            raise ValueError("Mismatch between paired report and observations")
    impulse=folder.parent/("impulse_"+stage)/"summary.json"
    memory=None
    if impulse.is_file():
        memory=read(impulse)
        if memory["checkpoint_sha256"]!=sig["final"] or memory["split"]!=stage:
            raise ValueError(f"Stale impulse measurements {impulse}")
    continuity=[inspect(report)]
    companion=folder.parent/("retention_cuda_dev" if stage=="dev" else "retention_cuda")/"report.json"
    if companion.is_file():
        other=read(companion)
        continuity.append(related(report,other))
    # Raw training probes are stored before each burn optimization step.
    return dict(variant=report["variant"],seed=report["seed"],stage=stage,locked=report["locked"],
                sealed=bool(report.get("sealed",False)),
                point=report["burn_point"],calMean=report["burn_mean"],phases=params["phases"],
                burn=params["burn"]["metrics"],modes=modes,pretrain=bool(params.get("pretraining")),
                paired=report["paired"],shift=report["shift"],weights=report["weights"],
                signature=sig,steps=params["settings"]["steps"],student=params["settings"]["student"],
                impulse=memory,continuity=continuity,
                extra_steps=params["burn"].get("supervised",0),
                stats={k:report["point"][k] for k in ("calibration","clean","nav","free","early","late")})


def export(root,profile,output):
    profile_hash=hashlib.sha256(profile.read_bytes()).hexdigest()
    data=read(profile)
    available=[]
    for stage,kind in (("test","retention"),("dev","retention_dev")):
        for path in sorted(root.glob("*/*/"+kind+"/report.json")):
            folder=path.parent
            if not (folder/"metrics.csv").is_file():
                continue
            arm=folder.parent.name
            seed=folder.parent.parent.name
            if arm not in NAMES:
                continue
            obj=pack(folder,stage,profile_hash)
            key=f"{arm}_{seed}_{stage}"
            save(output/(key+".js"),f'window.probes["{key}"]',obj)
            shutil.copy2(folder/"metrics.csv",output/(key+".csv"))
            scores=folder.parent/"scores"
            task=None
            if all((scores/(s+".json")).is_file() for s in ("dev","whirl_dev")):
                task=development(folder.parent)["criterion"]
            def overview(mode):
                m=obj["stats"][mode]
                maxima=np.asarray(m["per_metric_worst"])
                pair=obj["paired"][mode]
                return dict(exact=m["all_exact"],constant=m["all_constant"],
                    replicate=pair["equal_metrics"],mae=m["mean_abs_scaled"],
                    pilot=m["pilot_mean_abs_scaled"],inside=m["within"]["0.1"],
                    tight=int((maxima<=.00001).sum()),stable=int((maxima<=.1).sum()))
            available.append(dict(stage=stage,variant=arm,label=NAMES[arm],seed=seed,key=key,
                                  task=task,modes={m:overview(m) for m in ("clean","nav","free")}))
    if not available:
        raise FileNotFoundError("Run verify_retention.py first")
    final=Path("results/maintenance/selection.json")
    selection=None
    if final.exists():
        decision=read(final)
        if not decision["preview"] and all(row["profile"]==profile_hash for row in decision["records"]):
            selection={k:decision[k] for k in ("seeds","observed","self_fed","maximum_development")}
    meta=dict(profile={k:data[k] for k in ("names","center","lower","upper","scale")},
              available=available,selection=selection)
    save(output/"manifest.js","window.ledger",meta)
    print("Verified and exported",len(available),"independent measurement sets to",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/video/p1"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--output",type=Path,default=Path("viewer/data/retention"))
    a=p.parse_args()
    export(a.root,a.profile,a.output)
