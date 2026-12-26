"""Create a local, server-free viewer using actual single-precision forecast arrays."""

from pathlib import Path
import argparse
import base64
import json

import numpy as np


LABELS={
    "lrt":"Full LST",
    "no_feedback":"Retrained without feedback",
    "empirical":"Empirical burn-in",
    "trajectory":"Real trajectories only",
    "trajectory_empirical":"Real trajectories + empirical targets",
    "no_criticality":"Without criticality training",
    "no_generec":"Without GeneRec and inhibition",
    "no_quadratics":"Without quadratic inputs",
    "current_only":"Current site patch only",
    "teacher":"Teacher forcing only",
    "whole_state":"Whole state token",
    "lrt_context1":"Full LST with one key",
    "lrt_feedback_off":"Full LST, feedback cut at inference",
    "no_burn":"Without burn-in",
    "no_anchor":"Without anchoring",
    "empirical_both":"Empirical burn-in and anchoring",
    "no_history":"Recurrent, one key",
    "no_neighbors":"No neighboring sites",
    "no_settling":"Without GeneRec settling",
    "site_mlp":"Site MLP",
    "no_inhibition":"Without divisive inhibition",
    "no_perturb":"Without perturbations",
    "no_multistep":"One-step training",
    "metrics17":"Original 17 objectives",
    "no_skip":"Without the Euler step",
}


def save_js(path,var,obj):
    tmp=path.with_suffix(".part")
    tmp.write_text(var+"="+json.dumps(obj,separators=(",",":"),allow_nan=False)+";\n",encoding="utf-8")
    tmp.replace(path)


def store(path,index,v):
    v=np.ascontiguousarray(v,dtype="<f4")
    if not np.isfinite(v).all():
        raise ValueError(f"{index} contains nonfinite data")
    data=base64.b64encode(v.tobytes()).decode("ascii")
    out='window.rawFlight("'+index+'","'+data+'");\n'
    if not path.exists() or path.stat().st_size!=len(out) or path.read_bytes()!=out.encode("ascii"):
        path.write_bytes(out.encode("ascii"))


def export(root,out,seeds):
    root,out=Path(root),Path(out)
    ref=np.load(root/"reference.npz")["truth"]
    out.mkdir(parents=True,exist_ok=True)
    n,t,sites=ref.shape
    assert sites==64 and t==6000
    models={}
    for i,x in enumerate(ref):
        key="truth_"+str(i)
        store(out/(key+".js"),key,x)
    for seed in seeds:
        scores={}
        for label,name in LABELS.items():
            folder=root/"runs"/str(seed)/label
            record=folder/"evaluation.json"
            if not record.exists():
                continue
            forecast=np.load(folder/"forecast.npy",mmap_mode="r")
            if not np.isfinite(forecast).all():
                print(f"Skipping nonfinite {seed}/{label}")
                continue
            paths=json.loads(record.read_text(encoding="utf-8"))["per_path"]
            if forecast.shape!=ref.shape or len(paths)!=n:
                raise ValueError(label)
            values=[]
            for i,series in enumerate(forecast):
                key=f"{seed}_{label}_{i}"
                store(out/(key+".js"),key,series)
                score=paths[i]
                values.append(dict(key=key,valid=score["vpt_steps"],energy=score["ke_ratio_all"],
                             spectral=score["spatial_psd_l1"],late=score["ke_ratio_late"]))
            scores[label]=dict(name=name,values=values)
        models[str(seed)]=scores
    for label,name in (("flow","Quadratic field + RK4"),("degree3","Cubic increment")):
        field=root/"polynomial"/(label+".npy")
        if not field.exists():
            continue
        pred=np.load(field)
        values=[]
        entries=(json.loads((root/"polynomial"/"flow.json").read_text()) if label=="flow"
                 else json.loads((root/"polynomial"/"scores.json").read_text())[label])
        for i,x in enumerate(pred):
            key=f"{label}_{i}"
            store(out/(key+".js"),key,x)
            row=entries["per_path"][i]
            values.append(dict(key=key,valid=row["vpt_steps"],energy=row["ke_ratio_all"],
                               spectral=row["spatial_psd_l1"],late=row["ke_ratio_late"]))
        for scores in models.values():
            scores[label]=dict(name=name,values=values)
    save_js(out/"catalog.js","window.lorenz",dict(models=models,n=n,t=t,sites=sites,dt=.02,
            std=(ref.std(axis=(1,2))+1.e-6).tolist()))
    print(f"{n} starts, {t} steps, {sites} sites", {s:len(r) for s,r in models.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("results"))
    ap.add_argument("--out",type=Path,default=Path("viewer/data/lorenz"))
    ap.add_argument("--seeds",type=int,nargs="+",default=[101,202,303])
    args=ap.parse_args()
    export(args.root,args.out,args.seeds)
