"""Pair actual test trajectories, summarize ablations and build the public data."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from lrt.kerr.statistics import paired,average_pairs,event_scores
from choose_video import report as dev_report

# Label, unit, digits, prefer higher, grouping, sampling unit
FIELDS={
"image":["Camera RGB","MAE",4,False,"Camera","ordinary flights"],
"radius":["Radial error","%",2,False,"Camera","ordinary flights"],
"bearing":["Bearing error","°",2,False,"Camera","ordinary flights"],
"on_time":["Crossing ±3","%",1,True,"Crossing","plunges"],
"missed":["Missed crossing","%",1,False,"Crossing","plunges"],
"false_crossing":["False crossing","%",1,False,"Crossing","stable orbits"],
"inclined":["Inclined RGB","MAE",4,False,"Camera","inclined flights"],
"gap":["12 images withheld","°",2,False,"Memory","ordinary flights"],
"blind":["12 withheld + instruments","°",2,False,"Memory","ordinary flights"],
"navigation":["Aided bearing","°",2,False,"Memory","ordinary flights"],
"twin":["Before tracker return","°",2,False,"Memory","opposing flight pairs"],
"return":["On tracker return","°",2,False,"Memory","opposing flight pairs"],
"after":["Nine ticks later","°",2,False,"Memory","opposing flight pairs"],
"self":["12 self-fed steps","MAE",4,False,"Camera","ordinary flights"],
"burn":["Ignition error","°",2,False,"Maneuver","eligible orbits"],
"success":["Ignition within 15°","%",1,True,"Maneuver","eligible orbits"],
"clean_burn":["Camera-only ignition","°",2,False,"Maneuver","eligible orbits"],
"gap_burn":["Ignition with images withheld","°",2,False,"Maneuver","eligible orbits"],
"timeout":["Timed out","%",1,False,"Maneuver","eligible orbits"],
"captured":["Entered horizon","%",1,True,"Maneuver","eligible orbits"],
"long":["Long orbit RGB","MAE",4,False,"High rate","long orbits"],
"dense":["Dense RGB","MAE",4,False,"High rate","dense ordinary flights"],
"polar":["Polar RGB","MAE",4,False,"High rate","dense polar flights"],
}
BASELINES={"image":"hold","inclined":"hold_inclined","self":"hold_self",
           "dense":"hold_dense","polar":"hold_polar","long":"hold_long",
           "twin":"chance","after":"chance","burn":"inertial","success":"inertial15"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def put_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(path,mission):
    s=path/"scores"
    trained=read(path/"training.json")
    cfg=trained["settings"]
    name=path.name
    if name!=cfg["variant"] or cfg["seed"]!=int(path.parent.name) or not cfg["matched"]:
        raise ValueError("Unexpected architecture or seed label")
    meta=dict(seed=cfg["seed"],variant=name,steps=cfg["steps"],student=cfg["student"],
              burn=len(trained["burn"]["loss"]),parameters=trained["params"],
              pretrained=bool(trained.get("pretraining")),locked=trained.get("locked",False),
              extra=trained["burn"].get("supervised",0),
              trainable=trained.get("trainable_after_burn",trained["params"]),
              hash=hashlib.sha256((path/"model.pt").read_bytes()).hexdigest(),
              dev=dev_report(path)["criterion"])
    v={}
    reference={}
    with np.load(s/"test_clean.npz") as d:
        v.update(image=d["rgb_mae"],radius=d["radius_pct"],bearing=d["angle_deg"],
                 **event_scores(d["expected"],d["detected"]))
        reference["hold"]=d["hold_mae"]
        meta["orbital_ids"]=np.flatnonzero(d["expected"]<0).tolist()
        meta["plunge_ids"]=np.flatnonzero(d["expected"]>=0).tolist()
    for split,field in (("whirl_test","inclined"),("dense_test","dense"),("polar_test","polar"),("long","long")):
        file=s/f"{split}_clean.npz"
        if file.exists():
            with np.load(file) as d:
                v[field]=d["rgb_mae"]
                reference["hold_"+field]=d["hold_mae"]
    for mode,name2 in (("nav","blind"),("rgb_gap","gap")):
        with np.load(s/("test_"+mode+".npz")) as d:
            v[name2]=d["blind_angle_deg"]
            if mode=="nav":
                v["navigation"]=d["angle_deg"]
    with np.load(s/"twins.npz") as d:
        for key,new in (("t-1","twin"),("t+0","return"),("t+9","after")):
            v[new]=average_pairs(d[key])
        reference["chance"]=np.full_like(v["twin"],90.)
    with np.load(s/"test_free.npz") as d:
        v["self"]=d["rgb_mae"]
        reference["hold_self"]=d["hold_mae"]
    m=mission/"p1"/path.parent.name/path.name
    if (m/"nav.npz").exists():
        for mode,field in (("nav","burn"),("clean","clean_burn"),("rgb_gap","gap_burn")):
            if not (m/f"{mode}.npz").is_file():
                continue
            with np.load(m/f"{mode}.npz") as d:
                if d["flight"].tolist()!=meta["orbital_ids"]:
                    raise ValueError("Eligibility mismatch")
                v[field]=d["error_deg"]
                if mode=="nav":
                    v.update(success=100.*(v[field]<=15.),timeout=d["timeout"]*100.,captured=d["captured"]*100.)
        with np.load(mission/"controls"/"inertial.npz") as d:
            reference["inertial"]=d["error_deg"]
            reference["inertial15"]=100.*(d["error_deg"]<=15.)
    if any(np.asarray(x).ndim!=1 or not np.isfinite(x).all() for x in v.values()):
        raise ArithmeticError("Expected one finite number per independent unit")
    return meta,{k:x.astype(np.float64) for k,x in v.items()},reference


def summarize(root,mission,viewer,output):
    descriptions=read(Path("docs/arms.json"))
    rows=[]
    controls={}
    fitted={}
    units={}
    hashes={}
    for variant in descriptions:
        for path in sorted(root.glob("*/"+variant)):
            if not all((path/"scores"/(part+".json")).exists() for part in
                        ("test","whirl_test","twins","dev","whirl_dev")):
                continue
            m,values,reference=collect(path,mission)
            for key in ("orbital_ids","plunge_ids"):
                ids=m.pop(key)
                if ids!=units.setdefault(key,ids):
                    raise ValueError(f"Flight order mismatch {path}")
            if m["hash"] in hashes:
                raise ValueError(f"Duplicate checkpoint {path} = {hashes[m['hash']]}")
            hashes[m["hash"]]=str(path)
            for key,x in reference.items():
                if not np.allclose(controls.setdefault(key,x),x,rtol=2.e-5,atol=2.e-6):
                    raise ValueError(f"Baseline mismatch at {path} for {key}")
            fitted.setdefault(variant,{})[m["seed"]]=values
            rows.append((m,values))
    if "full" not in fitted:
        raise FileNotFoundError("No complete baseline score")
    reports={}
    flat=[]
    for variant,runs in fitted.items():
        report=reports[variant]=dict(name=descriptions[variant][0],seeds=sorted(runs),metrics={})
        for k in FIELDS:
            seeds=[s for s,v in runs.items() if k in v and s in fitted["full"] and k in fitted["full"][s]]
            if not seeds:
                continue
            x=np.stack([runs[s][k] for s in seeds])
            base=np.stack([fitted["full"][s][k] for s in seeds])
            v=dict(mean=float(x.mean()),sd=float(np.std(x.mean(1),ddof=1)) if len(x)>1 else None,
                   seeds=seeds,by_seed=x.mean(1).tolist(),reference_mean=float(base.mean()),
                   delta=asdict(paired(x,base)))
            if k in BASELINES:
                target=controls[BASELINES[k]]
                v["simple"]=dict(name=BASELINES[k],mean=float(target.mean()),
                                 delta=asdict(paired(x,np.broadcast_to(target,x.shape))))
            report["metrics"][k]=v
            delta=v["delta"]
            flat.append(dict(variant=variant,metric=k,unit=FIELDS[k][1],mean=v["mean"],
                             seed_sd=v["sd"],seed_ids=" ".join(map(str,seeds)),flights=delta["flights"],
                             paired_full=v["reference_mean"],delta=delta["difference"],
                             low=delta["low"],high=delta["high"],sd_delta=delta["sd_across_seeds"]))
        meta=[m for m,v in rows if m["variant"]==variant]
        report["dev"]=mean(m["dev"] for m in meta)
        report["params"]=meta[0]["parameters"]
    output.mkdir(parents=True,exist_ok=True)
    write(output/"summary.json",reports)
    put_csv(output/"paired.csv",flat)
    # The flight command and the number of calibration iterations both
    # have the internal key 'burn'. Do not let one overwrite the other.
    per_seed=[]
    labels={"burn":"ignition_deg","gap_burn":"blackout_ignition_deg",
            "clean_burn":"camera_ignition_deg"}
    for m,v in rows:
        row={("burn_steps" if k=="burn" else k):value for k,value in m.items()}
        for k in FIELDS:
            key=labels.get(k,k)
            if key in row:
                raise ValueError(f"Study column already occupied: {key}")
            row[key]=float(v[k].mean()) if k in v else None
        per_seed.append(row)
    put_csv(output/"per_seed.csv",per_seed)
    def sample(values):
        return {k:np.asarray(v,dtype=float).round(8).tolist() for k,v in values.items()}
    data=dict(fields=FIELDS,description=descriptions,reference=sample(controls),baselines=BASELINES,
              units=units,summary=reports,models=[dict(**m,trials=sample(v)) for m,v in rows])
    if (mission/"mission.json").exists():
        p=read(mission/"mission.json")["policies"]
        data["maneuver"]={k.split("/")[-1]:v for k,v in p.items() if k.startswith("controls/")}
    viewer.mkdir(exist_ok=True,parents=True)
    raw=json.dumps(data,allow_nan=False,separators=(",",":"),ensure_ascii=False)
    (viewer/"study.js").write_text("window.ablationStudy="+raw+";\n",encoding="utf-8")
    for item in ("paired.csv","per_seed.csv"):
        (viewer/item).write_bytes((output/item).read_bytes())
    print(len(rows),"fitted models,",len(reports),"conditions,",len(flat),"paired outcomes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/video/p1"))
    parser.add_argument("--mission",type=Path,default=Path("results/mission/test"))
    parser.add_argument("--viewer",type=Path,default=Path("viewer/data"))
    parser.add_argument("--out",type=Path,default=Path("results/flight_study"))
    a=parser.parse_args()
    summarize(a.root,a.mission,a.viewer,a.out)
