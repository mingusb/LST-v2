"""Check whether the original measured burn-in points can recur at adjacent times."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from lrt.kerr.stationarity import feasibility,excluded


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def assess(name,seed,point,scale,width,*,source,index=None):
    if (len(point)!=50 or len(scale)!=50 or not np.isfinite(point).all() or
            not np.isfinite(scale).all() or min(scale)<=0):
        raise ValueError("Invalid calibration vector")
    row=dict(variant=name,seed=seed,source=source,index=index,energy=point[23],inhibition=point[44],
             turn=point[46],target_jerk=point[29],tolerance=1.e-5)
    try:
        result=feasibility(point,scale,width)
    except ValueError as error:
        return dict(row,excluded=False,reason=str(error))
    return dict(row,**{k:v for k,v in result.items() if k!="target_jerk"},
                excluded=excluded(point,scale,1.e-5,width),
                gap_in_scales=result["closest"]/scale[29])


def table(a):
    p=read(a.profile)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    digest=sha(a.profile)
    def row(name,seed,point,key,index=None):
        return assess(name,seed,point,p["scale"],p["width"],source=key,index=index)
    rows=[row("pilot",None,p["center"],digest)]
    for path in sorted(a.root.glob("*/*/retention_dev/report.json")):
        q=read(path)
        s=q["signature"]
        if s["profile"]!=digest or s["version"]!=2:
            raise ValueError("Changed profile or instrumentation in "+str(path))
        fixed=read(path.with_name("setpoint.json"))
        root=path.parents[1]
        file=root/"after_burn.pt"
        if s.get("reconstructed_core",False):
            file=root/"reproduction"/"after_burn.pt"
            if q["seed"]==101 and q["variant"]=="full" and not file.exists():
                file=root.parent/"fixed_core"/"after_burn.pt"
        if sha(root/"training.json")!=s["log"] or sha(root/"model.pt")!=s["final"]:
            raise ValueError("Changed training archive")
        if (fixed["checkpoint"]!=s["after_burn"] or fixed["point"]!=q["burn_point"] or
            sha(file)!=s["after_burn"]):
            raise ValueError("Calibration, burn checkpoint or audit mismatch")
        if str(q["seed"])!=path.parents[2].name or q["variant"]!=path.parents[1].name:
            raise ValueError("Incorrect model identity")
        result=row(q["variant"],q["seed"],fixed["point"],s["after_burn"],fixed["index"])
        result["reconstructed_core"]=s.get("reconstructed_core",False)
        rows.append(result)
    n=sum(v.get("excluded",False) for v in rows[1:])
    report=dict(profile=digest,width=p["width"],scale=p["scale"],total=len(rows)-1,excluded=n,
           tolerance=1.e-5,pilot=rows[0],models=rows[1:])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".pending")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(a.out)
    a.site.mkdir(parents=True,exist_ok=True)
    with (a.site/"repeatability.csv").open("w",encoding="utf-8-sig",newline="") as csvfile:
        writer=csv.writer(csvfile)
        writer.writerow(["Variant","Training seed","Reference index","Energy ratio 24","Variance error 45",
            "Turning 47","Requested jerk 30","Allowed low-low","Allowed low-high","Allowed high-low",
            "Allowed high-high","Nearest gap in scales","Excluded within 0.00001 scales",
            "Largest tested exclusion","Checkpoint or pilot SHA256"])
        for v in rows:
            writer.writerow([v["variant"],v["seed"],v["index"],v["energy"],v["inhibition"],v["turn"],
                v["target_jerk"],*v.get("implied_jerks",[""]*4),v.get("gap_in_scales"),
                v["excluded"],v.get("excluded_up_to"),v["source"]])
    (a.site/"repeatability.js").write_text("window.repeatability="+json.dumps(report,allow_nan=False,
                     separators=(",",":"))+";\n",encoding="utf8")
    print(n,"of",len(rows)-1,"trained operating points excluded over two successive frames at 1e-5")
    for v in rows:
        if v["variant"] in ("pilot","closed_tangent","closed_path","full") or not v["excluded"]:
            print(v["seed"],v["variant"],"closest Δ",round(v.get("closest",0.),7),
                  "excluded through",v.get("excluded_up_to"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/video/p1"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--out",type=Path,default=Path("results/maintenance/repeatability.json"))
    p.add_argument("--site",type=Path,default=Path("viewer/data/controllers"))
    table(p.parse_args())
