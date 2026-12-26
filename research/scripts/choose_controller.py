"""Rank the development runs before loading any held-out deployment report."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

from choose_video import report as score

ARMS=("full","fixed_core","fixed_warm","fixed_center","fixed_balanced","fixed_regulated",
      "closed_regulated","lagged","fixed_lagged","closed_lagged","fixed_marginal",
      "closed_marginal","fixed_path","closed_path","tangent","fixed_tangent","closed_tangent")
SEEDS=(101,202,303)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(folder):
    path=folder/"retention_dev/report.json"
    r=read(path)
    m=r["point"]["clean"]
    if (r["signature"]["final"]!=digest(folder/"model.pt")
            or r["signature"]["log"]!=digest(folder/"training.json")
            or r["variant"]!=folder.name or str(r["seed"])!=folder.parent.name):
        raise ValueError(f"Stale development measurements at {folder}")
    pair=r["paired"]
    checks={k:pair[k]["equal_values"]==pair[k]["values"] for k in pair}
    if not m["samples"] or not all(pair[k]["values"]>0 for k in pair):
        raise ArithmeticError("Empty audit")
    worst=np.asarray(m["per_metric_worst"])
    return dict(variant=r["variant"],seed=r["seed"],development=score(folder)["criterion"],
        locked=bool(r["locked"]),sealed=bool(r.get("sealed",False)),
        paired=all(checks[k] for k in ("teacher","student","clean","nav")),
        recursive=checks["free"],constant=m["all_constant"],exact=m["all_exact"],
        within_1e_minus_5=int((worst<=.00001).sum()),within_01=int((worst<=.1).sum()),
        share_01=m["within"]["0.1"],to_burn=m["mean_abs_scaled"],
        to_goal=m["pilot_mean_abs_scaled"],coverage=m["pilot_band_fraction"],
        exposure_shift=r["shift"]["average_flight_absolute_shift"],
        checkpoint=r["signature"]["final"],audit=digest(path),profile=r["signature"]["profile"])


def rank(rows,seeds):
    reports={}
    if len({r["profile"] for r in rows})!=1:
        raise ValueError("A single pilot is required")
    keys={(r["variant"],r["seed"]) for r in rows}
    if len(keys)!=len(rows):
        raise ValueError("Duplicate variant and seed")
    for name in dict.fromkeys(r["variant"] for r in rows):
        runs=[r for r in rows if r["variant"]==name]
        if sorted(r["seed"] for r in runs)!=sorted(seeds):
            raise ValueError("Use the same independent seeds in every mean")
        v={metric:float(np.mean([r[metric] for r in runs])) for metric in
           ("development","share_01","to_burn","to_goal","coverage","exposure_shift")}
        v.update({key:all(r[key] for r in runs) for key in ("locked","sealed","paired","recursive")})
        for key in ("constant","exact","within_1e_minus_5","within_01"):
            v[key+"_minimum"]=min(r[key] for r in runs)
        reports[name]=v
    limit=reports["full"]["development"]*1.10
    def choose(autonomous):
        eligible=[]
        for name,r in reports.items():
            if not (r["locked"] and r["paired"] and r["development"]<=limit):
                continue
            if autonomous and not (r["sealed"] and r["recursive"]):
                continue
            eligible.append(name)
        # Closed and open readouts can have identical dynamics. Break any
        # exact tie with the development task score and then the variant ID.
        eligible.sort(key=lambda k:(reports[k]["to_burn"],reports[k]["development"],k))
        return eligible
    return dict(seeds=list(seeds),maximum_development=limit,observed=choose(False),
                self_fed=choose(True),summary=reports,records=rows)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path("results/video/p1"))
    a.add_argument("--out",type=Path,default=Path("results/maintenance"))
    a.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    a.add_argument("--variants",nargs="+",default=list(ARMS))
    a.add_argument("--preview",action="store_true",help="Allow an incomplete list, with a separate output path")
    args=a.parse_args()
    if not args.preview and (set(args.seeds)!=set(SEEDS) or set(args.variants)!=set(ARMS)):
        raise ValueError("Use --preview for a subset")
    if "full" not in args.variants:
        raise ValueError("Development limit uses full")
    rows=[]
    for variant in args.variants:
        paths=[args.root/str(s)/variant for s in args.seeds]
        needed=["retention_dev/report.json","scores/dev.json","scores/whirl_dev.json"]
        if args.preview and any(not (p/f).exists() for p in paths for f in needed):
            continue
        rows.extend(map(measure,paths))
    decision=rank(rows,args.seeds)
    decision["preview"]=args.preview
    args.out.mkdir(exist_ok=True,parents=True)
    stem="preview" if args.preview else "selection"
    out=args.out/(stem+".json")
    raw=json.dumps(decision,allow_nan=False,indent=2)
    if out.exists() and not args.preview and read(out)!=decision:
        raise ValueError("A different selection has already been recorded")
    out.write_text(raw,encoding="utf-8")
    with (args.out/(stem+".csv")).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Development only",len(rows),"runs")
    for k in ("observed","self_fed"):
        print(k,decision[k])


if __name__=="__main__":
    main()
