"""Apply the pass schedule screen described in docs/flight-protocol.md."""

import argparse
from pathlib import Path
import json
from statistics import mean


def report(folder):
    row={}
    parts=[]
    for name in ("dev","whirl_dev"):
        scores=json.loads((folder/"scores"/(name+".json")).read_text())
        for mode in ("clean","rgb_gap"):
            a=scores[mode]
            row[name+"_"+mode]={k:a[k] for k in
                                 ("rgb_mae","hold_mae","radius_pct","angle_deg")}
            parts.extend((a["rgb_mae"]/.10,a["radius_pct"]/10.,a["angle_deg"]/25.))
    log=json.loads((folder/"training.json").read_text())
    passes=log["settings"]["passes"]
    return dict(passes=passes,executed=2+4*passes,parameters=log["params"],
                elapsed=log["elapsed"],criterion=mean(parts),scores=row)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("results/video_selection"))
    ap.add_argument("--seed",type=int,default=41)
    ap.add_argument("--passes",type=int,nargs="+",default=[0,1,3,6])
    args=ap.parse_args()
    rows=[report(args.root/("p"+str(i))/str(args.seed)/"full") for i in args.passes]
    cutoff=1.03*min(r["criterion"] for r in rows)
    chosen=min(r["passes"] for r in rows if r["criterion"]<=cutoff)
    result=dict(seed=args.seed,rows=rows,cutoff=cutoff,chosen=chosen)
    (args.root/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for r in rows:
        print(f"{r['executed']:2d} blocks | {r['parameters']:,} parameters | "
              f"{r['criterion']:.6f} | {r['elapsed']:.1f} s")
    print(f"Chosen p{chosen} at threshold {cutoff:.6f}")


if __name__=="__main__":
    main()
