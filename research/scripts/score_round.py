"""Compare a visible luminous limb against the independent radial capture cone.

This is a strictly post-hoc evaluation. In a visible-light simulation the
edge can be obscured or too faint, or a few pixels outside the vacuum
critical curve. Use only the true camera for the selection of directions.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from score_limb import read,measure,compare
from lrt.kerr.umbra import pixels
from lrt.kerr.training import dump


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run(args):
    folder=args.folder
    source=args.source
    config=json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if config["spin"]!=0. or config["origin"]!="radial Schwarzschild geodesic":
        raise ValueError("A radial Schwarzschild control is required")
    end=config["heading_change"]
    width=config["width"]
    outputs=["raw","phase","estimated_camera"]
    source_paths={v:folder/(v+".mp4") for v in outputs}
    if any(json.loads((folder/(v+".json")).read_text(encoding="utf-8"))["source"]!=str(source)
           for v in ("phase","raw")):
        raise ValueError("Wrong camera source")
    with np.load(source.with_suffix(".npz")) as states:
        if np.any(states["yaw"][0,:end]) or np.any(states["pitch"][0,:end]):
            raise ValueError("Aiming changed before the designated pan")
        r=torch.from_numpy(states["pose"][0,:end,0])
    expected=pixels(r,config["release"],width,config["fov"]).numpy()
    records=[]
    streams={k:read(v) for k,v in source_paths.items()}
    origin=read(source)
    prev=next(origin)
    if prev.shape!=(width//2,width,3):
        raise ValueError("Wrong source dimensions")
    try:
        for i in range(1,end):
            true=next(origin)
            pictures={k:next(s) for k,s in streams.items()}
            if any(fr.shape!=true.shape for fr in pictures.values()):
                raise ValueError("Mismatched render resolution")
            ref=SimpleNamespace(x=32.,y=16.,r=expected[i]*64./width)
            boundary,angles,tol=measure(true,ref,bearings=args.rays)
            visible=np.isfinite(boundary)&(np.abs(boundary-expected[i])<=.035*expected[i])
            boundary[~visible]=np.nan
            d=boundary[visible]-expected[i]
            row=dict(target_frame=i,expected_px=float(expected[i]),
                     usable=int(visible.sum()),total=len(angles),
                     camera_offset_px=float(np.mean(d)) if len(d) else None,
                     camera_dispersion_px=float(np.std(d)) if len(d) else None)
            if visible.sum()>=args.rays//4:
                for name,pic in {"hold":prev,**pictures}.items():
                    limb,_,_=measure(pic,ref,bearings=args.rays)
                    score=compare(boundary,limb,angles,tol)
                    good=visible&np.isfinite(limb)
                    row[name+"_usable"]=score["matched"]
                    row[name+"_penalty"]=score["mean_px"]
                    row[name+"_rms"]=score["rms_shape_px"]
                    row[name+"_bias"]=float(np.mean(limb[good]-expected[i])) if good.any() else None
            records.append(row)
            prev=true
            if i%40==0:
                print(i,end-1,"frames",flush=True)
    finally:
        origin.close()
        for s in streams.values():
            s.close()
    selected=[r for r in records if "raw_usable" in r]
    if not selected:
        raise ValueError("No usable measurements")
    def mean(key):
        vals=[r[key] for r in selected if r[key] is not None]
        return float(np.mean(vals)) if vals else None
    total=sum(r["usable"] for r in selected)
    summary=dict(width=width,targets=end-1,scored=len(selected),bearings=args.rays,
                 usable=total,coverage=sum(r["usable"] for r in records)/(args.rays*len(records)),
                 camera_offset=mean("camera_offset_px"),camera_dispersion=mean("camera_dispersion_px"))
    for name in ["hold",*outputs]:
        summary[name]=dict(coverage=sum(r[name+"_usable"] for r in selected)/total,
                  penalty=mean(name+"_penalty"),rms=mean(name+"_rms"),bias=mean(name+"_bias"),
                  frames_with_shape=sum(r[name+"_rms"] is not None for r in selected))
    report=dict(summary=summary,records=records,
           sha256={k:fingerprint(p) for k,p in {"truth":source,**source_paths}.items()})
    dump(folder/"geometry.json",report)
    with (folder/"geometry.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(records)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("movies/round"))
    p.add_argument("--source",type=Path,default=Path("movies/umbra.mp4"))
    p.add_argument("--rays",type=int,default=360)
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args)
