"""Count departures from pilot intervals and from per-fit operating points.

Read archived measurement arrays only. The model, simulation and fitted
readout are never loaded. All three fits share the same input sequences.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
POLICY="path_moments"
FITS=("101","202","303")
EPS=1e-5
PROFILE=ROOT/"results/video_calibration/p1/profile.json"
BOARD=ROOT/"viewer/data/controllers"
RUN=ROOT/"results/controlled_confirm"/POLICY


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def archives(record,freeze,source,ref,scale):
    seed=str(record["seed"])
    if source=="camera":
        raws=record["reserve"]["source"]
        folder=ROOT/"results/fresh_camera"/POLICY/seed/"reserve"
        paths=[folder/f"{n:04d}.npz" for n in (0,32,64)]
        if len(raws)!=len(paths):
            raise ValueError("Expected three batches of 32 trajectories")
    else:
        folder=RUN/freeze.get("readout","history")/seed/freeze["variant"]/freeze["setup"]["case"]/"cpu"
        paths=[folder/s.replace(":","_")/"all.npz" for s in freeze["cohorts"]]
        raws=[read(p.with_name("full.json"))["archive"] for p in paths]
    for f,signature in zip(paths,raws):
        if digest(f)!=signature:
            raise ValueError("Changed trajectory archive "+f.name)
        with np.load(f,allow_pickle=False) as z:
            if source=="camera":
                header=read(f.with_suffix(".json"))["header"]
                if (header["method"]!="reserve" or str(header["seed"])!=seed or
                    not np.array_equal(header["point"],ref) or not np.array_equal(header["scale"],scale)):
                    raise ValueError("Unmatched retry run")
            elif not (np.array_equal(z["actual_reference"],ref) and np.array_equal(z["scale"],scale)):
                raise ValueError("Unmatched mixed conditions")
            raw=z["values"]
            if (not np.array_equal(raw,z["burn"]) or not np.isfinite(raw).all()
                    or raw.ndim!=3 or raw.shape[-1]!=50):
                raise ValueError("Unmatched measurements")
            frames=z["frames"]
            if (frames.shape!=raw.shape[:2] or frames.shape[1]<2 or
                    not np.all(np.diff(frames,axis=1)==1)):
                raise ValueError("Missing time step in saved sequence")
            yield f,raw.astype(float),frames


def blocks(record,freeze,source,ref,scale):
    for _,raw,_ in archives(record,freeze,source,ref,scale):
        yield raw.reshape(-1,50)


def score(x,ref,scale,lo,hi):
    """All bounds are inclusive. Pilot bounds are absolute and stay fixed."""
    if not (np.isfinite(x).all() and x.ndim==2 and x.shape[1]==50 and len(x)>0):
        raise ValueError("Bad archive dimensions or nonfinite measurement")
    if any(a.shape!=(50,) or not np.isfinite(a).all() for a in (ref,scale,lo,hi)):
        raise ValueError("Bad calibration row")
    if np.any(scale<=0) or np.any(hi<lo):
        raise ValueError("Unordered bounds or invalid scale")
    delta=np.abs((x-ref)/scale)
    outside=(x<lo)|(x>hi)
    return dict(n=len(x),worst=delta.max(0).tolist(),misses=(delta>EPS).sum(0).tolist(),
                outside=outside.sum(0).tolist(),below=(x<lo).sum(0).tolist(),above=(x>hi).sum(0).tolist(),
                point=ref.tolist(),minimum=x.min(0).tolist(),maximum=x.max(0).tolist())


def produce():
    pilot=read(PROFILE)
    freeze=read(RUN/"frozen.json")
    rows=[r for r in read(BOARD/"fresh.json")["results"] if r["name"]==POLICY]
    mixed=read(BOARD/"confirmation.json")["records"]
    lo,hi,scale=[np.asarray(pilot[k],dtype=float) for k in ("lower","upper","scale")]
    if digest(PROFILE)!=freeze["setup"]["profile"] or not np.array_equal(freeze["scale"],scale):
        raise ValueError("Changed calibration")
    out=dict(policy=POLICY,tolerance=EPS,profile=digest(PROFILE),names=pilot["names"],
             lower=lo.tolist(),upper=hi.tolist(),scale=scale.tolist())
    for key,runs,arm,size in (("camera",rows,"reserve",3840),("mixed",mixed,"controlled",6960)):
        results={}
        for record in runs:
            seed=str(record["seed"])
            first=next(r for r in rows if str(r["seed"])==seed)
            ref=np.asarray(first["point"],dtype=float)
            x=np.vstack(list(blocks(record,freeze,key,ref,scale)))
            r=score(x,ref,scale,lo,hi)
            if r["n"]!=size or not np.array_equal(r["worst"],record[arm]["worst"]):
                raise ValueError("Worst departure disagrees with published data")
            results[seed]=r
        if tuple(sorted(results))!=FITS or len(runs)!=3:
            raise ValueError("Missing or repeated fit")
        out[key]=results
    return out


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out",type=Path,default=BOARD/"zones.json")
    opt=args.parse_args()
    data=produce()
    for key in ("camera","mixed"):
        for field in ("misses","outside"):
            failed=np.array([r[field] for r in data[key].values()])>0
            print(key,field,"passed per fit",(~failed).sum(1),"failed any",
                  (np.where(failed.any(0))[0]+1).tolist(),"failed all",
                  (np.where(failed.all(0))[0]+1).tolist())
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")


if __name__=="__main__":
    main()
