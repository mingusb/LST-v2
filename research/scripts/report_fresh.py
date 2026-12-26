"""Recompute the prespecified clean-camera comparison from raw paired traces.

One row is an entire flight. A rare outlier is never averaged away in a
strict score. Repeated training seeds share the same inputs. They are
reported separately and never counted as extra independent flights.
"""
import argparse
import csv
from pathlib import Path
import json

import numpy as np

from fresh_camera import LOCK,OUT,PROTOCOL,ROOT,SOURCE,verify_data,output_root
from report_confirmation import load,signature,verify_head

STATS=("angle_deg","rgb_mae","radius_pct","hold_mae")
TOL=PROTOCOL["tolerance"]


def deviations(values,post,point,scale,frames):
    if (values.shape!=post.shape or values.shape!=(len(values),40,50)
            or not np.array_equal(values,post) or not np.isfinite(values).all()
            or point.shape!=(50,) or not np.isfinite(point).all()
            or scale.shape!=(50,) or not np.isfinite(scale).all() or (scale<=0.).any()
            or not np.array_equal(frames,np.broadcast_to(np.arange(8,48),values.shape[:2]))):
        raise ValueError("Incomplete, nonfinite or unpaired camera observations")
    return np.abs((values.astype(np.float64)-point)/scale)


def scan(errors):
    worst=errors.max(axis=(0,1))
    location=errors.reshape(-1,50).argmax(axis=0)
    outside=(errors>TOL).sum(axis=(0,1))
    flights=(errors>TOL).any(1).sum(0)
    keep=(errors<=TOL).sum(-1)
    return dict(n=len(errors),positions=int(keep.size),equal=int(errors.size),
        worst=worst.tolist(),misses=outside.tolist(),flights=flights.tolist(),
        max_row=(location//errors.shape[1]).tolist(),max_frame=(location%errors.shape[1]+8).tolist(),
        exact=int((worst==0.).sum()),steady=int((worst<=TOL).sum()),
        smallest=int(keep.min()),median=float(np.median(keep)),
        counts=np.bincount(keep.ravel(),minlength=51).tolist(),
        by_flight=(errors.max(1)<=TOL).sum(1).tolist())


def paired(before,after):
    """Pair differences within flights. Resample the 96 whole flights together."""
    delta=after.astype(float)-before.astype(float)
    if delta.ndim!=1 or not np.isfinite(delta).all():
        raise ArithmeticError("Invalid flight scores")
    rng=np.random.default_rng(603441)
    draws=delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(1)
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(delta=float(delta.mean()),low=float(lo),high=float(hi),
                up=int((delta>0).sum()),down=int((delta<0).sum()),
                worst=float(delta.max()),best=float(delta.min()))


def cross_check(before,after,events,first):
    if before["header"]!=after["header"]:
        raise ValueError("Unpaired input or model")
    if not events and before["hashes"]!=after["hashes"]:
        raise AssertionError("Results changed without a retry")
    by_row={}
    for e in events:
        r=e["row"]-first
        t=e["frame"]
        if (not 0<=r<len(before["values"]) or not 8<=t<48 or t in by_row.get(r,[])
                or not np.isfinite(list(e.values())).all() or e["old"]<=PROTOCOL["trigger"]
                or not 0.<=e["new"]<=e["old"] or min(e["start"],e["end"])<0
                or e["start"]>1.00001 or e["end"]>PROTOCOL["ceiling"]+1.e-5):
            raise ValueError("Invalid reserve event")
        by_row.setdefault(r,[]).append(t)
    for row in range(len(before["values"])):
        start=min(by_row.get(row,[48]))
        for key,offset in (("values",8),("pose",1),("thrust",8)):
            if not np.array_equal(before[key][row,:start-offset],after[key][row,:start-offset]):
                raise AssertionError(f"Changed {key} before the first retry")
        if row not in by_row:
            for k in STATS:
                if before[k][row]!=after[k][row]:
                    raise AssertionError("Changed a different flight")


def read_block(name,seed,first,method,ids,point,scale,head,lock,inputs,device):
    path=output_root(device)/name/seed/method/f"{first:04d}.json"
    item=load(path)
    raw=path.with_suffix(".npz")
    if signature(raw)!=item["digest"]:
        raise ValueError("Bad trajectory archive")
    h=dict(item["header"])
    if (h.pop("method")!=method or h["first"]!=first or h["n"]!=PROTOCOL["block"]
            or h["lock"]!=signature(LOCK) or h["name"]!=name or h["seed"]!=seed
            or not np.array_equal(h["point"],point) or not np.array_equal(h["scale"],scale)
            or h["readout"]!=head or (h["input_sha"],h["images"])!=inputs
            or [c["after_burn"] for c in h["checkpoints"]]!=[True,False]):
        raise ValueError("Unmatched camera evidence")
    for model in h["checkpoints"]:
        if (model["device"]!=("cpu" if device=="archive" else device) or
                model.get("calibration_device",model["device"])!=ids["device"] or
                model["sha256"]!=head or model["law"]!=lock["setup"]["law"]
                or model["profile"]!=ids["profile"] or str(model["seed"])!=seed
                or model["variant"]!=lock["variant"] or model["case"]!=lock["setup"]["case"]):
            raise ValueError("Changed deployment")
    with np.load(raw) as z:
        a={k:z[k] for k in ("values","pose","thrust",*STATS)}
        a["errors"]=deviations(a["values"],z["burn"],point,scale,z["frames"])
    if (len(a["values"])!=h["n"] or not np.array_equal(
            a["errors"].max(axis=(0,1)),item["departure"]["worst"])
            or a["pose"].shape[:2]!=(h["n"],47) or a["thrust"].shape!=(h["n"],40)
            or any(not np.isfinite(v).all() for v in a.values())
            or method=="original" and item["events"]):
        raise AssertionError("Bad block scores or original intervention")
    for k in STATS:
        if a[k].shape!=(h["n"],):
            raise ValueError("Expected one score per flight")
        np.testing.assert_allclose(a[k].astype(float).mean(),item["forecast"][k],rtol=2.e-6,atol=1.e-7)
    return dict(**a,events=item["events"],header=h,hashes=item["hashes"],digest=item["digest"])


def aggregate(name,seed,inputs,device):
    lock=load(ROOT/name/"frozen.json")
    scope=Path("results/video/p1")/seed/lock["variant"]
    audit=load(scope/"retention_dev/report.json")
    profile=Path("results/video_calibration/p1/profile.json")
    baseline={"profile":profile,"final":scope/"model.pt","after_burn":scope/"after_burn.pt",
              "log":scope/"training.json"}
    identity=audit["signature"]
    point=np.asarray(audit["burn_point"])
    scale=np.asarray(lock["scale"])
    if (not audit["locked"] or any(signature(f)!=identity[k] for k,f in baseline.items())
            or not np.array_equal(scale,load(profile)["scale"])
            or seed=="101" and not np.array_equal(point,lock["reference"])):
        raise ValueError("Changed post-burn ledger")
    head=verify_head(seed,lock["variant"],lock["setup"]["case"],lock,identity)
    blocks={k:[] for k in PROTOCOL["methods"]}
    for first,hashes in inputs.items():
        for method in blocks:
            raw=read_block(name,seed,first,method,identity,point,scale,head,lock,hashes,device)
            if raw["header"]["checkpoints"][1]["calibration"]!=signature(scope/"retention_dev/report.json"):
                raise ValueError("Updated audit")
            blocks[method].append(raw)
        a,b=[blocks[k][-1] for k in blocks]
        cross_check(a,b,b["events"],first)
    events=[e for b in blocks["reserve"] for e in b["events"]]
    stats={}
    scores={}
    for method,group in blocks.items():
        scores[method]={k:np.concatenate([b[k] for b in group]) for k in STATS}
        errs=np.concatenate([b["errors"] for b in group])
        stats[method]=dict(**scan(errs),source=[b["digest"] for b in group],
                         per_flight={k:v.tolist() for k,v in scores[method].items()},
                         trajectory=(errs<=TOL).sum(-1).tolist(),
                         **{k:float(v.astype(float).mean()) for k,v in scores[method].items()})
    a,b=blocks.values()
    changed=sum((np.any(x["values"]!=y["values"],axis=-1)).sum() for x,y in zip(a,b))
    diff={k:paired(scores["original"][k],scores["reserve"][k]) for k in STATS}
    print(name,seed,stats["original"]["steady"],"to",stats["reserve"]["steady"],
          "retries",len(events),"altered vectors",changed,flush=True)
    return dict(name=name,seed=seed,head=head,model=identity["final"],
               point=point.tolist(),scale=scale.tolist(),**stats,differences=diff,
               events=events,changes=int(changed),retried_flights=len(set(e["row"] for e in events)))


def export(destination,partial=False,device="archive"):
    verify_data()
    import torch
    from PIL import Image
    from audit_controller import sha
    from lrt.criticality import METRIC_NAMES
    from lrt.kerr.sensors import video_only
    torch.set_num_threads(1)
    destination.mkdir(parents=True,exist_ok=True)
    inputs={}
    n=PROTOCOL["block"]
    with np.load(SOURCE) as f:
        bank=torch.from_numpy(f["frames"])
        radius=f["pose"][:,:,0]
        rplus=1.+np.sqrt(1.-f["a"]**2)
        if not np.isfinite(radius).all() or not np.isfinite(rplus).all():
            raise ValueError("Invalid camera positions")
        camera=dict(radius=np.round(radius[:,8:],6).tolist(),horizon=np.round(rplus,6).tolist(),
            inside=(radius[:,8:]<rplus[:,None]).tolist(),bad=f["bad"][:,8:].tolist(),
            dark=bank[:,8:].amax(dim=(-3,-2,-1)).eq(0).tolist())
        if bank.shape[:2]!=(PROTOCOL["n"],PROTOCOL["t"]):
            raise AssertionError("Bad input bank")
        # One filmstrip per flight. Pack each group of 16 trajectories as
        # a PNG with 40 columns. Preserve the raw 64 x 32 camera pixels.
        for j in range(0,len(bank),16):
            rows=bank[j:j+16,8:]
            _,ticks,height,width,channels=rows.shape
            sheet=rows.transpose(1,2).reshape(len(rows)*height,ticks*width,channels).numpy()
            path=destination/f"fresh_{j//16}.png"
            Image.fromarray(sheet).save(path)
            with Image.open(path) as image:
                if not np.array_equal(np.asarray(image),sheet):
                    raise ValueError("The camera strip changed an exposure")
        for first in range(0,len(bank),n):
            x=video_only(bank[first:first+n].to("cpu" if device=="archive" else device))
            inputs[first]=(sha(x[:,:-1]),sha(x))
    results=[]
    for name in PROTOCOL["parents"]:
        for seed in PROTOCOL["training_seeds"]:
            if partial and not all((output_root(device)/name/seed/method/f"{first:04d}.json").is_file()
                                   for first in inputs for method in PROTOCOL["methods"]):
                continue
            results.append(aggregate(name,seed,inputs,device))
    if not results:
        raise ValueError("No complete comparisons")
    total=len(PROTOCOL["parents"])*len(PROTOCOL["training_seeds"])
    doc=dict(protocol=PROTOCOL,certificate=load(OUT/"source.json"),design=load(LOCK),camera=camera,
          names=list(METRIC_NAMES),results=results,total=total,complete=len(results)==total)
    if device!="archive":
        doc["replication_device"]=device
    blob=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    destination.mkdir(parents=True,exist_ok=True)
    for ext,body in [("json",blob),("js","window.freshCamera="+blob+";")]:
        path=destination/f"fresh.{ext}"
        tmp=path.with_suffix("."+ext+".tmp")
        tmp.write_text(body+"\n",encoding="utf8")
        tmp.replace(path)
    with (destination/"fresh.csv").open("w",encoding="utf-8-sig",newline="") as csvfile:
        w=csv.writer(csvfile)
        w.writerow(["policy","seed","method","metric","reference","pilot scale",
            "max absolute departure in scales","held at 1e-5","missed forecasts","affected flights",
            "worst flight (one based)","worst forecast (zero based)","mean bearing MAE (deg)",
            "mean RGB MAE","retries","flights with retries"])
        for r in results:
            for method in PROTOCOL["methods"]:
                s=r[method]
                for j,label in enumerate(METRIC_NAMES):
                    w.writerow([r["name"],r["seed"],method,label,r["point"][j],r["scale"][j],
                       s["worst"][j],s["worst"][j]<=TOL,s["misses"][j],s["flights"][j],
                       s["max_row"][j]+1,s["max_frame"][j],s["angle_deg"],s["rgb_mae"],
                       len(r["events"]) if method=="reserve" else 0,r["retried_flights"] if method=="reserve" else 0])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--device",choices=("archive","cpu","cuda"),default="cuda")
    p.add_argument("--partial",action="store_true",help="Publish only finished 96-flight pairs")
    args=p.parse_args()
    frozen=Path("viewer/data/controllers")
    dest=args.out or (frozen if args.device=="archive" else output_root(args.device)/"report")
    if args.device!="archive" and dest.resolve()==frozen.resolve():
        raise ValueError("Keep the frozen report separate")
    export(dest,args.partial,args.device)
