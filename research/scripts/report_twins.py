"""Publish verified paired, held-out memory comparisons for frozen designs."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from lrt.kerr.statistics import paired
from report_confirmation import load,signature,verify_head

OFFSETS=(-1,0,1,3,6,9)
ARMS=("original","history","command","control","after_burn","burn_command")
N=64


def angular(a,b):
    return np.rad2deg(np.abs(np.arctan2(np.sin(a-b),np.cos(a-b))))


def checked(name,lock,seed,device="archive"):
    root=Path("results/controlled_confirm")/name
    archived=device=="archive"
    folder=(root/"memory_v2/twins/cuda" if archived else root/"memory_v3/twins/cuda"/device)/seed
    score=folder/"summary.json"
    if not score.exists():
        return None
    report=load(score)
    m=report["spec"]
    arm=lock["variant"]
    case=lock["setup"]["case"]
    trained=Path("results/video/p1")/seed/arm
    source=load(trained/"retention_dev/report.json")
    base=source["signature"]
    point=np.asarray(source["burn_point"])
    scale=np.asarray(lock["scale"])
    if not archived and (m["calibration_device"]!=base["device"] or
            m["calibration_sha256"]!=signature(trained/"retention_dev/report.json")):
        raise ValueError("The calibration device or report changed")
    if (m["version"]!=(2 if archived else 3) or m["case"]!=case or m["seed"]!=seed or m["variant"]!=arm
            or m["sha_lock"]!=signature(root/"frozen.json") or m["sha_flights"]!=signature(Path("data/kerr/twins.npz"))
            or m["sensors"]!="cuda" or m["device"]!=("cpu" if archived else device) or m["split"]!="twins"
            or m["offsets"]!=list(OFFSETS) or m["pairs"]!=N or m["steps"]!=47
            or m["base"]!=signature(trained/"model.pt") or m["after_burn"]!=signature(trained/"after_burn.pt")
            or m["profile"]!=base["profile"] or not np.array_equal(point,report["reference"])
            or not np.array_equal(scale,report["scale"])):
        raise ArithmeticError("Different paired experiment or checkpoint")
    for tag in ("plain",case):
        if verify_head(seed,arm,tag,lock,base)!=m["heads"][tag]:
            raise ArithmeticError("Different readout")
    blocks=sorted(folder.glob("block_*.json"))
    if report["shards"]!=[signature(f) for f in blocks]:
        raise ArithmeticError("Different shard manifest")
    max_dev=np.zeros(50)
    first=0
    records=[]
    for f in blocks:
        metadata=load(f)
        archive=f.with_suffix(".npz")
        end=min(first+m["chunk"],N)
        indices=list(range(first,end))
        rows=indices+[i+N for i in indices]
        if metadata["spec"]!=dict(m,rows=rows) or metadata["archive"]!=signature(archive):
            raise ValueError("Unverified pair block")
        with np.load(archive) as x:
            v=x["control_values"]
            if (v.shape!=(len(rows),40,50) or not np.isfinite(v).all()
                or not np.array_equal(x["pairs"],indices)
                or not np.array_equal(x["burn_command_values"],v)
                or max(x["control_replay"].max(),x["burn_command_replay"].max())>.002):
                raise ValueError("Memory replay, order or equality failed")
            max_dev=np.maximum(max_dev,np.abs((v-point)/scale).max(axis=(0,1)))
            records.append({k:x[k] for k in x.files if not k.endswith(("_values","_replay"))})
        first=end
    tight=int((max_dev<=1.e-5).sum())
    if (first!=N or report["retention"]["tight"]!=tight or report["identical"]!=2*N*40*50
            or report["archive"]!=signature(folder/"angles.npz")):
        raise ValueError("Incomplete pairs or control grid")
    with np.load(folder/"angles.npz") as source:
        for k in records[0]:
            if not np.array_equal(source[k],np.concatenate([b[k] for b in records],axis=0)):
                raise ValueError("Combined angles do not match the original trials")
        x=dict(source)
    truth=x["truth"]
    if not np.allclose(angular(truth[:,:,0],truth[:,:,1]),180.,atol=.0001,rtol=0):
        raise AssertionError("Expected opposite bearings")
    if not np.array_equal(x["frames"]-np.array(OFFSETS),np.repeat(x["frames"][:,1:2],len(OFFSETS),axis=1)):
        raise AssertionError("Return offsets disagree")
    methods={}
    for key in ARMS:
        bearing=x[key+"_bearing"]
        error=x[key+"_error"]
        if not archived:
            axis=x[key+"_axis"]
            if (axis.shape!=bearing.shape+(2,) or not np.isfinite(axis).all() or
                    np.any((axis==0).all(-1)) or
                    angular(np.arctan2(axis[...,1],axis[...,0]),bearing).max()>.0002):
                raise ArithmeticError("Undefined or inconsistent bearing vector")
        if not (np.allclose(angular(bearing.astype(float),truth),error,atol=.0002,rtol=0)
                and np.allclose(angular(bearing[...,0],bearing[...,1]),x[key+"_between_deg"],atol=.0002)
                and np.allclose(error.mean((0,2)),report["errors"][key],atol=1.e-5)):
            raise ValueError("Bearing angles and scores are inconsistent")
        methods[key]=dict(error=error.mean((0,2)).tolist(),
                    spread=x[key+"_between_deg"].mean(0).tolist(),angles=bearing.tolist())
    test=trained/"scores/twins.npz"
    with np.load(test) as gpu:
        original=np.stack([gpu[f"t{j:+d}"] for j in OFFSETS],1)
    discrepancy=np.abs(x["original_error"]-np.stack((original[:N],original[N:]),-1))
    if (discrepancy.max()>.05 or report["gpu_comparison"]!=
            dict(max_error_deg=float(discrepancy.max()),sha256=signature(test))):
        raise ValueError("Final baseline does not match the main GPU benchmark")
    return dict(seed=seed,tight=tight,bound=max_dev.tolist(),methods=methods,
                sha=m["sha_inputs"],gap=float(discrepancy.max())),x


def summarize(name,writer,device="archive"):
    lock=load(Path("results/controlled_confirm")/name/"frozen.json")
    data=[]
    for s in lock["seeds"]:
        item=checked(name,lock,str(s),device)
        if item is None:
            continue
        record,x=item
        if data:
            base,previous=data[0]
            if (base["sha"]!=record["sha"] or not np.array_equal(previous["truth"],x["truth"])
                or not np.array_equal(previous["frames"],x["frames"])):
                raise AssertionError("Seed comparison requires identical packets")
        data.append(item)
        for k in ARMS:
            for i in range(N):
                for j,t in enumerate(OFFSETS):
                    writer.writerow([name,s,k,i+1,t,x["frames"][i,j]+1,
                        *np.rad2deg(x["truth"][i,j]),*np.rad2deg(x[k+"_bearing"][i,j]),
                        *x[k+"_error"][i,j],x[k+"_between_deg"][i,j],x[k+"_rms"][i,j]])
    if not data:
        raise ValueError("No completed memory test")
    def collect(k):
        return np.stack([x[k+"_error"].astype(float).mean(-1) for _,x in data])
    methods={}
    controlled=collect("control")
    for k in ARMS:
        a=collect(k)
        methods[k]=dict(error=a.mean((0,1)).tolist(),
                        spread=np.mean([b["methods"][k]["spread"] for b,_ in data],axis=0).tolist(),
                        delta=[asdict(paired(controlled[:,:,j],a[:,:,j])) for j in range(len(OFFSETS))])
    tight=int((np.max([b["bound"] for b,_ in data],axis=0)<=1.e-5).sum())
    print(name,len(data),"seeds",tight,"common steady rows",flush=True)
    for k in ARMS:
        print(k,np.round(methods[k]["error"],2),
              "control minus this head at t-1 and t+9",np.round([[d["difference"],d["low"],d["high"]]
              for d in methods[k]["delta"][::5]],2).tolist(),flush=True)
    return dict(name=name,tag=lock["setup"]["case"],arm=lock["variant"],seeds=lock["seeds"],
                offsets=OFFSETS,truth=data[0][1]["truth"].tolist(),frames=data[0][1]["frames"].tolist(),
                records=[row for row,x in data],tight=tight,methods=methods)


def export(names,out,device="archive"):
    out.mkdir(exist_ok=True,parents=True)
    path=out/"twins.csv"
    temp=path.with_suffix(".part")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["Design","Seed","Readout","Pair","Lag from return","Target frame (zero based)",
           "Bearing A","Bearing B","Predicted A","Predicted B","Absolute error A","Absolute error B",
           "Angle between forecasts","Hidden RMS separation"])
        data=[summarize(name,writer,device) for name in names]
    temp.replace(path)
    blob=json.dumps(data,separators=(",",":"),allow_nan=False)
    (out/"twins.js").write_text("window.twinResults="+blob+";\n",encoding="utf8")
    (out/"twins.json").write_text(blob+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names",nargs="+",default=["path_moments"])
    parser.add_argument("--device",choices=("archive","cpu","cuda"),default="cuda")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    frozen=Path("viewer/data/controllers")
    target=args.out or (frozen if args.device=="archive" else Path("results/memory_v3")/args.device)
    if args.device!="archive" and target.resolve()==frozen.resolve():
        raise ValueError("Do not replace the historical figures with a new series")
    export(args.names,target,args.device)
