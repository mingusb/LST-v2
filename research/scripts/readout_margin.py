"""Derive paired angular margins from archived matched-state readouts only.

No model, simulation, external service, or re-fitting. Use the two instants
with shared eight-packet suffixes and keep every pair in each fitted model.
All threshold decisions are recomputed on a millidegree circle. Each must
agree with the original recorded angles at the zero-noise decision.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BOARD=ROOT/"viewer/data/controllers"
TRIAL=ROOT/"results/controlled_confirm/path_moments"
SOURCE=TRIAL/"memory_v2/twins/cuda"
OFFSETS=(-1,0,1,3,6,9)
SEEDS=("101","202","303")
HEADS=("burn_command","control")
W=90000


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def expect(test,why):
    if not test:
        raise ValueError(why)


def delta(a,b):
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    return np.rad2deg(np.arctan2(np.sin(d),np.cos(d)))


def coordinates(truth,bearing):
    """Put A at -90°, B at +90°. Integer grid, ties fail."""
    ta=truth[...,0:1]
    degrees=delta(bearing,ta+np.pi/2.)
    return np.rint(1000.*degrees).astype(np.int64)


def margin(pair):
    """Largest integer noise must be strictly smaller than this margin."""
    if pair.shape[-1]!=2 or (np.abs(pair)>2*W).any():
        raise ValueError("Expect two coordinates on the angle grid")
    oriented=pair*np.array([-1,1])
    distance=np.abs(oriented-W)
    return W-np.minimum(distance,4*W-distance).max(-1)


def classify(a,b):
    if a.shape!=b.shape:
        raise ValueError("Unequal decision arrays")
    return (a>0).astype(int)+2*(b>0).astype(int)


def one_fit(seed,web,scale,prior):
    folder=SOURCE/seed
    report=read(folder/"summary.json")
    spec=report["spec"]
    truth_file=folder/"angles.npz"
    expect(spec["version"]==2 and spec["case"]=="fast_heads_moments" and
            spec["variant"]=="closed_path" and spec["seed"]==seed and
            spec["device"]=="cpu" and spec["sensors"]=="cuda" and
            spec["split"]=="twins" and spec["sha_lock"]==digest(TRIAL/"frozen.json")
            and spec["pairs"]==64 and tuple(spec["offsets"])==OFFSETS
            and report["archive"]==digest(truth_file),"Different memory protocol")
    burn=ROOT/"results/video/p1"/seed/"closed_path/retention_dev/report.json"
    ref=np.asarray(report["reference"])
    expect(np.array_equal(read(burn)["burn_point"],ref) and
           np.array_equal(report["scale"],scale),"Unmatched burn or scale")
    with np.load(truth_file,allow_pickle=False) as source:
        v={k:source[k] for k in source.files}
    expect(np.array_equal(v["pairs"],np.arange(64)) and v["truth"].shape==(64,6,2)
           and np.array_equal(v["frames"]-np.array(OFFSETS),np.tile(v["frames"][:,1:2],(1,6)))
           and all(np.isfinite(value).all() for value in v.values()),"Invalid angle data")
    expect(str(prior['seed'])==seed and np.array_equal(v["truth"],web["truth"]) and np.array_equal(v["frames"],web["frames"])
           and spec["sha_inputs"]==prior["sha"],"Different UI records")
    expect(np.max(np.abs(np.abs(delta(v["truth"][...,0],v["truth"][...,1]))-180.))<.0001,
           "Targets differ from antipodes")
    blocks=sorted(folder.glob("block_*.json"))
    expect(report["shards"]==[digest(p) for p in blocks],"Shard list mismatch")
    n=0
    counts=[]
    repeated=[]
    # Compare the complete merged angle table against the very shards
    # in which both sets of criticality measurements were saved.
    for file in blocks:
        part=read(file)
        archive=file.with_suffix(".npz")
        stop=min(n+spec["chunk"],64)
        size=stop-n
        ids=list(range(n,stop))
        expect(size>0 and part["spec"]==dict(spec,rows=ids+[i+64 for i in ids]) and
               digest(archive)==part["archive"],"Unmatched pair batch")
        with np.load(archive,allow_pickle=False) as record:
            for k in v:
                expect(np.array_equal(v[k][n:stop],record[k]),"Angles disagree with "+k)
            actual=record["control_values"]
            early=record["burn_command_values"]
            expect(actual.shape==(2*size,40,50) and actual.shape==early.shape and actual.dtype==early.dtype and
                   actual.tobytes()==early.tobytes() and np.isfinite(actual).all(),
                   "Different diagnostic histories")
            for key in HEADS:
                err=record[key+"_replay"]
                expect(np.isfinite(err).all() and err.max()<=.002,"Replay mismatch")
            steady=(np.abs((actual.astype(float)-ref)/scale)
                    .reshape(2,size,40,50).max((0,2))<=1e-5)
            repeated.extend(steady)
            counts.extend(steady.sum(1).tolist())
        n=stop
    expect(n==64 and int(np.stack(repeated).all(0).sum())==report["retention"]["tight"] and
           report["identical"]==64*2*40*50,"Missing paired data")
    expect(np.array_equal(v["burn_command_rms"],v["control_rms"]),"Hidden RMS changed")
    decisions=[]
    columns={}
    for key in HEADS:
        y=v[key+"_bearing"]
        expect(np.array_equal(y,prior["methods"][key]["angles"]),"UI bearings mismatch")
        absolute=np.abs(delta(y,v["truth"]))
        expect(np.max(np.abs(absolute-v[key+"_error"]))<.0002,"Saved errors disagree")
        pos=coordinates(v["truth"],y)
        m=margin(pos)
        expect(np.array_equal(m>0,absolute.max(-1)<90.) and
               np.array_equal(m>0,v[key+"_error"].max(-1)<90.),"Ambiguous angle rounding")
        decisions.append(m)
        columns[key]=dict(coordinates=pos.tolist(),margins=m.tolist())
    which=classify(*decisions)[:,[0,5]].T
    return dict(seed=seed,steady=counts,heads=columns,verdict=which.tolist(),
                hiddenRMS=v["control_rms"].tolist(),source=digest(folder/"summary.json"))


def produce():
    base=read(TRIAL/"frozen.json")
    web=next(t for t in read(BOARD/"twins.json") if t["name"]=="path_moments")
    expect(tuple(map(str,base["seeds"]))==SEEDS and len(web["records"])==len(SEEDS)
           and len({x["sha"] for x in web["records"]})==1 and tuple(web["offsets"])==OFFSETS,
           "Different fitted models, packets or times")
    scale=np.asarray(base["scale"])
    expect(scale.shape==(50,) and (scale>0).all(),"Scale")
    fits=[one_fit(seed,web,scale,prior) for seed,prior in zip(SEEDS,web["records"])]
    arrays=[np.array([row["heads"][k]["margins"] for row in fits])[:,:,[0,5]] for k in HEADS]
    common=np.stack([m.min((0,2)) for m in arrays])
    table=np.bincount(np.array([x["verdict"] for x in fits]).ravel(),minlength=4)
    candidates=[]
    for i,fit in enumerate(fits):
        for p,t in zip(*np.where((arrays[0][i]<0)&(arrays[1][i]>0))):
            gap=min(-arrays[0][i,p,t],arrays[1][i,p,t])
            candidates.append((fit["steady"][p],int(gap),i,int(p),int(t)*5))
    held,gap,i,p,j=max(candidates)
    h=fits[i]["heads"]
    example=dict(seed=fits[i]["seed"],pair=p+1,offset=OFFSETS[j],held=held,gap=gap,
        coordinates=[h[key]["coordinates"][p][j] for key in HEADS],
        errors=[W-h[key]["margins"][p][j] for key in HEADS])
    return dict(version=1,grid=1000,offsets=list(OFFSETS),evaluated=[-1,9],heads=list(HEADS),
                records=fits,table=table.tolist(),jointMargins=common.tolist(),example=example,
                identical=64*2*40*50*len(fits),packets=web["records"][0]["sha"],
                burnProtocol=digest(TRIAL/"frozen.json"))


def lean(data):
    rows=[r for fit in data["records"] for r in fit["verdict"]]
    return "def observed : List Nat :=\n  ["+"] ++\n  [".join(",".join(map(str,r)) for r in rows)+"]"


def verify_lean(data):
    body=(ROOT/"formal/Bearing.lean").read_text(encoding="utf8")
    expect(body.count(lean(data))==1,"Verdicts differ from Lean inputs")
    early,later=data["example"]["coordinates"]
    for name,(a,b) in zip(("earlyExample","fittedExample"),(early,later)):
        expect(body.count(f"def {name} : Int × Int := ({a}, {b})")==1,
               "Illustration differs from Lean angles")


def assets(data):
    blob=json.dumps(data,separators=(",",":"),allow_nan=False)
    return {"margins.json":blob+"\n","margins.js":"window.recallMargins="+blob+";\n"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=produce()
    if args.check:
        verify_lean(data)
    for name,body in assets(data).items():
        path=BOARD/name
        if args.check:
            expect(path.read_text(encoding="utf8")==body,name)
        else:
            path.write_text(body,encoding="utf8",newline="\n")
    print(data["table"],data["identical"],data["example"])
    for r in (0,5,15,30,60,90):
        print(r,(np.asarray(data["jointMargins"])>1000*r).sum(1).tolist())


if __name__=="__main__":
    main()
