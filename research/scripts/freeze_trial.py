"""Freeze a development result and comparison design before controlled tests."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
from datetime import datetime,timezone


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def freeze(a):
    path=Path("viewer/data/controllers/index.js")
    data=json.loads(path.read_text(encoding="utf8").split("=",1)[1].strip()[:-1])
    pool=[(g,t) for g in data["groups"] if g["seed"]=="101" for t in g["trials"]]
    def key(row):
        _,t=row
        return -t["tight"],t["error"],t["largest_ratio"],t["key"]
    eligible=sorted((item for item in pool if item[1]["passes"] and item[1]["recovery"]["pass"]),key=key)
    g,t=eligible[0]
    if t["key"]!=a.expect:
        raise ValueError("The expected candidate does not lead among passing trials")
    if t["kind"] not in ("history","nav_history"):
        raise ValueError("Use a matching pose-head control for a different readout")
    run=Path(g["seed"])/g["variant"]/t["case"]
    kind=t["kind"]
    folder=Path("results/calibrated_readout")/run/kind
    head=folder/"readout.pt"
    info=json.loads((folder/"training.json").read_text(encoding="utf8"))["setup"]
    dev=Path("results/controlled_"+kind)/run/"cpu/development.json"
    audit=json.loads(dev.read_text(encoding="utf8"))
    identity=audit["summary"]["dev:16:clean"]["experiment"]
    if (digest(head)!=identity["weights"]["readout"] or t["referenceHash"]!=info["base"]
            or identity["spec"]!=info["law"] or t["tight"]!=audit["tight"]):
        raise ValueError("Settings changed before freezing")
    trials=[{k:trial[k] for k in ("key","passes","tight","error","largest_ratio","recovery")}
              for _,trial in pool]
    settings=dict(locked=datetime.now(timezone.utc).isoformat(),ranking="most within 1e-5 after passing accuracy and recovery, then lowest average scaled error and largest forecast ratio",
        development=trials,selected=t["key"],variant=g["variant"],reference=g["reference"],
        scale=g["scale"],pilot_scale_tolerance=1.e-5,head=digest(head),setup=info,readout=kind,
        audit=digest(dev),board=digest(path),seeds=[101,202,303],comparison=["original","history without intervention","history with intervention"],
        cohorts="test:32:clean test:32:nav test:32:free whirl_test:8:clean dense_test:4:clean polar_test:2:clean".split(),
        ordinary_accuracy="per seed, each ordinary test mode, bearing and RGB <= 1.10 times original",
        stability="both exposure changes, both ordinary and orbit, maximum at step 30 < 1",
        bank_hashes={s:digest("data/kerr/"+s+".npz") for s in ("test","whirl_test","dense_test","polar_test")})
    dest=Path("results/controlled_confirm")/a.name
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("This confirmation directory has already been used")
    with (dest/"frozen.json").open("x",encoding="utf8") as f:
        json.dump(settings,f,indent=2,allow_nan=False)
    print("Locked",t["key"],"for",settings["cohorts"],"from",len(trials),"development trials")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--expect",required=True)
    freeze(p.parse_args())
