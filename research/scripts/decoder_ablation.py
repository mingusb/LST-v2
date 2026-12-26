"""Matched trajectory bootstrap for independent high-resolution decoder refits."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import csv
import numpy as np

KEYS=("mae","mse","edge_mae","ssim")
METHODS=("native","motion","hold","resized")
CONFIGS=("full","no_lrt","no_previous")
FAMILIES=("test","whirl_test","dense_test","polar_test")


def get(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def trials(root,key):
    folder=root/key
    cfg=get(folder/"training.json")
    settings=cfg["settings"].copy()
    if settings.pop("ablation")!=key or settings["width"]!=1280 or settings["limit"]:
        raise ValueError("Expected the complete HD experiment")
    first=Path(settings.pop("init"))
    warm=get(first.parent/"training.json")
    base=cfg["base_sha256"]
    if (warm["base_sha256"]!=base or warm["settings"]["ablation"]!=key or
            warm["settings"]["width"]!=512 or cfg.get("controller_sha256")):
        raise ArithmeticError("Inconsistent ablation history")
    initial={k:v for k,v in warm["settings"].items() if k!="ablation"}
    identity=dict(model=base,stage1=initial,stage2=settings,
           examples=[warm["train_triples"],cfg["train_triples"]],
           parameters=[warm["parameters"],cfg["parameters"]])
    test=folder/"test_1280"
    m=get(test/"metrics.json")
    with np.load(test/"scores.npz",allow_pickle=False) as raw:
        if tuple(raw["methods"])!=METHODS or tuple(raw["metrics"])!=KEYS:
            raise ValueError("Unknown score order")
        ids=list(zip(raw["source"].tolist(),raw["flight"].tolist(),raw["start"].tolist()))
        values=raw["scores"].astype(np.float64)
    if (len(set(ids))!=48 or len(ids)!=m["windows"] or len(values)!=m["targets"]
            or values.shape!=(192,4,4) or not np.isfinite(values).all()):
        raise ValueError("Incomplete test windows or metrics")
    expected=np.array([[m["comparisons"][method][metric] for metric in KEYS] for method in METHODS])
    np.testing.assert_allclose(values.mean(0),expected,atol=1.e-8,rtol=1.e-7)
    return identity,ids,values.reshape(48,4,4,4),dict(decoder=digest(folder/"detail.pt"),
           initial=digest(first),scores=digest(test/"scores.npz"))


def resample(ids,draws,seed):
    """Resample flights within each family, keeping all their windows together.

    The original design uses 12 windows per family. Retain equal family
    weight after each resample, even if a repeated flight has two windows.
    """
    rng=np.random.default_rng(seed)
    weights=np.zeros((draws,len(ids)),dtype=float)
    groups=0
    for family in FAMILIES:
        flights=sorted({j for source,j,_ in ids if source==family})
        rows=np.array([[source==family and f==j for source,f,_ in ids] for j in flights],float)
        if rows.sum()!=12:
            raise ValueError("Require twelve complete windows from every family")
        idx=rng.integers(len(flights),size=(draws,len(flights)))
        block=rows[idx].sum(1)
        weights+=block/(len(FAMILIES)*block.sum(-1,keepdims=True))
        groups+=len(flights)
    np.testing.assert_allclose(weights.sum(-1),1.)
    return weights,groups


def export(a):
    out=a.dest
    out.mkdir(exist_ok=True,parents=True)
    cfg,ids,ref,source=trials(a.root,"full")
    weights,n=resample(ids,a.draws,a.seed)
    raw={"full":ref[:,:,0]}
    provenance={"full":source}
    for key in a.versions:
        identity,indices,candidate,hashes=trials(a.root,key)
        if identity!=cfg or ids!=indices:
            raise ValueError("Unmatched training settings, model or target windows")
        np.testing.assert_array_equal(candidate[:,:,1:],ref[:,:,1:])
        raw[key]=candidate[:,:,0]
        provenance[key]=hashes
    for j,k in enumerate(METHODS[1:],start=1):
        raw[k]=ref[:,:,j]
    payload=dict(draws=a.draws,seed=a.seed,configuration=cfg,source=provenance,
                 windows=len(ids),flights=n,targets=len(ids)*4,metrics=KEYS,experiments={})
    for key,values in raw.items():
        by_window=values.mean(1)
        change=by_window-raw["full"].mean(1)
        bounds=np.percentile(weights@change,[2.5,97.5],axis=0)
        result=dict(average=by_window.mean(0).tolist(),delta=change.mean(0).tolist(),
                    lower=bounds[0].tolist(),upper=bounds[1].tolist(),
                    families={s:by_window[[i[0]==s for i in ids]].mean(0).tolist() for s in FAMILIES})
        payload["experiments"][key]=result
        print(key,"MAE",round(result["average"][0],7),"paired",round(result["delta"][0],7),
              "interval",np.round(bounds[:,0],7),"SSIM",round(result["average"][3],5),flush=True)
    with (out/"decoder.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["decoder","bank","flight","window start","forecast within window",*KEYS])
        for key,values in raw.items():
            for i,triplet in enumerate(ids):
                for j,row in enumerate(values[i]):
                    w.writerow([key,*triplet,j+1,*row.tolist()])
    body=json.dumps(payload,separators=(",",":"),allow_nan=False)
    (out/"decoder.js").write_text("window.decoderStudy="+body+";\n",encoding="utf8")
    (out/"decoder.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(n,"distinct trajectories from",len(ids),"windows")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/detail_hd"))
    p.add_argument("--dest",type=Path,default=Path("viewer/data"))
    p.add_argument("--versions",nargs="+",choices=CONFIGS[1:],default=CONFIGS[1:])
    p.add_argument("--draws",type=int,default=20000)
    p.add_argument("--seed",type=int,default=90391)
    export(p.parse_args())
