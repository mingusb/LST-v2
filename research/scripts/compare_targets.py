"""Aggregate a proposed target alongside the original burn reference."""
import numpy as np

TOL=1.e-5


def target_comparison(rows):
    if not rows:
        raise ValueError("No scenes")
    keys=("reference","requested","scale")
    first=rows[0]
    values={k:np.asarray(first[k],dtype=np.float64) for k in keys}
    if (any(x.shape!=(50,) or not np.isfinite(x).all() for x in values.values()) or
            (values["scale"]<=0).any()):
        raise ValueError("Invalid reference, target or scale")
    for r in rows:
        if any(not np.array_equal(r[k],values[k]) for k in keys):
            raise ValueError("Incompatible controller references across scenes")
        if (r["operating"]["n"]!=r["stationary"]["n"] or r["stationary"]["n"]<=0):
            raise ValueError("Unpaired observations")
    old,new=[np.asarray([r[k]["worst"] for r in rows],dtype=np.float64)
             for k in ("operating","stationary")]
    for v in (old,new):
        if v.shape!=(len(rows),50) or not np.isfinite(v).all() or (v<0).any():
            raise ValueError("Invalid row bound")
    old=old.max(0)
    new=new.max(0)
    same=values["reference"]==values["requested"]
    if not np.array_equal(old[same],new[same]):
        raise ValueError("Mismatched statistics for an unchanged target")
    ids=lambda x:(np.flatnonzero(x)+1).tolist()
    return dict(requested=values["requested"].tolist(),changed=ids(~same),worst=new.tolist(),
                tight_rows=ids(new<=TOL),joint=ids((new<=TOL)&(old<=TOL)),
                gained=ids((new<=TOL)&(old>TOL)),lost=ids((new>TOL)&(old<=TOL)),
                tight=int((new<=TOL).sum()),warmup_max=max(r.get("warmup_max",0.) for r in rows))
