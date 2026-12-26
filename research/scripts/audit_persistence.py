"""Locate failures within saved sequences, preserving the time and batch axes.

All comparisons are against the existing reference and original scale. A
separate summary covers the four archived post-hoc recovery diagnostics.
No model is loaded. No measured position is removed or replaced.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from audit_operating_zones import BOARD,FITS,PROFILE,POLICY,ROOT,RUN,archives,digest,read
from constant_targets import LIMIT,serialize

ACTIVE=(27,28,35,36,41,42,45)
RECOVERY=ROOT/"results/recovery"/POLICY
# One older diagnostic has no cohort field. Its archive and its original
# are both identified by the path and hashes independently of the label.
POSTHOC=(("202","test_32_clean"),("303","whirl_test_8_clean"),
         ("303","dense_test_4_clean"),("303","polar_test_2_clean"))


def ensure(ok,message):
    if not ok:
        raise ValueError(message)


def outside(a,b,scale,multiple=1):
    """Is |a-b| greater than multiple times scale/100000?

    Use the two adjacent binary64 values to bound the rounded subtraction
    and division. If the intervals overlap, compare exact fractions instead.
    Equality is a pass. Only a and b are observations, never an estimate of
    the unknown trajectory outside the sampled times.
    """
    if multiple not in (1,2):
        raise ValueError("Expected a radius or a diameter")
    a,b,s=np.broadcast_arrays(np.asarray(a,dtype=float),np.asarray(b,dtype=float),
                              np.asarray(scale,dtype=float))
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(s).all() and (s>0).all()):
        raise ValueError("Nonfinite reading or bad scale")
    delta=np.abs(a-b)
    limit=s/(100000//multiple)
    sure=np.nextafter(delta,-np.inf)>np.nextafter(limit,np.inf)
    clear=np.nextafter(delta,np.inf)<=np.nextafter(limit,-np.inf)
    uncertain=np.logical_not(sure|clear)
    out=np.asarray(sure).copy()
    for row in np.argwhere(uncertain):
        idx=tuple(row)
        out[idx]=abs(Fraction(float(a[idx]))-Fraction(float(b[idx])))>multiple*LIMIT*Fraction(float(s[idx]))
    return out


def analyse(v,ref,scale):
    """Count misses, runs containing misses and pairs excluding ANY centre."""
    if v.ndim!=3 or v.shape[2]!=50 or v.shape[0]<1 or v.shape[1]<2:
        raise ValueError("Expected full time-ordered measurements")
    failed=outside(v,ref,scale)
    conflicts=outside(v[:,1:],v[:,:-1],scale,2)
    span=lambda a:outside(a.max(1),a.min(1),scale,2)
    impossible=span(v)
    ensure(not np.any(impossible & ~failed.any(1)),"Feasible burn point excluded")
    ensure(not np.any(conflicts.any(1) & ~impossible),"Pair and interval disagree")
    late=v[:,v.shape[1]//2:]
    # A conflict between adjacent windows forces a change even if allowed
    # to pick the best constant for each contiguous segment in hindsight.
    count=lambda a:a.reshape(-1,50).sum(0,dtype=np.int64).tolist()
    return dict(streams=len(v),positions=len(v)*v.shape[1],transitions=len(v)*(v.shape[1]-1),
                misses=count(failed),affected=count(failed.any(1)),noCentre=count(impossible),
                lateNoCentre=count(span(late)),adjacent=count(conflicts),
                lateAffected=count(failed[:,v.shape[1]//2:].any(1)))


def combine(rows):
    return {k:np.sum([r[k] for r in rows],axis=0,dtype=np.int64).tolist() for k in rows[0]}


def indices(mask):
    return (np.flatnonzero(mask)+1).tolist()


def verify_retry(seed,label,path,v,frames,ref,scale,freeze):
    base=RECOVERY/seed/"cap_1.5"
    if seed!="202":
        base=base/label
    file=base/(label+".npz")
    doc=base/"diagnostic.json"
    report=read(doc)
    ensure(report["name"]==POLICY and str(report["seed"])==seed and report["cap"]==1.5
           and report["old"]==digest(path) and report["frozen"]==digest(RUN/"frozen.json"),
           "Wrong source for recovery study")
    if "cohort" in report:
        ensure(report["cohort"].replace(":","_")==label
               and report["bank"]==freeze["bank_hashes"][report["cohort"].split(":")[0]],"Wrong input bank")
    with np.load(file,allow_pickle=False) as raw:
        ensure(np.array_equal(raw["original"],v) and np.array_equal(raw["reference"],ref)
               and np.array_equal(raw["scale"],scale),"Changed observations or targets")
        w=raw["revised"].astype(float)
        ensure(w.shape==v.shape and np.isfinite(w).all(),"Changed recording shape")
    old=outside(v,ref,scale)
    new=outside(w,ref,scale)
    before=indices(~old.any((0,1)))
    after=indices(~new.any((0,1)))
    miss=lambda x:x[:,:,np.subtract(ACTIVE,1)].any(2)
    events=report["events"]
    trigger=np.full(len(v),frames.max()+1,dtype=np.int64)
    for r in events:
        j,t=r["flight_index"],r["target"]
        ensure(0<=j<len(v) and t in frames[j] and r["end"]<=1.5*(1.+1.e-6),"Unbounded retry")
        trigger[j]=min(trigger[j],t)
    other=frames<trigger[:,None]
    changed=(w!=v).any(-1)
    ensure(int(miss(old).sum())==report["miss_before"] and int(miss(new).sum())==report["miss_after"]
           and int((~changed).sum())==report["identical_positions"]
           and len(before)==report["before"]["tight"] and len(after)==report["after"]["tight"],
           "Recovery counts disagree with the saved diagnostic")
    # Input arrays can be evaluated in batches. Quantify even small discrepancies
    # on untriggered members or before the first intervention. Do not splice.
    return dict(seed=seed,cohort=label,positions=int(len(v)*v.shape[1]),streams=len(v),
                events=len(events),first=[int(t) if t<=frames.max() else None for t in trigger],
                affected=int(miss(old).any(1).sum()),before=before,after=after,
                missesBefore=int(miss(old).sum()),missesAfter=int(miss(new).sum()),
                preCount=int(other.sum()),preChanged=int((other & changed).sum()),
                preMax=float((np.abs(w-v)/scale)[other].max()) if other.any() else 0.,
                changed=int(changed.sum()),beforeAngle=report["original"]["angle_deg"],
                afterAngle=report["score"]["angle_deg"],archive=digest(file),diagnostic=digest(doc))

def produce():
    freeze=read(RUN/"frozen.json")
    rows=[r for r in read(BOARD/"fresh.json")["results"] if r["name"]==POLICY]
    mixed=read(BOARD/"confirmation.json")["records"]
    zones=read(BOARD/"zones.json")
    scale=np.asarray(zones["scale"])
    ensure(zones["profile"]==freeze["setup"]["profile"]==digest(PROFILE) and
           np.array_equal(scale,freeze["scale"]),"Frozen profile mismatch")
    retries=[]
    counts={}
    manifest={}
    affected=[]
    for key,records in (("camera",rows),("mixed",mixed)):
        ensure(tuple(sorted(str(r["seed"]) for r in records))==FITS,"Unexpected fit")
        byfit={}
        for record in sorted(records,key=lambda r:int(r["seed"])):
            seed=str(record["seed"])
            ref=np.asarray(zones[key][seed]["point"])
            parts=[]
            for path,v,t in archives(record,freeze,key,ref,scale):
                manifest[path.relative_to(ROOT).as_posix()]=digest(path)
                parts.append(analyse(v,ref,scale))
                label=path.parent.name
                bad=outside(v,ref,scale)[:,:,np.subtract(ACTIVE,1)].any(2)
                for j in np.flatnonzero(bad.any(1)):
                    affected.append(dict(source=key,seed=seed,cohort=label,member=int(j),
                                         frames=t[j,bad[j]].astype(int).tolist()))
                if key=="mixed" and (seed,label) in POSTHOC:
                    retries.append(verify_retry(seed,label,path,v,t,ref,scale,freeze))
            total=combine(parts)
            ensure(total["positions"]==zones[key][seed]["n"] and
                   total["misses"]==zones[key][seed]["misses"],"Archived row counts changed")
            byfit[seed]=total
        counts[key]=dict(fits=byfit,all=combine(list(byfit.values())))
    ensure({(d["seed"],d["cohort"]) for d in retries}==set(POSTHOC),"Missing retry records")
    total=combine([r["all"] for r in counts.values()])
    chronic=indices(np.array(total["noCentre"])==total["streams"])
    occasional=indices((np.array(total["affected"])>0)&(np.array(total["noCentre"])<total["streams"]))
    return dict(policy=POLICY,threshold="1/100000",active=list(ACTIVE),groups=counts,
                all=total,chronic=chronic,occasional=occasional,affected=affected,posthoc=retries,
                sources=manifest,zones=digest(BOARD/"zones.json"))


def assets(data):
    report=serialize(data)
    return {"persistence.json":report+"\n","persistence.js":"window.lifetimeAudit="+report+";\n"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=produce()
    for name,content in assets(data).items():
        target=BOARD/name
        if args.check:
            ensure(target.read_bytes()==content.encode("utf8"),"Stale "+name)
        else:
            target.write_text(content,encoding="utf8",newline="\n")
    for key,record in data["groups"].items():
        s=record["all"]
        print(key,s["streams"],"streams",s["positions"],"positions",s["transitions"],"adjacent pairs")
    print("Every stream",data["chronic"],"intermittent",data["occasional"])
    print("Active misses",sum(len(x["frames"]) for x in data["affected"]),"in",len(data["affected"]),"streams")
    for r in data["posthoc"]:
        print(r["seed"],r["cohort"],r["missesBefore"],"to",r["missesAfter"],"· steady",
              len(r["before"]),"to",len(r["after"]),"· unaffected max",r["preMax"])


if __name__=="__main__":
    main()
