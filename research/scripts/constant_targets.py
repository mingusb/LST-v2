"""Test all constant targets on the archived inference envelopes.

The input holds full-precision minima and maxima with independently checked
row counts. Fraction.from_float keeps each recorded binary value exact. A
fixed centre can cover a closed interval with radius r iff its width is at
most 2r. The midpoint is an oracle bound, never a training target.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BOARD=ROOT/"viewer/data/controllers"
FITS=("101","202","303")
N={"camera":3840,"mixed":6960}
LIMIT=Fraction(1,100000)


def exact(v):
    if type(v) not in (float,int) or not math.isfinite(v):
        raise ValueError("Expected a finite recorded scalar")
    return Fraction(v)


def interval(lo,hi,centre,scale,tolerance=LIMIT):
    a,b,c,s=map(exact,(lo,hi,centre,scale))
    if a>b or s<=0 or tolerance<=0:
        raise ValueError("Invalid measured range, scale or tolerance")
    radius=s*tolerance
    # The allowed centres form [b-radius, a+radius]. A width test does
    # not assume a centre that can be reached by the network.
    lower,upper=b-radius,a+radius
    held=(lower<=c<=upper)
    possible=(lower<=upper)
    midpoint=(a+b)/2
    optimum=(b-a)/(2*s)
    original=max(abs(a-c),abs(b-c))/s
    if (possible!=(optimum<=tolerance) or held!=(original<=tolerance)
            or possible!=(lower<=midpoint<=upper) or optimum>original):
        raise ArithmeticError("Inconsistent exact envelope")
    return dict(held=held,possible=possible,midpoint=float(midpoint),
                optimum=float(optimum),original=float(original))


def validate(z):
    if z["policy"]!="path_moments" or z["tolerance"]!=float(LIMIT):
        raise ValueError("Expected the frozen path_moments study")
    if any(len(z[k])!=50 for k in ("names","scale","lower","upper")):
        raise ValueError("Expected all fifty diagnostic rows")
    if len(set(z["names"]))!=50:
        raise ValueError("Repeated diagnostic")
    for group,size in N.items():
        if tuple(sorted(z[group]))!=FITS:
            raise ValueError("Unmatched independent fits")
        for seed in FITS:
            d=z[group][seed]
            if d["n"]!=size or d["point"]!=z["camera"][seed]["point"]:
                raise ValueError("Different point or evaluation length")
            for field in ("point","minimum","maximum","worst","outside","misses","below","above"):
                if len(d[field])!=50:
                    raise ValueError("Missing row in "+field)
            for j in range(50):
                w=interval(d["minimum"][j],d["maximum"][j],d["point"][j],z["scale"][j])
                if (not math.isclose(w["original"],d["worst"][j],rel_tol=2.e-14,abs_tol=1.e-18)
                        or w["held"]!=(d["misses"][j]==0)):
                    raise ValueError(f"Recorded worst drift disagrees at {group} {seed} row {j+1}")
                if not (0<=d["below"][j]<=size and 0<=d["above"][j]<=size and
                        0<=d["misses"][j]<=size and
                        d["outside"][j]==d["below"][j]+d["above"][j]<=size):
                    raise ValueError("Invalid counts")
                if ((d["below"][j]>0)!=(d["minimum"][j]<z["lower"][j]) or
                        (d["above"][j]>0)!=(d["maximum"][j]>z["upper"][j])):
                    raise ValueError("Inconsistent pilot bounds")


def evaluate(z):
    validate(z)
    summary={}
    for group,subsets in (("camera",("camera",)),("mixed",("mixed",)),("pooled",tuple(N))):
        fits={}
        for seed in FITS:
            data=[z[g][seed] for g in subsets]
            rows=[]
            for j in range(50):
                lo=min(d["minimum"][j] for d in data)
                hi=max(d["maximum"][j] for d in data)
                row=interval(lo,hi,data[0]["point"][j],z["scale"][j])
                # Confirm stability under the binary representation of 1e-5 too.
                rounded=interval(lo,hi,data[0]["point"][j],z["scale"][j],exact(z["tolerance"]))
                if rounded!=row:
                    raise ValueError("Sensitive to the spelling of tolerance")
                rows.append(row)
            fits[seed]=dict(n=sum(d["n"] for d in data),
                    held=[j+1 for j,r in enumerate(rows) if r["held"]],
                    possible=[j+1 for j,r in enumerate(rows) if r["possible"]],
                    within=[j+1 for j in range(50) if all(d["outside"][j]==0 for d in data)],
                    optimum=[r["optimum"] for r in rows],
                    midpoint=[r["midpoint"] for r in rows])
        result=dict(fits=fits)
        for key in ("held","possible","within"):
            result[key]=sorted(set.intersection(*(set(r[key]) for r in fits.values())))
        result["both"]=sorted(set(result["held"]) & set(result["within"]))
        summary[group]=result
    return summary


def serialize(data):
    return json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":"))


def assets(raw):
    z=json.loads(raw)
    summary=evaluate(z)
    report=dict(source=hashlib.sha256(raw).hexdigest(),threshold="1/100000",groups=summary)
    return {"centres.json":serialize(report)+"\n",
            "zones.js":"window.operatingZones="+serialize(dict(measurements=z,report=report))+";\n"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=assets((BOARD/"zones.json").read_bytes())
    for name,body in out.items():
        path=BOARD/name
        if args.check:
            if path.read_bytes()!=body.encode("utf8"):
                raise ValueError(f"Stale result {name}")
        else:
            path.write_text(body,encoding="utf8",newline="\n")
    for group,data in json.loads(out["centres.json"])["groups"].items():
        print(group,"burn-in / best fixed / in range / both",
              [(len(v["held"]),len(v["possible"]),len(v["within"]),
                len(set(v["held"]) & set(v["within"]))) for v in data["fits"].values()],
              "intersection",*(len(data[k]) for k in ("held","possible","within","both")))


if __name__=="__main__":
    main()
