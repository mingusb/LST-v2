"""Check the two-window motion constraint against the three frozen burn points.

The four-band exclusion uses only fractions, integer square roots and
outward rounding. The real trigonometric factors are enclosed using
alternating series. The experimental alternatives use ordinary double
precision and are never fed back into the recorded results.
"""
from fractions import Fraction as F
from math import ceil,factorial,floor,isqrt
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BOARD=ROOT/"viewer/data/controllers"
PROFILE=ROOT/"results/video_calibration/p1/profile.json"
SPEC=importlib.util.spec_from_file_location("repeatable",ROOT/"src/lrt/kerr/repeatable.py")
repeatable=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repeatable)
Q=100_000_000
EPS=Q//100000
FLOOR=Q//1000
FITS=("101","202","303")
# A wider band strengthens the exclusion. It contains the reported tolerance.
RADIUS=F(1,10000)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arctan(d):
    """Bound atan(1/d) for d >= 2 by the 16- and 17-term partial sums."""
    assert d>=2
    low=sum(F((-1)**i,d**(2*i+1)*(2*i+1)) for i in range(16))
    return low,low+F(1,d**33*33)


def constants():
    # Machin's identity and a geometric upper bound for the tail of exp(1).
    a,b=arctan(5)
    c,d=arctan(239)
    pi=(16*a-4*d,16*b-4*c)
    first=sum(F(1,factorial(k)) for k in range(21))
    e=(first,first+F(22,21*factorial(21)))
    # Use short, outward-rounded enclosures before the cosine series.
    unit=10**20
    return tuple((F(floor(lo*unit),unit),F(ceil(hi*unit),unit)) for lo,hi in (pi,e))


def cosine(x):
    if not 0<=x<=1:
        raise ValueError("Cosine certificate requires an angle in [0,1] radians")
    lo=sum((-1)**i*x**(2*i)/factorial(2*i) for i in range(10))
    return lo,lo+x**20/factorial(20)


def band(a,b):
    if not 0<=a<=b:
        raise ValueError("Expected a positive closed interval")
    return floor(a*Q),ceil(b*Q)


def add(x,y):
    return x[0]+y[0],x[1]+y[1]


def mul(x,y):
    return x[0]*y[0]//Q,(x[1]*y[1])//Q+1


def root(x):
    return isqrt(x[0]*Q),isqrt(x[1]*Q)+1


def inputs(point,scale):
    pi,e=constants()
    v=band(48/(pi[1]*e[1]),48/(pi[0]*e[0]))
    def row(k):
        value=F(point[k-1])
        tolerance=F(scale[k-1])*RADIUS
        return value-tolerance,value+tolerance
    low,high=row(45)
    ta,tb=row(47)
    c=band(cosine(pi[1]*tb)[0],cosine(pi[0]*ta)[1])
    if not (0<c[0] and c[1]<999*Q//1000 and 0<low<=high<1):
        raise ValueError("Clipped angle or variance outside the certified case")
    return dict(energy=band(*row(24)),jerk=band(*row(30)),turn=c,critical=v,
                small=band(1-high,1-low),large=band(1+low,1+high))


def speed(b,high):
    crit=mul(b["critical"],b["large" if high else "small"])
    return mul(b["energy"],add(mul((192*Q,192*Q),crit),(EPS,EPS)))


def proof(b,high_before,high_now):
    previous=speed(b,high_before)
    now=speed(b,high_now)
    eps=(EPS,EPS)
    base=root(add(now,eps))
    product=root(add(mul(previous,now),mul(eps,eps)))
    t=mul(b["jerk"],add(base,(FLOOR,FLOOR)))
    side=add(mul(t,t),mul(mul((2*Q,2*Q),b["turn"]),product))
    other=add(add(previous,now),eps)
    gap=max(side[0]-other[1],other[0]-side[1])
    if gap<=0:
        raise ArithmeticError("The exclusion is inconclusive")
    return dict(base=base,product=product,left=side,right=other,gap=gap)


def report():
    pilot=json.loads(PROFILE.read_bytes())
    scale=pilot["scale"]
    results={}
    for seed in FITS:
        source=ROOT/"results/video/p1"/seed/"closed_path/retention_dev/report.json"
        frozen=json.loads(source.read_bytes())
        if frozen["signature"]["profile"]!=digest(PROFILE) or not frozen["locked"]:
            raise ValueError("Different operating profile or checkpoint policy")
        point=frozen["burn_point"]
        b=inputs(point,scale)
        tests={a+c:proof(b,a=="1",c=="1") for a in "01" for c in "01"}
        alternatives=[repeatable.plan(point,scale,change=k) for k in (30,47)]
        results[seed]=dict(report=digest(source),bounds=b,checks=tests,
                           proposals=alternatives)
    return dict(profile=digest(PROFILE),tolerance=str(RADIUS),grid=Q,records=results)


def lean(data):
    pair=lambda r:"⟨"+str(r[0])+","+str(r[1])+"⟩"
    lines=["def bounds : Fit → Bands"]
    for seed,row in data["records"].items():
        lines.append("  | .s"+seed+" => ⟨"+",".join(map(pair,row["bounds"].values()))+"⟩")
    lines.extend(["","def roots : Fit → Bool → Bool → Enclosure"])
    for seed,row in data["records"].items():
        for key,c in row["checks"].items():
            args=", ".join("true" if k=="1" else "false" for k in key)
            lines.append(f'  | .s{seed}, {args} => ⟨{pair(c["base"])},{pair(c["product"])}⟩')
    return "\n".join(lines)


def encoded(data):
    return json.dumps(data,separators=(",",":"),allow_nan=False)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--lean-data",action="store_true",help="Print the integer inputs to Motion.lean")
    a=p.parse_args()
    data=report()
    if a.lean_data:
        print(lean(data))
        return
    file=BOARD/"motion_certificate.json"
    if a.check:
        if file.read_bytes()!=encoded(data).encode("utf8"):
            raise ValueError("Stale motion report")
        if lean(data) not in (ROOT/"formal/Motion.lean").read_text(encoding="utf8"):
            raise ValueError("Changed Lean inputs")
    else:
        file.write_text(encoded(data),encoding="utf8",newline="\n")
    for fit,r in data["records"].items():
        print(fit,"minimum interval gap",min(c["gap"] for c in r["checks"].values())/Q,
              "jerk proposal",r["proposals"][0]["values"][1])


if __name__=="__main__":
    main()
