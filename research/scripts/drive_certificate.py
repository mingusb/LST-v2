"""Check the input bands of Alignment.lean against the two archived cohorts.

The bounds refer to the real-valued measurement equations. The archived
floats specify a region, not a formal error model for GPU arithmetic.
"""
from fractions import Fraction as F
from pathlib import Path
import json

from motion_certificate import constants

ROOT=Path(__file__).resolve().parents[1]
GRID=10000
WIDTH=96
EPS=F(1,100000)
BANDS={"101":(5250,5250,45,1300),"202":(5400,5400,42,7200),"303":(5600,5700,37,8300)}


def squared_step(energy,home):
    """Upper bound on ||h-p||² / ||h||². Allow either variance branch."""
    pi,e=constants()
    if not 0<=home<1 or energy<0:
        raise ValueError("Invalid energy or inhibition band")
    vmin=WIDTH*(1-home)/(2*pi[1]*e[1])
    if vmin<=EPS:
        raise ValueError("The hidden norm can vanish")
    # The ratio (2Dv+eps)/(D(v-eps)) decreases in v. The mean can
    # only increase the denominator of the original squared step.
    return energy*(2*WIDTH*vmin+EPS)/(WIDTH*(vmin-EPS))


def check(data):
    source=(ROOT/"formal/Alignment.lean").read_text(encoding="utf8")
    lines=["def data : Fin 3 → Nat × Nat × Nat × Nat"]
    report=[]
    for j,(seed,(c,d,k,z)) in enumerate(BANDS.items()):
        lines.append(f"  | {j if j<2 else '_'} => ({c},{d},{k},{z})")
        mixed=data["mixed"][seed]
        camera=data["camera"][seed]
        if (data["tolerance"]!=1.e-5 or mixed["point"]!=camera["point"] or
                mixed["n"]!=6960 or camera["n"]!=3840):
            raise ValueError("Different reference or cohort")
        lower=lambda row:F(mixed["point"][row-1])-EPS*F(data["scale"][row-1])
        # Add outward slack to the extrema before testing the sufficient bound.
        def ratio(group):
            return squared_step(F(group["maximum"][23])+EPS,F(group["maximum"][44])+EPS)
        if (lower(36)<F(c,GRID) or lower(41)<F(d,GRID) or
            c+d+100*k!=15000 or z+k*k>=GRID or ratio(mixed)>F(z,GRID)):
            raise ValueError("Uncertified mixed-cohort sign bound for "+seed)
        report.append(dict(seed=seed,observations=mixed["n"],upperSquared=float(ratio(mixed)),
                         used=z/GRID,required=(GRID-k*k)/GRID,
                         freshCovered=ratio(camera)<F(GRID-k*k,GRID)))
    if "\n".join(lines)+"\n" not in source:
        raise ValueError("Mismatched Lean sign thresholds")
    return report


if __name__=="__main__":
    data=json.loads((ROOT/"viewer/data/controllers/zones.json").read_bytes())
    print(json.dumps(check(data),indent=2))
