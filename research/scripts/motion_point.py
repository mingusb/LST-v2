"""Freeze the seven repeatable motion targets and retain the original goal."""
import argparse
import json
import hashlib
from pathlib import Path
from lrt.kerr.stationarity import feasibility,stationary_reference


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    a.add_argument("--out",type=Path,default=Path("results/motion_reference.json"))
    args=a.parse_args()
    p=json.loads(args.profile.read_text(encoding="utf-8"))
    data=(p["center"],p["scale"],p["width"])
    info=dict(profile=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
              original=feasibility(*data),candidate=stationary_reference(*data))
    if args.out.exists() and json.loads(args.out.read_text())!=info:
        raise ValueError("A previously frozen point differs. Supply a separate output.")
    text=json.dumps(info,indent=2,allow_nan=False)
    args.out.write_text(text,encoding="utf-8")
    print(text)
