"""Verify all 50 observed values against independent single-sample autodiff."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference,fast):
    count=0
    for file in reference.glob("*/cpu/development.json"):
        copy=fast/file.relative_to(reference)
        if not copy.is_file():
            continue
        ref,alt=[json.loads(p.read_text(encoding="utf8")) for p in (file,copy)]
        assert ref["scenes"]==alt["scenes"]
        for name in ref["scenes"]:
            first,second=ref["summary"][name],alt["summary"][name]
            for key in ("hashes","reference","scale","forecast","paired","operating",
                        "post_burn_forecast","reference_coupler","requested","metrics"):
                if first[key]!=second[key]:
                    raise AssertionError(f"{file} {name} mismatch in {key}")
            assert first["hidden_replay"]<.002 and second["hidden_replay"]<.002
            rel=Path(name.replace(":","_"))/"all.npz"
            with np.load(file.parent/rel) as a,np.load(copy.parent/rel) as b:
                for key in a.files:
                    if key=="replay":
                        continue
                    if not np.array_equal(a[key],b[key]):
                        raise AssertionError(f"{file} {name} mismatch in {key}")
                count+=a["values"].size+a["burn"].size
            print(file.parts[-3],name,first["paired"]["values"]*2,"measurements identical",flush=True)
    if not count:
        raise FileNotFoundError("No corresponding control results")
    print("Compared",count,"numerical measurements",flush=True)
    return count


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,default=Path("results/controlled/101/closed_tangent"))
    p.add_argument("--fast",type=Path,default=Path("results/replayed/101/closed_tangent"))
    a=p.parse_args()
    compare(a.reference,a.fast)
