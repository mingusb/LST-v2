"""Reproducible spatial pass-count comparisons and component ablations."""

import argparse
import hashlib
import gc
from pathlib import Path
import torch

from lrt.kerr.training import Training,train,training_banks
from lrt.kerr.vision import ARMS
from lrt.kerr.maintenance import GUARDED
from lrt.kerr.corpus import load_bank
from lrt.operating import OperatingProfile
from lrt.objectives import POLICIES
from lrt.kerr.probes import fixed_clips


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=["full"])
    ap.add_argument("--passes",nargs="+",type=int,default=[3])
    ap.add_argument("--seeds",nargs="+",type=int,default=[101])
    ap.add_argument("--root",type=Path,default=Path("results/video"))
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--objective-set",choices=POLICIES,default="all50",
                    help="Choose all50, fixed38 (camera fixed point), or zone29 (all pilot intervals). All 50 are audited.")
    ap.add_argument("--device",default="cuda")
    for field in ("length","steps","student","horizon","burn","batch","anchor_every","width"):
        ap.add_argument("--"+field.replace("_","-"),type=int,default=getattr(Training,field))
    ap.add_argument("--lr",type=float,default=Training.lr)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--matched",action="store_true",help="8-state probes with one withheld outcome")
    ap.add_argument("--profile",type=Path,help="Frozen profile from independent calibration recordings")
    ap.add_argument("--event",action="store_true",help="Include launch-tail sampling and horizon loss")
    ap.add_argument("--multirate",action="store_true",
                    help="Include two additional banks at the sampling rates of the films")
    ap.add_argument("--original",action="store_false",dest="expanded",
                    help="Original direct RGB decoder and unexpanded patch inputs")
    ap.add_argument("--eager",action="store_true")
    args=ap.parse_args()
    if args.objective_set!="all50":
        # An experiment cannot accidentally overwrite or reuse the original weights.
        args.root=args.root/args.objective_set
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    banks=training_banks(args.data,args.device,args.pilot,args.multirate)
    validation={k:v[:32] for k,v in load_bank(args.data/"dev.npz",args.device).items()}
    if args.profile:
        args.matched=True
    profile=OperatingProfile.read(args.profile) if args.profile else None
    shared={k:v for k,v in vars(args).items() if k in Training.__dataclass_fields__}
    if profile:
        shared["profile_hash"]=hashlib.sha256(args.profile.read_bytes()).hexdigest()
    clips=fixed_clips(args.data,args.device) if args.matched else None
    for seed in args.seeds:
        for count in args.passes:
            for variant in args.arms:
                matched=variant.replace("closed_","fixed_")
                torch.set_float32_matmul_precision("highest" if matched in GUARDED or variant in ("lagged","tangent") else "high")
                options=dict(shared,variant=variant,passes=count,seed=seed,capture=not args.eager)
                if variant=="strong_anchor":
                    options["anchor_every"]=max(1,args.anchor_every//4)
                if variant=="no_burn":
                    options["burn"]=0
                if variant=="no_anchor":
                    options["anchor_every"]=0
                if variant=="no_student":
                    options["steps"]+=options["student"]
                    options["student"]=0
                cfg=Training(**options)
                folder=args.root/f"p{count}"/str(seed)/variant
                train(folder,cfg,banks,validation,args.device,profile=profile,clips=clips,calibration_root=args.data)
                gc.collect()
                if args.device=="cuda":
                    torch.cuda.empty_cache()


if __name__=="__main__":
    main()
