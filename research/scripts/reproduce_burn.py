"""Reproduce pre-serialization burns in a separate archive, retaining original logs."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from lrt.kerr.training import train,Training,training_banks,dump
from lrt.kerr.probes import fixed_clips
from lrt.operating import OperatingProfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    checked=[]
    profile=OperatingProfile.read(args.profile)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    banks=training_banks(args.data,"cuda",False,True)
    clips=fixed_clips(args.data,"cuda")
    for name in args.arms:
        folder=args.root/name
        path=folder/"training.json"
        old=json.loads(path.read_text(encoding="utf-8"))
        settings=Training(**old["settings"])
        if (not settings.multirate or settings.pilot or settings.profile_hash!=digest(args.profile)
                or not settings.matched or settings.variant!=name):
            raise ValueError("Incompatible original run")
        replica=folder/"reproduction"
        if (folder/"after_burn.pt").exists() or (replica/"verified.json").exists():
            raise FileExistsError(f"Burn already available at {folder}")
        evidence=train(replica,settings,banks,None,"cuda",profile=profile,clips=clips,end_after_burn=True)
        if (evidence["settings"]!=old["settings"] or evidence["burn"]!=old["burn"] or
            any(evidence["phases"][k]!=old["phases"][k] for k in ("initial","after_burn"))):
            raise ValueError(f"Could not reproduce every initial and post-burn value at {folder}")
        evidence["original"]=digest(path)
        evidence["sha256"]=digest(replica/"after_burn.pt")
        dump(replica/"verified.json",evidence)
        checked.append(name)
        print("Reproduced all",len(old["burn"]["loss"]),"updates and both sets of 12 clips",folder,flush=True)
        torch.cuda.empty_cache()
    print("Checked",checked)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("results/video/p1/101"))
    ap.add_argument("--arms",nargs="+",default=["no_criticality","original_targets"])
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    run(ap.parse_args())
