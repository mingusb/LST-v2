"""Freeze pilot-derived operating intervals without consulting the test set."""

from pathlib import Path
import argparse
import torch
from lrt.kerr.training import load_net
from lrt.kerr.probes import calibrate,fixed_clips,replay


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path("results/video_calibration"))
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--device",default="cpu")
    args=ap.parse_args()
    torch.set_num_threads(2)
    model,_=load_net(args.pilot,args.device)
    for clip in fixed_clips(args.data,args.device,n=2):
        err,delta=replay(model,clip[None])
        print("replay",err,delta.max(),int(delta.argmax())+1,flush=True)
        if err>.002 or delta.max()>.015:
            raise ArithmeticError("Training and live diagnostics differ")
    report=calibrate(model,args.pilot,args.data,args.out)
    print(report.provenance)


if __name__=="__main__":
    main()
