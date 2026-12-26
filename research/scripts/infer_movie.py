"""Forecast a black-hole movie from RGB, optionally project the predicted camera."""

import argparse
from pathlib import Path
import json
import torch

from lrt.kerr.inference import infer,render_estimates


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,help="Folder with model.pt")
    ap.add_argument("--input",type=Path,help="RGB video read through ffmpeg, matching the 2:1 camera")
    ap.add_argument("--bank",type=Path,help="Bank member as source, or label file to accompany --input")
    ap.add_argument("--index",type=int,default=0)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--mode",choices=("clean","rgb_gap","nav"),default="clean")
    ap.add_argument("--blind",type=int,nargs=2,metavar=("START","STOP"))
    ap.add_argument("--every",type=int,default=16,help="Live-state sample interval, zero disables")
    ap.add_argument("--fps",type=float,default=24.)
    ap.add_argument("--render",action="store_true")
    ap.add_argument("--render-only",action="store_true")
    ap.add_argument("--width",type=int,default=960)
    ap.add_argument("--ss",type=int,default=2)
    ap.add_argument("--batch",type=int,default=1)
    ap.add_argument("--step",type=float,default=.062)
    ap.add_argument("--stripe",type=int,default=0)
    ap.add_argument("--fov",type=float)
    ap.add_argument("--hdr",action=argparse.BooleanOptionalAction,default=None)
    ap.add_argument("--controller",type=Path,help="Verified pose readout and its closed-loop law")
    args=ap.parse_args()
    torch.set_num_threads(1 if args.controller else 4)
    torch.set_float32_matmul_precision("highest")
    if not args.render_only:
        if not args.model:
            ap.error("Specify --model, or use --render-only with an existing prediction")
        report=infer(args.model,args.out,source=args.input,bank=args.bank,index=args.index,
                     device=args.device,mode=args.mode,fps=args.fps,fov=args.fov,hdr=args.hdr,
                     interval=args.every,blind=args.blind,controller=args.controller)
        print(json.dumps(report,indent=2),flush=True)
    if args.render_only or args.render:
        if args.width%4 or args.width<16 or args.ss<1:
            ap.error("Use a width >= 16 divisible by four and a positive sampling factor")
        render_estimates(args.out,args.width,args.ss,args.batch,args.device,args.step,stripe=args.stripe)


if __name__=="__main__":
    main()
