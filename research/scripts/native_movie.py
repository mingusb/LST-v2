"""One-step, native-raster RGB forecasts from raw movie frames."""

from pathlib import Path
import argparse
import torch

from lrt.kerr.native import native_video


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--detail",type=Path)
    ap.add_argument("--compare",type=Path,help="Check detector and pose consistency with a prediction.npz")
    ap.add_argument("--fps",type=float,default=24.)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--lossless",action="store_true")
    ap.add_argument("--stabilize",action="store_true",help="Project motion onto a similarity at detected arcs")
    ap.add_argument("--sky",action="store_true",help="Transport fine sky detail using the predicted flow")
    ap.add_argument("--phase",action="store_true",help="Align sky detail using measured correlations between past frames")
    ap.add_argument("--controller",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1 if args.controller else 4)
    torch.set_float32_matmul_precision("highest")
    native_video(args.model,args.input,args.output,fps=args.fps,device=args.device,
                 refiner=args.detail,lossless=args.lossless,compare=args.compare,
                 stabilize=args.stabilize,sky="phase" if args.phase else args.sky,
                 controller=args.controller)


if __name__=="__main__":
    main()
