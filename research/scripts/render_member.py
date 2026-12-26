"""Re-expose a bank trajectory at a new optical resolution, without resizing."""

from pathlib import Path
import argparse
import torch

from lrt.kerr.inference import read_one
from lrt.kerr.movies import expose,movie
from lrt.kerr.training import dump


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank",type=Path,required=True)
    ap.add_argument("--index",type=int,default=0)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--width",type=int,default=1280)
    ap.add_argument("--ss",type=int,default=2)
    ap.add_argument("--fps",type=float,default=24.)
    ap.add_argument("--step",type=float,default=.062)
    ap.add_argument("--lossless",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(4)
    bank,meta=read_one(args.bank,args.index,"cpu")
    size=(args.width,args.width//2)
    n=bank["state"].size(1)
    failed=0
    with movie(args.out,size,args.fps,crf=12,lossless=args.lossless) as write:
        for i,(rgb,miss) in enumerate(expose(bank["state"][0],bank["a"].expand(n),bank["roll"][0],
                bank["yaw"][0],size,ss=args.ss,fov=meta["fov"],pitch=bank["pitch"][0],
                hdr=meta["kind"]=="whirl",fac=args.step)):
            failed+=miss
            write(rgb)
            if i%24==0 or i==n-1:
                print(f"{i+1}/{n}, {failed} unresolved",flush=True)
    dump(args.out.with_suffix(".json"),dict(source=str(args.bank),index=args.index,ss=args.ss,
         step=args.step,width=size[0],height=size[1],fps=args.fps,frames=n,unresolved=failed))


if __name__=="__main__":
    main()
