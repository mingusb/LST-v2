"""Produce disjoint training, development and test windows at native resolution."""

import argparse
from pathlib import Path
import torch
from lrt.kerr.detail_data import render_segments


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--root",type=Path,default=Path("data/detail"))
    ap.add_argument("--sets",nargs="+",default=["dev=48","train=768","test=96"])
    ap.add_argument("--width",type=int,default=512)
    ap.add_argument("--length",type=int,default=6)
    ap.add_argument("--ss",type=int,default=2)
    ap.add_argument("--pack",type=int,default=16)
    args=ap.parse_args()
    torch.set_num_threads(4)
    for setting in args.sets:
        split,n=setting.split("=")
        render_segments(args.data,args.root,split,n=int(n),width=args.width,
                        length=args.length,ss=args.ss,pack=args.pack)


if __name__=="__main__":
    main()
