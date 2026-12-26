"""Build lossless RGB sequences and exact camera trajectories for the video task."""

import argparse
from pathlib import Path
import torch

from lrt.kerr.corpus import SPLITS, generate


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits",nargs="+",choices=list(SPLITS),default=list(SPLITS))
    ap.add_argument("--root",type=Path,default=Path("data/kerr"))
    ap.add_argument("--batch",type=int,default=128)
    ap.add_argument("--ss",type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(4)
    for split in args.splits:
        if (args.root/f"{split}.npz").exists():
            print(f"Using {split} from {args.root}")
            continue
        generate(args.root,split,batch=args.batch,ss=args.ss)


if __name__=="__main__":
    main()
