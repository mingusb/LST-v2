"""Score checkpoints on whole, independent trajectories."""

import argparse
from pathlib import Path
import torch
from lrt.kerr.training import load_net
from lrt.kerr.assessment import score


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folders",type=Path,nargs="+",required=True)
    ap.add_argument("--data",type=Path,default=Path("data/kerr"))
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--splits",nargs="+",default=["dev","whirl_dev"])
    ap.add_argument("--modes",nargs="+",choices=["clean","rgb","nav","rgb_gap","free"],
                    default=["clean","nav","rgb_gap","free"])
    ap.add_argument("--accelerate",action="store_true",help="Capture the repeated temporal query on CUDA")
    ap.add_argument("--skip-complete",action="store_true",help="Reuse existing whole-split results")
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    for folder in args.folders:
        print(folder)
        model,cfg=load_net(folder,args.device)
        for split in args.splits:
            if args.skip_complete and (folder/"scores"/(split+".json")).is_file():
                import json
                existing=json.loads((folder/"scores"/(split+".json")).read_text(encoding="utf-8"))
                if split in ("twins","twins_dev") or set(args.modes).issubset(existing):
                    print(f"Reusing {split}",flush=True)
                    continue
            scores=score(model,args.data,folder/"scores",split=split,modes=args.modes,accelerate=args.accelerate)
            if split=="twins":
                print(scores)


if __name__=="__main__":
    main()
