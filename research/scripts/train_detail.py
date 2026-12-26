"""Fit or evaluate the full-resolution head of a frozen video LRT."""

from pathlib import Path
import argparse
import torch
from lrt.kerr.training import load_net
from lrt.kerr.live import activate
from lrt.kerr.detail import load_detail
from lrt.kerr.detail_train import Clips,Options,evaluate,fit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--data",type=Path,default=Path("data/detail"))
    ap.add_argument("--device",default="cuda")
    for key in ("batch","steps","seed","limit","width"):
        ap.add_argument("--"+key,type=int,default=getattr(Options,key))
    ap.add_argument("--lr",type=float,default=Options.lr)
    ap.add_argument("--ablation",choices=["full","no_lrt","no_previous"],default="full")
    ap.add_argument("--resident",action="store_true")
    ap.add_argument("--eager",action="store_true")
    ap.add_argument("--init",default="")
    ap.add_argument("--evaluate",choices=["test","dev"])
    ap.add_argument("--controller",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1 if args.controller else 4)
    torch.set_float32_matmul_precision("highest" if args.evaluate or args.controller else "high")
    if args.evaluate:
        model,_=load_net(args.model,args.device)
        active=activate(args.model,args.controller,device=args.device)
        data=Clips(args.data/f"{args.evaluate}_{args.width}",model,args.device,active=active)
        head=load_detail(args.out/"detail.pt",args.device,args.model,controller=args.controller)
        print(evaluate(head,data,args.batch,folder=args.out/f"{args.evaluate}_{args.width}"))
    else:
        settings=Options(graph=not args.eager,**{k:v for k,v in vars(args).items()
                                                if k in Options.__dataclass_fields__})
        fit(args.model,args.out,args.data,settings,args.device,controller=args.controller)


if __name__=="__main__":
    main()
