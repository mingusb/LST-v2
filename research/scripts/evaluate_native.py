"""Score actual decoder, arc control and transported sky on held-out native windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lrt.kerr.detail import load_detail
from lrt.kerr.detail_train import Clips,rgb,scores
from lrt.kerr.limb import detect_arc,constraint
from lrt.kerr.native import grid
from lrt.kerr.stars import carry_sky,align_sky,points,compare_points
from lrt.kerr.training import dump,load_net
from score_limb import measure,compare


def aggregate(rows,method,contours):
    m=rows.mean(0,dtype=np.float64)
    pred,truth,matched,found=rows[:,4:].sum(0,dtype=np.float64)
    precision=matched/max(1.,pred)
    recall=found/max(1.,truth)
    arc=[x[method] for x in contours]
    rms=[x["rms_shape_px"] for x in arc if x["rms_shape_px"] is not None]
    return dict(mae=float(m[0]),mse=float(m[1]),edge_mae=float(m[2]),ssim=float(m[3]),
          predicted_peaks=int(pred),reference_peaks=int(truth),precision=float(precision),
          recall=float(recall),f1=float(2*recall*precision/max(1e-9,recall+precision)),
          rim_error_px=float(np.mean([x["mean_px"] for x in arc])) if arc else None,
          matched=float(sum(x["matched"] for x in arc)/sum(x["visible"] for x in arc)) if arc else None,
          rms_shape_px=float(np.mean(rms)) if rms else None,shape_samples=len(rms))


@torch.no_grad()
def run(args):
    model,cfg=load_net(args.model,args.device)
    data=Clips(args.data/f"{args.split}_{args.width}",model,args.device)
    net=load_detail(args.detail,args.device,args.model).eval()
    paths=["raw","constrained","sky","phase","subpixel","peaks","hold"]
    fieldnames=["mae","mse","edge_mae","ssim","predicted_peaks","actual_peaks","matched","found"]
    stats=[]
    contours=[]
    geometry={}
    # A single frame can appear in several pairs. The detector is a
    # deterministic function of that image alone. Only the scorer reads a
    # target arc, after all versions have formed their predictions.
    def pixel(index):
        return data.pixels[index].cpu().numpy()
    def limb(index):
        if index not in geometry:
            geometry[index]=detect_arc(pixel(index))
        return geometry[index]
    tolerance=max(1,int(round(args.width/400)))
    for indices in torch.arange(data.size).split(args.batch):
        start=(indices//data.m*data.T+indices%data.m).tolist()
        p,c,field,fill,h,t=data.sample(indices)
        masks=torch.tensor(np.stack([constraint(limb(i),limb(i+1)) for i in start]),device=args.device)
        p,c,t=rgb(p),rgb(c),rgb(t)
        raw=net(p,c,field,fill,h)
        guarded,v=net(p,c,field,fill,h,limb=masks,return_flow=True)
        stars=carry_sky(c,guarded,v,grid(*c.shape[-2:],c.device,c.dtype))
        aligned=align_sky(p,c,guarded,v,grid(*c.shape[-2:],c.device,c.dtype))
        refined=align_sky(p,c,guarded,v,grid(*c.shape[-2:],c.device,c.dtype),refine=True)
        peaks=align_sky(p,c,guarded,v,grid(*c.shape[-2:],c.device,c.dtype),refine="peaks")
        candidates=(raw,guarded,stars,aligned,refined,peaks,c)
        truth=points(t)
        out=torch.stack([torch.cat((scores(x,t),compare_points(points(x),truth,tolerance)),-1)
                         for x in candidates],1)
        stats.append(out.cpu().numpy())
        for local,i in enumerate(start):
            arc=limb(i+2)
            if arc is not None and arc.coverage>=.36:
                ref,theta,tol=measure(pixel(i+2),arc)
                radius=arc.r*args.width/64.
                ref[np.abs(ref-radius)>.035*radius]=np.nan
                if np.isfinite(ref).sum()>=90:
                    row=dict(index=int(indices[local]),target_index=i+2)
                    for method,x in zip(paths,candidates):
                        colors=(x[local].permute(1,2,0)*255.).round().byte().cpu().numpy()
                        candidate,_,_=measure(colors,arc)
                        row[method]=compare(ref,candidate,theta,tol)
                    contours.append(row)
        if int(indices[-1])+1==data.size or (int(indices[-1])+1)%32==0:
            print(args.split,args.width,int(indices[-1])+1,"/",data.size,flush=True)
    results=np.concatenate(stats)
    if not np.isfinite(results).all():
        raise ArithmeticError("Invalid native-frame measurement")
    summary={k:aggregate(results[:,i],k,contours) for i,k in enumerate(paths)}
    for k,m in summary.items():
        print(k," ".join(f"{key}={float(m[key]):.5f}" for key in ("mae","ssim","precision","recall","f1")),
              "rim",m["rim_error_px"],m["rms_shape_px"],flush=True)
    folder=args.out/f"{args.split}_{args.width}"
    folder.mkdir(parents=True,exist_ok=True)
    dump(folder/"metrics.json",dict(split=args.split,width=args.width,
         height=args.width//2,model=cfg.variant,seed=cfg.seed,decoder=net.ablation,
         targets=data.size,windows=len(data.windows),length=data.m,
         tolerance_px=tolerance,contour_targets=len(contours),per_method=summary,
         contour_scores=contours))
    np.savez_compressed(folder/"scores.npz",scores=results,methods=paths,metrics=fieldnames,
         source=[x["source"] for x in data.windows],flight=[x["index"] for x in data.windows],
         start=[x["first"] for x in data.windows])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("results/video/p1/101/full"))
    parser.add_argument("--detail",type=Path,default=Path("results/detail_hd/full/detail.pt"))
    parser.add_argument("--out",type=Path,default=Path("results/native_comparison"))
    parser.add_argument("--width",type=int,default=1280)
    parser.add_argument("--data",type=Path,default=Path("data/detail"))
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--split",choices=("test","dev"),default="dev")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run(args)
