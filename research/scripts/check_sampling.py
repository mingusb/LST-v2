"""Check focal-plane refinement against independent dense CUDA renders."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from lrt.kerr.umbra import radial,pixels
from lrt.kerr.supersampling import cells
from lrt.kerr.radiance import render
from lrt.kerr.training import dump


@torch.no_grad()
def evaluate(width,rate):
    device="cuda"
    f,meta=radial()
    frames=[0,91,185,236,290,346]
    height=width//2
    compare=[]
    sheet=[]
    for i in frames:
        env=[v.to(device,torch.float32) for v in (f.state[:,i],f.a,f.roll[:,i],f.yaw[:,i])]
        def capture(ss,refine,stats=None):
            rgb,paths=render(*env,width,height,ss=ss,fac=.062,fov=72.,hdr="shoulder",
                              diagnostics=True,renewal=70.,refinement=refine,sampling=stats)
            if (paths[...,0]<0).any() or (paths[...,8]<0).any() or not torch.isfinite(paths).all():
                raise ArithmeticError("Unresolved image")
            return rgb[0].cpu().numpy()
        stats=[]
        base=capture(2,0)
        active=capture(2,rate,stats)
        dense=capture(rate,0)
        # This evaluation band is determined by the analytic solution only.
        y,x=np.indices((height,width))
        arc=None
        if i<meta["heading_change"]:
            truth=float(pixels(f.pose[0,i,0],meta["release"],width,72.))
            d=np.hypot(y+.5-height/2,x+.5-width/2)
            arc=np.abs(d-truth)<=3.
        def score(image):
            v=np.abs(image-dense)
            return dict(mae=float(v.mean()),rmse=float(np.sqrt((v*v).mean())),
                        rim=None if arc is None else float(v[arc].mean()),
                        max=float(v.max()))
        row=dict(frame=i,base=score(base),active=score(active),detail=stats[0])
        row["fraction_rays"]=(width*height*4+stats[0]["extra_rays"])/(width*height*rate**2)
        print(i,"rays fraction",round(row["fraction_rays"],3),"rim",row["base"]["rim"],"->",row["active"]["rim"],
              "full MAE",row["base"]["mae"],"->",row["active"]["mae"],flush=True)
        sheet.append(np.hstack([base,active,dense]))
        compare.append(row)
    rows=[v for v in compare if v["base"]["rim"] is not None]
    def avg(k):
        return float(np.mean([v[k]["rim"] for v in rows]))
    result=dict(width=width,ss=2,rate=rate,frames=compare,base_rim=avg("base"),active_rim=avg("active"),
                mean_rays_fraction=float(np.mean([v["fraction_rays"] for v in compare])))
    print("Mean on four centered frames",result["base_rim"],result["active_rim"],
          "peak MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)
    Image.fromarray((np.vstack(sheet)*255+.5).astype(np.uint8)).save("plots/sampling.png")
    dump(Path("results/sampling.json"),result)
    if result["active_rim"]>.60*result["base_rim"] or result["mean_rays_fraction"]>.6:
        raise ValueError("Selective quadrature did not reduce edge error enough for its cost")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width",type=int,default=320)
    p.add_argument("--rate",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(1)
    evaluate(a.width,a.rate)
