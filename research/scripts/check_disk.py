"""Compare the short- and long-time spatial frequencies in the gas emission field."""
import json
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from lrt.kerr.radiance import _renew,_filaments


def measure(n,log_r,phi):
    # Gradients along log radius and azimuth have the same local length unit.
    r=float((log_r[0,1,0]-log_r[0,0,0]))
    a=float((phi[0,0,1]-phi[0,0,0]))
    radial=(n.diff(dim=1)/r).square().mean().sqrt()
    angular=(n.diff(dim=2)/a).square().mean().sqrt()
    return dict(radial=float(radial),angular=float(angular),ratio=float(radial/angular),
                contrast=float(n.std()))


def main():
    torch.set_num_threads(1)
    table=torch.randn(1,1,512,512,generator=torch.Generator().manual_seed(146291))
    table=F.pad(table,(0,1,0,1),mode="circular")
    a=.4741968517107674
    r,p=torch.meshgrid(torch.linspace(.05,1.,384),torch.linspace(-math.pi,math.pi,1536),indexing="ij")
    r=r[None]
    p=p[None]
    omega=1/((4.35*r.exp())**1.5+a)
    observations=[]
    for time in (0.,70.,140.,300.,600.,900.,1000.,1050.,1100.):
        basic=_filaments(p-omega*time,r,table)
        renewed=_renew(p,omega,torch.full_like(r,time),r,table,70.)
        result=dict(t=time,benchmark=measure(basic,r,p),renewed=measure(renewed,r,p))
        print(round(time),*(round(result[k]["ratio"],3) for k in ("benchmark","renewed")),flush=True)
        observations.append(result)
    Path("results/disk_geometry.json").write_text(json.dumps(dict(period=70,noise_seed=146291,
         diagnostic="RMS log-radius gradient divided by RMS angular gradient",samples=observations),
         indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
