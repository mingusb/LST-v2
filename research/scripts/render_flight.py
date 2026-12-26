"""Render a silent, physics-driven onboard flight and save the numerical camera."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lrt.kerr.flights import flights
from lrt.kerr.movies import film


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind",choices=("orbit","plunge","north"),default="plunge")
    ap.add_argument("--seed",type=int,default=282)
    ap.add_argument("--random-camera",action="store_true")
    ap.add_argument("--frames",type=int,default=360)
    ap.add_argument("--fps",type=int,default=24)
    ap.add_argument("--width",type=int,default=1280)
    ap.add_argument("--height",type=int,default=640)
    ap.add_argument("--ss",type=int,default=2)
    ap.add_argument("--batch",type=int,default=1)
    ap.add_argument("--fov",type=float)
    ap.add_argument("--step",type=float,default=.062)
    ap.add_argument("--out",type=Path,default=Path("movies/plunge.mp4"))
    args=ap.parse_args()
    torch.set_num_threads(4)
    if args.kind=="north":
        from lrt.kerr.whirl import heading,whirl
        flight,report=whirl(args.frames)
        yaw,pitch=heading(flight)
        flight.yaw=yaw[None]
    else:
        flight=flights(1,args.frames,args.seed,args.kind,hero=not args.random_camera,max_step=.007)
        report=flight.check()
        pitch=torch.zeros_like(flight.yaw[0])
    args.fov=args.fov or (91. if args.kind=="north" else 72.)
    inside=flight.pose[0,:,0] < flight.horizon[0]
    report.update(spin=flight.a.item(),r_plus=flight.horizon.item(),
                  first_frame_inside=int(inside.int().argmax()) if inside.any() else None,
                  fps=args.fps,frames=args.frames,ss=args.ss,fov=args.fov,
                  width=args.width,height=args.height,step=args.step,seed=args.seed,
                  origin="simulator",time="nonuniform in probe proper time")
    print(report)
    bad=film(args.out,flight,(args.width,args.height),args.fps,ss=args.ss,batch=args.batch,
             fov=args.fov,fac=args.step,pitch=pitch,hdr=args.kind=="north")
    report["failed_rays"]=sum(bad)
    args.out.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    np.savez_compressed(args.out.with_suffix(".npz"),**{k:v.numpy() for k,v in vars(flight).items()},
                        pitch=pitch[None].numpy(),pose=flight.pose.numpy(),unresolved=bad)


if __name__=="__main__":
    main()
