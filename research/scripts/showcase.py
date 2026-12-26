"""Render a radial control and compare optional disk shading at fixed camera events."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from lrt.kerr.flights import Flight
from lrt.kerr.movies import expose,film
from lrt.kerr.native import movie_camera
from lrt.kerr.training import dump
from lrt.kerr.umbra import radial,vacuum_check


def trajectory(args):
    if args.flight=="flyby":
        from lrt.kerr.scattering import flyby,RETRO,PRO
        return flyby(args.n,PRO if args.prograde else RETRO,args.track,args.roll,sweep=args.sweep)
    if args.flight=="round":
        f,meta=radial(n=args.n,lat=args.lat,az=args.az,roll=args.roll,release=args.release)
        if args.center:
            f.yaw.zero_()
            p=torch.linspace(0.,1.,args.n,dtype=f.roll.dtype)
            f.roll[0]=args.roll+.22*(p*3.9).sin()
            meta.update(heading_change=args.n,centered=True)
        meta.update(outer=args.outer,azimuth=args.az)
        return f,torch.zeros_like(f.yaw),meta
    with np.load("movies/ignition.npz") as data:
        f=Flight(**{k:torch.from_numpy(data[k]) for k in Flight.__annotations__})
        pitch=torch.from_numpy(data["pitch"])
    source=json.loads(Path("movies/ignition.json").read_text(encoding="utf-8"))
    source["origin"]="alternate re-exposure of the recorded controlled trajectory"
    return f,pitch,source


def stills(f,pitch,meta,args,frames):
    idx=torch.tensor(frames,device="cpu",dtype=torch.long)
    width=args.width
    height=width//2
    options=[(None,False),(args.renewal,False),(args.renewal,True)] if args.compare else [(args.renewal,args.hdr)]
    sheet=np.empty((len(idx)*height,len(options)*width,3),np.uint8)
    if max(frames)>=f.state.shape[1] or min(frames)<0:
        raise IndexError("Frame not in flight")
    rows=[]
    for k,(renewal,hdr) in enumerate(options):
        sampling=[]
        stream=expose(f.state[0,idx],f.a.expand(len(idx)),f.roll[0,idx],f.yaw[0,idx],
                      (width,height),ss=args.ss,fac=args.step,fov=args.fov,pitch=pitch[0,idx],
                      renewal=renewal,hdr=hdr,refinement=args.refine,sampling=sampling,outer=args.outer)
        stats=[]
        for i,(img,errors) in enumerate(stream):
            if errors:
                raise ArithmeticError(f"{errors} unresolved samples at {frames[i]}")
            sheet[height*i:height*(i+1),k*width:(k+1)*width]=img
            stats.append(dict(frame=frames[i],avg=float(img.mean()),saturated=float((img.max(2)>=253).mean())))
        print("Setting",k,"renewal",renewal,"hdr",hdr,"max memory MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)
        rows.append(dict(renewal=renewal,hdr=hdr,frames=stats,sampling=sampling))
    path=args.out or Path("plots")/(args.flight+"_survey.png")
    if path.suffix!=".png":
        raise ValueError("Use a PNG for rendered snapshots")
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(sheet).save(path)
    dump(path.with_suffix(".json"),dict(width=width,ss=args.ss,refinement=args.refine,fov=args.fov,
                                      columns=rows,trajectory=meta))


def record(f,pitch,meta,args):
    path=args.out or Path("movies")/("umbra.mp4" if args.flight=="round" else "renewal.mp4")
    if path.suffix!=".mp4":
        raise ValueError("Use an MP4 path")
    bank=args.bank or Path("data/kerr")/(args.flight+".npz" if args.flight=="round" else "renewal.npz")
    if path.stem=="ignition" or bank.stem=="burn":
        raise ValueError("The original mission camera is preserved separately")
    size=args.width,args.width//2
    n=f.state.shape[1]
    sampling=[]
    failures=film(path,f,size,24,ss=args.ss,fac=args.step,fov=args.fov,pitch=pitch[0],hdr=args.hdr,
                  renewal=args.renewal,refinement=args.refine,sampling=sampling,outer=args.outer,
                  stripe=args.stripe)
    extra=sum(q["extra_rays"] for q in sampling)
    meta.update(fps=24,width=size[0],height=size[1],frames=n,ss=args.ss,fov=args.fov,
                step=args.step,failed_rays=sum(failures),total_rays=int(np.prod(size))*args.ss**2*n+extra,
                refinement=args.refine,extra_rays=extra,
                hdr=args.hdr,renewal=args.renewal,kind=args.flight,outer=args.outer,stripe=args.stripe)
    arrays={k:v.numpy() for k,v in vars(f).items()}
    arrays.update(pose=f.pose.numpy(),pitch=pitch.numpy())
    dump(path.with_suffix(".json"),meta)
    np.savez_compressed(path.with_suffix(".npz"),**arrays,unresolved=failures,
                        extra_rays=np.array([q["extra_rays"] for q in sampling],dtype=np.int64))
    if sum(failures):
        raise ArithmeticError("Unresolved rays in the movie")
    detector=movie_camera(path,"cuda").cpu().numpy()
    if detector.shape[1]!=n:
        raise ArithmeticError("Decoded frame count disagrees")
    bank.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(bank,**arrays,frames=detector,config=json.dumps(meta))
    dump(bank.with_suffix(".json"),meta)
    print("Saved",n,"frames",path,"and",bank,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--ss",type=int,default=2)
    p.add_argument("--fov",type=float,default=72.)
    p.add_argument("--step",type=float,default=.062)
    p.add_argument("--n",type=int,default=360)
    p.add_argument("--lat",type=float,default=.127)
    p.add_argument("--az",type=float,default=-.025)
    p.add_argument("--center",action="store_true",help="Maintain a radial line of sight even after crossing")
    p.add_argument("--outer",type=float,default=16.,help="Outer disk radius in M, zero removes the entire disk")
    p.add_argument("--release",type=float,default=29.)
    p.add_argument("--roll",type=float,default=-.126)
    p.add_argument("--flight",choices=["round","burn","flyby"],default="round")
    p.add_argument("--prograde",action="store_true")
    p.add_argument("--track",type=float,default=1.)
    p.add_argument("--sweep",type=float,default=0.)
    p.add_argument("--renewal",type=float,default=70.)
    tone=p.add_mutually_exclusive_group()
    tone.add_argument("--hdr",action="store_true")
    tone.add_argument("--shoulder",dest="hdr",action="store_const",const="shoulder")
    p.add_argument("--refine",type=int,default=0)
    p.add_argument("--stripe",type=int,default=0,help="Limit intermediate radiance buffers to this many ray rows")
    p.add_argument("--stills",nargs="*",type=int)
    p.add_argument("--compare",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--vacuum",action="store_true")
    args=p.parse_args()
    if args.width<64 or args.width%4 or args.ss<1 or not 1.<args.fov<175.:
        p.error("Width must be a multiple of four. Check the view and sampling.")
    if args.center and args.flight!="round":
        p.error("Centered pointing is only defined for radial cameras")
    if args.outer!=0. and args.outer<=6.:
        p.error("Use zero for vacuum or a disk extending outside 6 M")
    if (args.center or args.outer!=16.) and args.out is None:
        p.error("Choose an output path separate from the earlier control film")
    if (args.center or args.outer!=16.) and args.stills is None and not args.vacuum and args.bank is None:
        p.error("Save this distinct flight to its own camera bank")
    if args.flight=="flyby" and args.stills is None and (not args.bank or not args.out):
        p.error("Save the flyby to its own path and camera bank")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    f,pitch,meta=trajectory(args)
    if args.vacuum:
        if args.flight!="round":
            p.error("Analytic comparison requires a radial trajectory")
        result=vacuum_check(f,meta,width=args.width,fov=args.fov,step=args.step)
        dump(args.out or Path("results/vacuum.json"),result)
        print("Compared",result["rays"],"rays, errors",result["errors"],"max px",result["max_discrepancy_px"])
        return
    if args.stills is not None:
        frames=args.stills or ([0,89,238,240,319,421,465,512] if args.flight=="burn"
                                else [0,89,153,208,244,284,325,346])
        stills(f,pitch,meta,args,frames)
    else:
        if args.compare:
            p.error("Comparison requires --stills")
        record(f,pitch,meta,args)


if __name__=="__main__":
    main()
