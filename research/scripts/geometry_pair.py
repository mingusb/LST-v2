"""Compare two recordings of the same freely falling camera, with and without gas."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import imageio_ffmpeg as ff

from lrt.kerr.geometry import camera
from lrt.kerr.optics import trace_cuda,isco
from lrt.kerr.umbra import angle,pixels
from site_video import checksum


def read_pair(root):
    result=[]
    for key in ("eclipse","flare"):
        file=root/(key+".mp4")
        meta=json.loads(file.with_suffix(".json").read_text(encoding="utf8"))
        with np.load(file.with_suffix(".npz")) as data:
            series={k:torch.from_numpy(data[k]) for k in
                    ("state","pose","a","tau","E","roll","yaw","pitch","plunge")}
            if data["unresolved"].any() or meta["failed_rays"] or meta["spin"]!=0:
                raise ValueError("These must be resolved Schwarzschild paths")
            if not meta["centered"] or series["yaw"].any() or series["pitch"].any():
                raise ValueError("The analytical circle requires an inward-pointing camera")
        if ff.count_frames_and_secs(str(file))[0]!=meta["frames"] or len(series["state"][0])!=meta["frames"]:
            raise ValueError("Frame count mismatch")
        result.append((meta,series,checksum(file)))
    (m,x,first),(other,y,second)=result
    for k in ("width","height","fps","frames","spin","fov","release","step","ss","refinement",
              "first_frame_inside","cross_tau","hdr","renewal","azimuth"):
        if m[k]!=other[k]:
            raise ArithmeticError("Camera mismatch "+k)
    if m["outer"]!=0 or other["outer"]<=6 or first==second:
        raise ValueError("Missing comparison with the disk")
    if not all(torch.equal(v,y[k]) for k,v in x.items()):
        raise ValueError("Observer events differ")
    return x,m,other,dict(eclipse=first,flare=second)


@torch.no_grad()
def compare(x,m,outer,width,step):
    height=width//2
    cx=width/2.
    cy=height/2.
    s=torch.arange(width,device="cuda")+.5-cx
    t=torch.arange(height,device="cuda")+.5-cy
    distance=(s[None,:].square()+t[:,None].square()).sqrt()
    radius=x["pose"][0,:,0]
    angular=angle(radius,m["release"])
    target=pixels(radius,m["release"],width,m["fov"]).cuda()
    if (target>=cy).any():
        raise ValueError("The entire shadow must be inside the view")
    state=x["state"][0].cuda()
    spin=x["a"].cuda()
    roll=x["roll"][0].cuda()
    result=[]
    for j in range(len(radius)):
        rays=camera(state[j:j+1],spin,roll[j:j+1],spin,width,height,fov=m["fov"])
        common=(state[j:j+1],spin,rays,isco(spin))
        sky=trace_cuda(*common,0.,fac=step,steps=3200)[0,...,0]
        gas=trace_cuda(*common,outer,fac=step,steps=3200,feather=True)[0]
        valid=((sky==0)|(sky==1))&(gas[...,0]>=0)&(gas[...,8]>=0)&torch.isfinite(gas).all(-1)
        err=distance-target[j]
        wrong=(err<0.)!=(sky==0)
        captured=(sky==0)
        opaque=(gas[...,0]==2)&(gas[...,1]<=.71*outer)
        covered=(opaque&captured).sum()/captured.sum()
        result.append(torch.stack(((~valid).sum(),wrong.sum(),(err.abs()*wrong).max(),
                       captured.sum(),covered,(gas[...,0]==2).float().mean())))
        if j%48==0:
            print("Comparing",j+1,"of",len(radius),"events",flush=True)
    a=torch.stack(result).cpu().numpy()
    if not np.isfinite(a).all() or a[:,0].any() or a[:,2].max()>.05:
        raise ArithmeticError("Unresolved or off-boundary sample in independent measurement")
    return dict(frame=list(range(len(radius))),r=radius.tolist(),tau=x["tau"][0].tolist(),
            degrees=torch.rad2deg(angular).tolist(),normalized=(target/width).cpu().tolist(),
            misclassified=a[:,1].astype(int).tolist(),largest=a[:,2].tolist(),
            dark=a[:,3].astype(int).tolist(),covered=a[:,4].tolist(),disk=a[:,5].tolist())


def export(a):
    torch.set_num_threads(1)
    x,m,other,hashes=read_pair(a.movies)
    samples=compare(x,m,other["outer"],a.width,a.step)
    count=m["frames"]*a.width**2//2
    data={key:m[key] for key in ("frames","width","height","fps","release","fov","cross_tau",
                 "first_frame_inside","cross_half_angle")}
    data.update(checkpoints=hashes,grid=a.width,step=a.step,samples=samples,classified=count,
            errors=sum(samples["misclassified"]),maxError=max(samples["largest"]),
            rays=[m["total_rays"],other["total_rays"]],outer=other["outer"])
    a.dest.mkdir(exist_ok=True,parents=True)
    with (a.dest/"shadow.csv").open("w",encoding="utf-8-sig",newline="") as f:
        rows=csv.writer(f)
        rows.writerow(["Frame (zero based)","Radius M","Proper time M","Shadow half-angle in degrees",
          "Shadow radius divided by width","Wrong capture classifications","Worst discrepancy in pixels",
          "Captured pixels","Fraction of shadow covered by opaque disk","Fraction of view meeting disk"])
        rows.writerows(zip(*samples.values()))
    (a.dest/"shadow.js").write_text("window.shadowPair="+json.dumps(data,allow_nan=False,
                                      separators=(",",":"))+";\n",encoding="utf8")
    print("Numerical capture test",count,"rays",data["errors"],"disagreements",
          data["maxError"],"pixels maximum",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies",type=Path,default=Path("movies"))
    p.add_argument("--dest",type=Path,default=Path("viewer/data/geometry"))
    p.add_argument("--width",type=int,default=512)
    p.add_argument("--step",type=float,default=.04)
    export(p.parse_args())
