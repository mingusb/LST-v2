"""Check all source timestamps and both views in the paired H.264 stream."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import imageio_ffmpeg as ff
import numpy as np

from site_video import checksum,read_js


def decode(src,n,fps,height):
    # showinfo reads the decoded timestamps before any output sampling.
    vf=f"showinfo,scale=160:{height}:flags=area,format=gray"
    cmd=[ff.get_ffmpeg_exe(),"-nostdin","-hide_banner","-threads","1","-loglevel","info",
         "-i",str(src),"-an","-filter_threads","1","-vf",vf,"-threads","1","-fps_mode","passthrough",
         "-pix_fmt","gray","-f","rawvideo","-"]
    data=subprocess.run(cmd,capture_output=True,check=True)
    log=data.stderr.decode(errors="replace")
    timebase=re.search(r"config in time_base: (\d+)/(\d+)",log)
    indices=re.findall(r"n:\s*(\d+)\s+pts:\s*(-?\d+)",log)
    if not timebase or len(indices)!=n:
        raise ValueError("Missing recorded timestamps for "+str(src))
    num,den=map(int,timebase.groups())
    for i,(frame,pts) in enumerate(indices):
        if int(frame)!=i or int(pts)*num*fps!=i*den:
            raise ValueError(f"Mismatch at frame {i} in {src}")
    return np.frombuffer(data.stdout,np.uint8).reshape(n,height,160).astype(np.float32)


def error(a,b):
    return np.abs(a-b).mean(axis=(-1,-2))/255.


def verify(a):
    root=a.viewer/"data/geometry"
    info=read_js(root/"shadow.js","shadowPair")
    n,fps=info["frames"],info["fps"]
    record=json.loads((root/"comparison.json").read_text(encoding="utf8"))
    if record["sha256"]!=checksum(root/"comparison.mp4") or record["input"]["original"]!=info["checkpoints"]:
        raise ArithmeticError("Rebuild the paired movie")
    joined=decode(root/"comparison.mp4",n,fps,160)
    summary=dict(compared=n*2,fps=fps,sha256=record["sha256"],views={})
    for j,name in enumerate(("eclipse","flare")):
        src=a.movies/(name+".mp4")
        if checksum(src)!=info["checkpoints"][name]:
            raise ArithmeticError("Source movie has changed")
        actual=decode(src,n,fps,80)
        view=joined[:,j*80:(j+1)*80]
        other=joined[:,(1-j)*80:(2-j)*80]
        e=error(actual,view)
        offsets={d:float(error(actual[1:-1],view[1+d:n-1+d]).mean()) for d in [-1,0,1]}
        swapped=error(actual,other)
        if (e.max()>.025 or offsets[0]>=min(offsets[-1],offsets[1]) or (swapped<=e).any()):
            raise ArithmeticError(f"Check camera order, quality or alignment at {name} {offsets}")
        summary["views"][name]=dict(aligned=n,mean=float(e.mean()),worst=float(e.max()),
              worst_frame=int(e.argmax()),swapped_mean=float(swapped.mean()),offsets=offsets)
        print(name,summary["views"][name],flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(summary,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--viewer",type=Path,default=Path("viewer"))
    p.add_argument("--movies",type=Path,default=Path("movies"))
    p.add_argument("--output",type=Path,default=Path("results/paired_film.json"))
    verify(p.parse_args())
