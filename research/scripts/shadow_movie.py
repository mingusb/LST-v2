"""Pack two aligned camera movies for a single, frame-accurate browser wipe."""
import argparse
from pathlib import Path
import json
import subprocess

import imageio_ffmpeg as ff

from site_video import read_js,checksum,metadata


def encode(args):
    dst=args.destination/"comparison.mp4"
    data=read_js(args.destination/"shadow.js","shadowPair")
    n=data["frames"]
    fps=data["fps"]
    pair=[args.movies/(name+".mp4") for name in ("eclipse","flare")]
    w=min(data["width"],args.width)
    if w%4 or data["width"]!=data["height"]*2:
        raise ValueError("Require two even, 2:1 camera textures")
    signature=dict(original=data["checkpoints"],width=w,quality=args.crf,frames=n,fps=fps)
    for p in pair:
        if checksum(p)!=signature["original"][p.stem]:
            raise ValueError("Rebuild the paired trajectory and ray audit first")
    log=dst.with_suffix(".json")
    if log.exists() and dst.exists():
        old=json.loads(log.read_text())
        if old["input"]==signature and old["sha256"]==checksum(dst):
            print("Reusing checked movie",dst,flush=True)
            return
    graph=";".join(f"[{i}:v]scale={w}:{w//2}:flags=lanczos,setsar=1,setpts=PTS-STARTPTS[t{i}]" for i in (0,1))
    graph+=f";[t0][t1]vstack=inputs=2,setpts=N/({fps}*TB),format=yuv420p[out]"
    tmp=dst.with_suffix(".part.mp4")
    command=[ff.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y"]
    for p in pair:
        command+=["-threads","1","-i",str(p)]
    command+=["-an","-filter_complex_threads","1","-filter_complex",graph,"-map","[out]",
              "-r",str(fps),"-fps_mode","cfr","-frames:v",str(n),
              "-c:v","libx264","-threads","2","-preset","fast","-crf",str(args.crf),"-g","24",
              "-keyint_min","12","-pix_fmt","yuv420p","-map_metadata","-1","-movflags","+faststart",str(tmp)]
    print("Combining",n,"paired frames at",fps,"Hz",flush=True)
    subprocess.run(command,check=True)
    info=metadata(tmp)
    if (info["width"]!=w or info["height"]!=w or abs(info["fps"]-fps)>.001
            or ff.count_frames_and_secs(str(tmp))[0]!=n):
        raise ArithmeticError(f"Comparison timing or dimensions changed {info}")
    tmp.replace(dst)
    record=dict(input=signature,sha256=checksum(dst),bytes=dst.stat().st_size,**info)
    log.write_text(json.dumps(record,indent=2),encoding="utf8")
    print("Verified",n,"pairs",w,"×",w,"%.2f MiB"%(record["bytes"]/2**20),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies",type=Path,default=Path("movies"))
    p.add_argument("--destination",type=Path,default=Path("viewer/data/geometry"))
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--crf",type=int,default=20)
    encode(p.parse_args())
