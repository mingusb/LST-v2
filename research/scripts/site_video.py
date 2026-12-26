"""Seekable H.264 copies of the four-camera stream for the Pages player.

The stored detector, trajectory, model outputs and metric arrays are untouched.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff


def read_js(path,variable):
    content=path.read_text(encoding="utf8").strip()
    assignment="window."+variable+"="
    if not content.startswith(assignment):
        raise ValueError(f"Unexpected catalogue {path}")
    return json.loads(content[len(assignment):].removesuffix(";"))


def checksum(path):
    digest=sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            digest.update(block)
    return digest.hexdigest()


def metadata(path):
    it=ff.read_frames(str(path),input_params=["-threads","1"])
    try:
        m=next(it)
    finally:
        it.close()
    return dict(width=m["size"][0],height=m["size"][1],fps=m["fps"])


def encode(source,dest,count,width=2560,quality=21,threads=1):
    source=Path(source)
    dest=Path(dest)
    if source.resolve()==dest.resolve():
        raise ValueError("Preserve the original movie")
    dest.parent.mkdir(parents=True,exist_ok=True)
    log=dest.with_suffix(".json")
    sig=dict(source=checksum(source),frames=count,max_width=width,crf=quality,version=1)
    if dest.exists() and log.exists():
        prev=json.loads(log.read_text())
        if prev["input"]==sig and prev["sha256"]==checksum(dest):
            return prev
    src=metadata(source)
    w=min(src["width"],width)
    if src["width"]!=2*src["height"] or w%8 or w<320:
        raise ValueError("Expected the original 2:1 image, width divisible by eight")
    tmp=dest.with_suffix(".part.mp4")
    command=[ff.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y","-threads",str(threads),
             "-i",str(source),"-map","0:v:0","-an","-filter_threads","1"]
    vf=["setsar=1","format=yuv420p"]
    if w<src["width"]:
        # Four disjoint tiles. An independent resize prevents a neighboring
        # comparison panel from bleeding into another along the central seam.
        tile=(w//2,w//4)
        transforms=";".join(f"[c{i}]crop=iw/2:ih/2:{'iw/2' if i%2 else 0}:{'ih/2' if i//2 else 0},"
                    f"scale={tile[0]}:{tile[1]}:flags=lanczos[t{i}]" for i in range(4))
        graph="[0:v]split=4[c0][c1][c2][c3];"+transforms+";[t0][t1]hstack[top];[t2][t3]hstack[bottom];"
        graph+="[top][bottom]vstack,"+",".join(vf)+"[out]"
        command=command[:-5]+["-an","-filter_complex_threads","1","-filter_complex",graph,"-map","[out]"]
    else:
        command+=["-vf",",".join(vf)]
    command+=["-c:v","libx264","-threads",str(threads),"-preset","fast","-crf",str(quality),
              "-g","24","-keyint_min","12","-pix_fmt","yuv420p","-map_metadata","-1",
              "-movflags","+faststart",str(tmp)]
    print("Encoding",source,"as",w,"×",w//2,"CRF",quality,flush=True)
    subprocess.run(command,check=True)
    meta=metadata(tmp)
    if (abs(meta["fps"]-src["fps"])>.001 or meta["width"]!=w or meta["height"]!=w//2
        or ff.count_frames_and_secs(str(tmp))[0]!=count):
        raise ArithmeticError("Timing, dimensions or frame count changed")
    tmp.replace(dest)
    facts=dict(input=sig,sha256=checksum(dest),bytes=dest.stat().st_size,**meta)
    log.write_text(json.dumps(facts,indent=2),encoding="utf8")
    print(dest,round(facts["bytes"]/2**20,2),"MiB",count,"frames",flush=True)
    return facts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("movies"))
    p.add_argument("--viewer",type=Path,default=Path("viewer"))
    p.add_argument("--cache",type=Path,default=Path("experiments/packed/sync"))
    p.add_argument("--flights",nargs="+")
    p.add_argument("--width",type=int,default=2560)
    p.add_argument("--crf",type=int,default=21)
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    records=read_js(args.viewer/"data/films/index.js","filmIndex")["flights"]
    if args.flights and set(args.flights)-{r["id"] for r in records}:
        raise ValueError("Unknown flight")
    for item in records:
        key=item["id"]
        if args.flights and key not in args.flights:
            continue
        encode(args.source/key/"sync.mp4",args.cache/key/"sync.mp4",item["count"],
                args.width,args.crf,args.threads)
