"""Extract synchronized movie samples for the paper, at known target indices."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
from PIL import Image

from site_video import checksum,read_js

FRAMES={"hero":199,"north":681,"burn":240,"round":135}


def extract(key,catalogue,root,output):
    row=catalogue[key]
    folder=root/key
    src=folder/"sync.mp4"
    record=json.loads((folder/"sync.json").read_text())
    files=[root/row["source"],folder/(record["version"]+".mp4"),folder/"estimated_camera.mp4"]
    if ([checksum(f) for f in files]!=record["sha256"] or record["version"]!="phase"
            or src.stat().st_mtime<max(f.stat().st_mtime for f in files)):
        raise ValueError("Missing or stale frame comparison")
    dest=output/(key+"_plate.jpg")
    info=output/(key+"_plate.json")
    # The first displayed pair is input 0, target 1. Seeking to index
    # (target - 1) therefore selects the named destination exposure.
    target=FRAMES[key]
    if not 1<=target<=row["count"]:
        raise ValueError("Unknown target")
    sig=dict(id=key,frame=target,source=checksum(src),index=target-1,version="phase",fps=row["fps"],
            model=row["model"],grid=["input","native","actual","projected"])
    if dest.exists() and info.exists():
        old=json.loads(info.read_text(encoding="utf8"))
        if old["origin"]==sig and old["sha256"]==checksum(dest):
            return
    output.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix(".tmp.jpg")
    cmd=[ff.get_ffmpeg_exe(),"-loglevel","error","-nostdin","-threads","1",
         "-ss","%.10f"%((target-1)/row["fps"]),"-i",str(src),"-an","-frames:v","1",
         "-filter_threads","1","-vf","scale=1680:840:flags=lanczos,setsar=1",
         "-threads","1","-q:v","1","-y",str(tmp)]
    subprocess.run(cmd,check=True)
    with Image.open(tmp) as pic:
        if pic.size!=(1680,840):
            raise ValueError("Expected the complete two by two frame")
    tmp.replace(dest)
    info.write_text(json.dumps(dict(origin=sig,sha256=checksum(dest)),indent=2),encoding="utf8")
    print(row["title"],"input",target-1,"target",target,dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flights",nargs="+",choices=list(FRAMES),default=list(FRAMES))
    p.add_argument("--root",type=Path,default=Path("movies"))
    p.add_argument("--dest",type=Path,default=Path("viewer/data/geometry"))
    args=p.parse_args()
    index=read_js(Path("viewer/data/films/index.js"),"filmIndex")
    shots={v["id"]:v for v in index["flights"]}
    for k in args.flights:
        extract(k,shots,args.root,args.dest)
