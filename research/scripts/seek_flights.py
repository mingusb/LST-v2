"""Encode exact frame previews from the same four-view video used by the player.

Twelve frames per sheet, no time subsampling. The browser requests one sheet
at a time, only in response to a scrub. Encoding preserves row-major order and
does not alter the playback files, the inference data or the timeline.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
from PIL import Image
from site_video import read_js,checksum,metadata


def encode(item,root,folder):
    key=item["id"]
    path=root/key/"sync.mp4"
    count=item["count"]
    columns,rows=3,4
    width=384
    n=math.ceil(count/(columns*rows))
    meta=metadata(path)
    if (meta["width"]!=2*meta["height"] or abs(meta["fps"]-item["fps"])>.001
             or ff.count_frames_and_secs(str(path))[0]!=count):
        raise ValueError("Incompatible film")
    option=dict(sha256=checksum(path),count=count,fps=item["fps"],columns=columns,
                rows=rows,width=width,quality=72)
    dest=folder/"timeline"
    dest.mkdir(exist_ok=True,parents=True)
    files=[dest/f"{key}.{i:03d}.webp" for i in range(1,n+1)]
    log=dest/(key+".json")
    if log.exists():
        old=json.loads(log.read_text())
        if (old["source"]==option and all(f.is_file() for f in files)
             and [checksum(f) for f in files]==old["sheets"]):
            print("Reusing",key,flush=True)
            return option
    print("Previewing",key,count,"targets in",n,"sheets",flush=True)
    filters=(f"scale={width}:{width//2}:flags=lanczos,setsar=1,format=yuv420p,"
             f"tile={columns}x{rows}:padding=0:margin=0")
    subprocess.run([ff.get_ffmpeg_exe(),"-loglevel","error","-y","-threads","1",
       "-i",str(path),"-filter_threads","1","-vf",filters,"-an","-fps_mode","passthrough",
       "-c:v","libwebp","-quality",str(option["quality"]),"-compression_level","3",
       "-threads","1","-f","image2",str(dest/(key+".%03d.webp"))],check=True)
    for f in files:
        with Image.open(f) as a:
            if a.size!=(width*columns,width*rows//2) or a.n_frames!=1:
                raise ValueError(f"Preview tile dimensions differ at {f}")
            a.load()
    log.write_text(json.dumps(dict(source=option,sheets=[checksum(f) for f in files]),
                            indent=2),encoding="utf8")
    print(key,"encoded",round(sum(f.stat().st_size for f in files)/2**20,2),"MiB",flush=True)
    return option


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("movies"))
    p.add_argument("--folder",type=Path,default=Path("viewer/data/films"))
    a=p.parse_args()
    records=read_js(a.folder/"index.js","filmIndex")["flights"]
    table={row["id"]:encode(row,a.source,a.folder) for row in records}
    (a.folder/"seek.js").write_text("window.seekIndex="+json.dumps(table)+";\n",encoding="utf8")
