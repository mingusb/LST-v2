"""Encode simulator films for the gallery without rescaling or dropping frames.

Keep the masters and all measurements intact. Record the transfer quality of
the web copy against the exact decoded master. This is independent of forecast
error, which is always measured before the final site encode.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff

from site_video import read_js,checksum,metadata


def verify(original,copy,n):
    """Decode both streams in order and compare corresponding YUV frames."""
    with TemporaryDirectory(dir=copy.parent) as folder:
        proc=[ff.get_ffmpeg_exe(),"-nostdin","-hide_banner","-v","error"]
        for f in (original,copy):
            proc+=["-threads","1","-i",str(f.resolve())]
        graph=("[0:v]format=yuv420p,split=2[a][b];[1:v]format=yuv420p,split=2[c][d];"
               "[a][c]ssim=stats_file=ssim.txt[s];[b][d]psnr=stats_file=psnr.txt[p]")
        proc+=["-filter_complex_threads","1","-filter_complex",graph,
               "-map","[s]","-map","[p]","-threads","1","-f","null","-"]
        subprocess.run(proc,check=True,cwd=folder)
        def scores(name,key):
            lines=(Path(folder)/name).read_text().splitlines()
            if len(lines)!=n or [int(re.search(r"n:\s*(\d+)",l)[1]) for l in lines]!=list(range(1,n+1)):
                raise AssertionError("Wrong comparison length")
            a=[float(re.search(r"\b"+key+r":\s*([0-9.]+|inf)",l)[1]) for l in lines]
            if any(v!=v for v in a):
                raise ValueError("Invalid video metric")
            finite=[v for v in a if v!=float("inf")]
            return dict(minimum=min(finite) if finite else None,mean=sum(finite)/len(finite) if finite else None,
                        perfect=n-len(finite),worst_frame=a.index(min(a)))
        return dict(ssim=scores("ssim.txt","All"),luma=scores("ssim.txt","Y"),
                    psnr=scores("psnr.txt","psnr_avg"))


def prepare(shot,root,cache,crf,preset,threads):
    src=root/shot["source"]
    out=cache/src.name
    if out.resolve()==src.resolve():
        raise ValueError("Do not overwrite masters")
    out.parent.mkdir(exist_ok=True,parents=True)
    info=out.with_suffix(".json")
    source=metadata(src)
    n=shot["count"]
    spec=dict(sha256=checksum(src),n=n,bytes=src.stat().st_size,crf=crf,preset=preset,
              threads=threads,source=src.name,encoding=1)
    if info.exists() and out.exists():
        old=json.loads(info.read_text())
        if (old["master"]==spec and old["sha256"]==checksum(out)
                and all(k in old["comparison"] for k in ("ssim","luma","psnr"))):
            return old
    if (any(shot[k]!=source[k] for k in ("width","height","fps"))
            or ff.count_frames_and_secs(str(src))[0]!=n):
        raise ValueError("Catalogue does not match simulator output")
    temp=out.with_suffix(".part.mp4")
    print("Encoding",src,n,"frames",source,flush=True)
    command=[ff.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y","-threads","1",
             "-i",str(src),"-map","0:v:0","-an","-filter_threads","1","-vf","setsar=1,format=yuv420p",
             "-c:v","libx264","-threads",str(threads),"-preset",preset,"-crf",str(crf),
             "-g","48","-keyint_min","12","-pix_fmt","yuv420p","-map_metadata","-1",
             "-movflags","+faststart",str(temp)]
    subprocess.run(command,check=True)
    if metadata(temp)!=source or ff.count_frames_and_secs(str(temp))[0]!=n:
        raise ArithmeticError("Changed dimensions or timing")
    quality=verify(src,temp,n)
    summary=quality["ssim"]
    print(src.name,"MB %.1f -> %.1f"%(spec["bytes"]/1.e6,temp.stat().st_size/1.e6),
          "SSIM",round(summary["mean"],6),"min",round(summary["minimum"],6),flush=True)
    report=dict(master=spec,sha256=checksum(temp),bytes=temp.stat().st_size,comparison=quality,**source)
    temp.replace(out)
    info.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("movies"))
    p.add_argument("--assets",type=Path,default=Path("viewer/data/films"))
    p.add_argument("--cache",type=Path,default=Path("experiments/packed/sources"))
    p.add_argument("--flights",nargs="+")
    p.add_argument("--crf",type=float,default=18.)
    p.add_argument("--preset",default="slow")
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    all_films={k["id"]:k for k in read_js(args.assets/"gallery.js","filmGallery")}
    selected=args.flights or list(all_films)
    if len(selected)!=len(set(selected)) or not set(selected)<=all_films.keys():
        p.error("Supply known, unique film identifiers")
    for name in selected:
        prepare(all_films[name],args.root,args.cache,args.crf,args.preset,args.threads)


if __name__=="__main__":
    main()
