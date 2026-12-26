"""Plot aligned input, direct forecast, next sensor image and projected camera."""

import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lrt.kerr.movies import frames


def face(size,bold=False):
    names=(["seguisb.ttf","DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf","DejaVuSans.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def contact(directory,path,indices,heading):
    p=Path(directory)
    report=json.loads((p/"inference.json").read_text(encoding="utf-8"))
    with np.load(p/"prediction.npz") as d:
        data={k:d[k] for k in ("sensor","direct","actual","target_frame","error_rgb_mae","pose","seen")}
        if "true_pose" in d:
            data["true_pose"]=d["true_pose"]
            data["inside"]=d["error_actual"]
    projected={i+1:im for i,im in enumerate(frames(p/"estimated_camera.mp4")) if i+1 in indices}
    w,h=320,160
    pad,top,side=10,137,98
    W,H=side+4*(w+pad)+24,top+len(indices)*(h+pad)+79
    page=Image.new("RGB",(W,H),"#090e15")
    ink=ImageDraw.Draw(page)
    fg="#f1f4fb"
    cool="#8fabbf"
    sep="#293646"
    gold="#ffca81"
    ink.text((24,18),heading,font=face(28,True),fill=fg)
    ink.text((25,60),"Causal forecast    /    64 × 32 RGB    /    "+report["mode"].replace("_"," ")+"    /    "+
             report["settings"]["variant"].replace("_"," ")+"    /    seed "+str(report["settings"]["seed"]),
             font=face(16),fill=cool)
    ink.line((25,94,W-34,94),fill=sep)
    for j,title in enumerate(("Camera  ·  t","Neural RGB  ·  t + 1","Observed RGB  ·  t + 1",
                              "Ray trace of estimated pose")):
        ink.text((side+j*(w+pad),103),title,font=face(17,True),fill=gold if j in (1,3) else fg)
    for row,t in enumerate(indices):
        y=top+row*(h+pad)
        ink.text((24,y+2),f"{t:03d}",font=face(22,True),fill=fg)
        ink.text((24,y+36),"target",font=face(13),fill=cool)
        if "inside" in data:
            ink.text((24,y+h-25),"inside" if data["inside"][t-1] else "outside",font=face(14),fill=gold)
        for j,rgb in enumerate((data["sensor"][t-1],data["direct"][t-1],data["actual"][t-1],projected[t])):
            mode=Image.Resampling.NEAREST if j<3 else Image.Resampling.LANCZOS
            page.paste(Image.fromarray(rgb).resize((w,h),mode),(side+j*(w+pad),y))
    ink.line((25,H-70,W-34,H-70),fill=sep)
    ink.text((25,H-58),"Columns 1–3 preserve the sensor grid. The final column uses the network’s estimated camera, motion, clock and spin.",
             font=face(16),fill=fg)
    ink.text((25,H-33),"The renderer provides fine detail using the fixed disk model and the NASA SVS star map by Ernie Wright.",
             font=face(15),fill=cool)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    page.save(path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--targets",type=int,nargs="+",required=True)
    parser.add_argument("--heading",default="Probe camera     /     Next-exposure inference")
    a=parser.parse_args()
    contact(a.folder,a.output,a.targets,a.heading)
