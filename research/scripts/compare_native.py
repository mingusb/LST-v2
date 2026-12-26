"""Make an aligned, native movie proof sheet. No interpolation in time."""

from pathlib import Path
import argparse
import json

from PIL import Image,ImageDraw
from lrt.kerr.movies import frames
from filmstrip import face


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prediction",type=Path)
    ap.add_argument("--targets",nargs="+",type=int,default=[3,17,30])
    ap.add_argument("--width",type=int,default=704)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    meta=json.loads(args.prediction.with_suffix(".json").read_text())
    pick=args.targets
    w,h=args.width,args.width//2
    pad=12
    top=108
    W,H=2*w+pad+48,top+len(pick)*(h+pad)+48
    page=Image.new("RGB",(W,H),"#090d14")
    draw=ImageDraw.Draw(page)
    head=str(meta["width"])+" × "+str(meta["height"])+"    /    Next-frame forecast"
    draw.text((24,15),head,font=face(27,True),fill="#f1f4fa")
    draw.text((24,64),"Liquid transformer    ·    t + 1",font=face(19,True),fill="#ffcc84")
    draw.text((24+w+pad,64),"Simulator    ·    t + 1",font=face(19,True),fill="#c4d8e8")
    for j,(path,offset) in enumerate(((args.prediction,1),(meta["source"],0))):
        for i,img in enumerate(frames(path)):
            idx=i+offset
            if idx in pick:
                x=24+j*(w+pad)
                y=top+pick.index(idx)*(h+pad)
                page.paste(Image.fromarray(img).resize((w,h),Image.Resampling.LANCZOS),(x,y))
                draw.text((x+13,y+9),f"{idx:03d}",font=face(15,True),fill="#e7effc",
                          stroke_width=2,stroke_fill="#111722")
            if idx>=max(pick):
                break
    detail="Learned motion applied to native camera pixels" if meta["refiner"] is None else "Learned full-resolution RGB decoder"
    draw.text((24,H-38),detail+"    /    The neural forecast uses observations through t only.",
              font=face(17),fill="#afc2d5")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    page.save(args.output)


if __name__=="__main__":
    main()
