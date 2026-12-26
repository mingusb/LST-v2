"""Compare decoded next-frame movies along a common simulated rim.

Evaluation only. A ray starts in the dark interior and scans outward to
the first threshold crossing. The reference selects the visible azimuths
and the origin of the rays. Fits to estimates do not choose the sample.
"""

from pathlib import Path
import argparse
import json
import imageio_ffmpeg as ff
import numpy as np
from scipy.ndimage import map_coordinates

from lrt.kerr.limb import detect_arc
from lrt.kerr.training import dump


def read(path):
    stream=ff.read_frames(str(path),pix_fmt="rgb24",input_params=["-threads","2"])
    try:
        w,h=next(stream)["size"]
        for frame in stream:
            yield np.frombuffer(frame,np.uint8).reshape(h,w,3)
    finally:
        stream.close()


def measure(rgb,arc,bearings=360):
    h,w=rgb.shape[:2]
    k=w/64.
    angle=(np.arange(bearings)+.5)*2.*np.pi/bearings
    span=min(4.,arc.r*.26)
    rr=np.arange((arc.r-span)*k,(arc.r+span)*k,.5)
    u=arc.x*k-.5+rr[:,None]*np.cos(angle)[None]
    v=arc.y*k-.5+rr[:,None]*np.sin(angle)[None]
    luma=(rgb[...,0]*np.float32(.24)+rgb[...,1]*np.float32(.68)+rgb[...,2]*np.float32(.08))/255.
    samples=map_coordinates(luma,[v,u],order=1,mode="constant",cval=-1)
    rising=(samples[:-1]<.236)&(samples[1:]>=.236)
    first=np.argmax(rising,axis=0)
    cols=np.arange(bearings)
    a=samples[first,cols]
    b=samples[first+1,cols]
    raw=rr[first]+.5*np.clip((.236-a)/np.maximum(1e-6,b-a),0,1)
    ok=rising.any(0)&(samples[:4].min(0)>=0)&(samples[:4].max(0)<.17)
    raw[~ok]=np.nan
    return raw,angle,span*k


def compare(reference,candidate,angle,tol):
    usable=np.isfinite(reference)
    both=usable&np.isfinite(candidate)
    d=candidate-reference
    error=np.minimum(np.nan_to_num(np.abs(d[usable]),nan=tol),tol)
    # Remove first-order translation and radial scale offsets. Report the
    # remaining high-order contour disagreement only where both are visible.
    residual=None
    if both.sum()>=12:
        x=angle[both]
        m=np.stack((np.ones_like(x),np.cos(x),np.sin(x)),1)
        z=d[both]
        bias=m@np.linalg.lstsq(m,z,rcond=None)[0]
        residual=float(np.sqrt(np.mean((z-bias)**2)))
    return dict(visible=int(usable.sum()),matched=int(both.sum()),penalty_px=tol,
                mean_px=float(error.mean()),p90_px=float(np.quantile(error,.9)),
                rms_shape_px=residual)


def run(source,versions,path,chosen=None):
    n=0
    estimates=[read(p) for p in versions]
    rows=[]
    prior=None
    for i,rgb in enumerate(read(source)):
        if prior is None:
            prior=rgb
            continue
        cols=[next(images) for images in estimates]
        assert all(a.shape==rgb.shape for a in cols)
        if chosen is None or i in chosen:
            arc=detect_arc(rgb)
            if arc and arc.coverage>=.36:
                reference,angle,tol=measure(rgb,arc)
                diff=np.abs(reference-arc.r*rgb.shape[1]/64.)
                reference[diff>.035*arc.r*rgb.shape[1]/64.]=np.nan
                if np.isfinite(reference).sum()>=90:
                    row={"target":i,"reference":arc.dict()}
                    for name,fr in zip(["hold"]+[p.stem for p in versions],[prior]+cols):
                        distances,_,_=measure(fr,arc)
                        row[name]=compare(reference,distances,angle,tol)
                    rows.append(row)
        prior=rgb
        n+=1
    if any(next(images,None) is not None for images in estimates):
        raise AssertionError("Incorrect alignment of the movies")
    if not rows:
        raise ValueError("No common visible arcs")
    summary={}
    for method in ["hold"]+[p.stem for p in versions]:
        metric=[row[method] for row in rows]
        summary[method]=dict(mean_px=float(np.mean([s["mean_px"] for s in metric])),
            matched=sum(s["matched"] for s in metric)/sum(s["visible"] for s in metric),
            rms_shape_px=float(np.mean([s["rms_shape_px"] for s in metric if s["rms_shape_px"] is not None])))
    meta=dict(source=str(source),files=list(map(str,versions)),width=rgb.shape[1],
              forecasts=n,chosen=chosen,measured=len(rows),summary=summary,observations=rows)
    path.parent.mkdir(exist_ok=True,parents=True)
    dump(path,meta)
    print(json.dumps(summary,indent=2))
    for row in rows:
        if row["target"]==17:
            print(row)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--predictions",type=Path,nargs="+",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--chosen",type=int,nargs="+")
    args=ap.parse_args()
    if len({p.stem for p in args.predictions})!=len(args.predictions):
        ap.error("Use unique prediction names")
    run(args.source,args.predictions,args.output,args.chosen)


if __name__=="__main__":
    main()
