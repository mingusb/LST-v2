"""Causal movie inference and the boundary between prediction and rendering."""

from dataclasses import asdict
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from .assessment import check_snapshots,inputs,metrics,stream,summarize
from .corpus import HEIGHT,WIDTH
from .movies import expose,movie
from .live import activate
from .native import movie_camera
from .sensors import (PIXELS,SMALL,decode_pose,encode_pose,supervision,unit_rgb,video_only)
from .training import dump,load_net


def read_one(source,index,device):
    """Read only one member. All arrays except spin and plunge carry a time axis."""
    with np.load(source,allow_pickle=False) as f:
        if index<0 or index>=len(f["a"]):
            raise IndexError(index)
        data={k:torch.from_numpy(f[k][index:index+1]).to(device) for k in f.files if k!="config"}
        data.setdefault("pitch",torch.zeros_like(data["roll"]))
        return data,json.loads(str(f["config"]))


def encode_pixels(path,pixels,fps):
    with movie(path,(WIDTH,HEIGHT),fps,lossless=True) as write:
        for frame in pixels:
            write(frame)


def _array(x):
    return x.detach().cpu().numpy()


def _pixels(y):
    return _array((y.reshape(-1,HEIGHT,WIDTH,3)*255).round().clamp(0,255).byte())


@torch.no_grad()
def causal_estimate(model,x,interval):
    """All prediction happens here. x has shape 1 by T by input channels.

    The only data argument is the actual input stream. No evaluation data
    or future outcomes are available to this loop. Exposure t predicts t+1.
    """
    y,records=stream(model,x,interval=interval)
    if not torch.isfinite(y).all():
        raise ArithmeticError("Non-finite prediction")
    return y,records


def infer(folder,out, *, source=None,bank=None,index=0,device="cuda",mode="clean",fps=24,
          fov=None,hdr=None,interval=0,blind=None,controller=None):
    """Score any real RGB MP4, a bank member, or an MP4 with matching labels.

    A bank supplied alongside a movie serves strictly as a post-hoc physical
    reference. RGB targets in that case are decoded movie pixels. For a
    free-standing MP4 only image metrics are available.
    """
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    model,settings=load_net(folder,device)
    active=activate(folder,controller,device=device)
    meta={}
    truth=None
    if bank is not None:
        truth,meta=read_one(bank,index,device)
    if source is not None:
        if mode!="clean":
            raise ValueError("MP4 input is always camera only. Set a gap with --blind")
        camera=movie_camera(source,device)
        if truth is not None:
            if tuple(camera.shape)!=tuple(truth["frames"].shape):
                raise ValueError("Reference and MP4 frame counts do not match")
            truth["frames"]=camera
    elif truth is not None:
        camera=truth["frames"]
    else:
        raise ValueError("Supply an RGB movie or a bank")
    n=camera.size(1)
    if n<2:
        raise ValueError("A forecast needs at least two frames for comparison")
    if mode=="clean":
        seen=torch.ones((1,n-1),device=device,dtype=torch.bool)
        if blind:
            if not (0<blind[0]<blind[1]<=n-1):
                raise ValueError("Specify a nonempty, zero-based [start, stop) gap after frame 0")
            seen[:,blind[0]:blind[1]]=False
        x=video_only(camera[:,:-1],seen)
    else:
        if blind:
            raise ValueError("The noisy modes have their own fixed dropout schedules")
        x,_=inputs(truth,mode)
    fov=fov if fov is not None else meta.get("fov",72.)
    hdr=hdr if hdr is not None else meta.get("hdr",meta.get("kind")=="whirl")
    log=dict(model=str(folder),device=str(device),settings=asdict(settings),source=str(source) if source else None,
             bank=str(bank) if bank else None,index=index if bank else None,
             mode=mode,blind=blind,fps=fps,fov=fov,hdr=hdr,inputs=n-1,targets=n-1,
             renewal=meta.get("renewal"),refinement=meta.get("refinement",0),
             outer=meta.get("outer",16.),
             weights_sha256=hashlib.sha256((Path(folder)/"model.pt").read_bytes()).hexdigest(),
             target_frame="input index + 1",sensor_width=WIDTH,sensor_height=HEIGHT,
             pose_origin="unfiltered network output, inverted target scaling and fixed safety bounds")
    if active is None:
        y,records=causal_estimate(model,x,interval)
    else:
        state,records=active.sequence(x,every=interval)
        y=state["output"]
        log["controller"]=active.provenance
        log["controller_action"]={"mean":float(state["correction"].mean()),
                  "max":float(state["correction"].max()),"first_target":8}
    # From here onwards predictions are complete. Reference data can be used
    # for scoring and diagnostic replay, never for generating a forecast.
    actual=unit_rgb(camera[0,1:])
    px=_pixels(y[...,SMALL:])
    observed=_pixels(x[...,:PIXELS])
    pred=decode_pose(y[0])
    series=dict(target_frame=np.arange(1,n),seen=_array(x[0,:,PIXELS]).astype(bool),
                sensor=observed,direct=px,actual=_pixels(actual),
                detector=_array(x[0,:,:PIXELS].reshape(-1,HEIGHT,WIDTH,3)),
                final_detector=_array(actual[-1]),aux=_array(x[0,:,PIXELS:]),output=_array(y[0]))
    series.update({key:_array(val) for key,val in pred.items()})
    if active is not None:
        series.update(control_hidden=_array(state["hidden"][0]),
                      control_action=_array(state["correction"][0]),
                      control_gate=_array(state["gate"][0]))
    ref=None
    if truth is not None:
        values=metrics(y,x,truth)
        log["metrics"],_=summarize(values,x[...,PIXELS]==0)
        series.update({"error_"+key:_array(val[0]) for key,val in values.items()})
        series.update({"true_"+key:_array(truth[key][0,1:]) for key in
                       ("pose","state","roll","pitch","yaw","tau")})
        series["true_a"]=np.full(n-1,float(truth["a"][0]))
        ref=supervision(camera[:,1:],encode_pose(truth)[:,1:])
    else:
        diff=y[0,:,SMALL:]-actual.flatten(1)
        series["error_rgb_mae"]=_array(diff.abs().mean(-1))
        log["metrics"]={"rgb_mae":float(diff.abs().mean())}
    if records:
        if model.matched_probes:
            ref=video_only(camera[:,1:])
        audit_model=active.model if active else model
        log["hidden_replay_error"]=check_snapshots(audit_model,records,ref,out/"criticality.npz")
        log["snapshot_count"]=len(records)
    tmp=out/"prediction.partial.npz"
    np.savez_compressed(tmp,**series)
    tmp.replace(out/"prediction.npz")
    for key in ("sensor","direct","actual"):
        encode_pixels(out/f"{key}.mp4",series[key],fps)
    dump(out/"inference.json",log)
    return log


def projected_events(data):
    """The six camera arguments are drawn exclusively from predicted values."""
    return {k:torch.from_numpy(data[k]) for k in ("state","a","roll","yaw","pitch")}


def render_estimates(folder,width=960,ss=2,batch=1,device="cuda",step=.062,*,stripe=0):
    """A deterministic physical visualization of the network's own camera.

    No corresponding ground truth camera, movie, texture prediction or frame
    blending enters this rendering. The sky and emission law are fixed scene
    assets. Fine detail added here is not a neural next-pixel forecast.
    """
    from time import perf_counter
    folder=Path(folder)
    config=json.loads((folder/"inference.json").read_text(encoding="utf-8"))
    with np.load(folder/"prediction.npz") as data:
        pred=projected_events(data)
    size=(width,width//2)
    n=len(pred["a"])
    failed=[]
    sampling=[]
    t0=perf_counter()
    with movie(folder/"estimated_camera.mp4",size,config["fps"],crf=14) as write:
        for i,(rgb,miss) in enumerate(expose(pred["state"],pred["a"],pred["roll"],pred["yaw"],
                   size,ss=ss,fov=config["fov"],device=device,batch=batch,pitch=pred["pitch"],
                   hdr=config["hdr"],fac=step,renewal=config.get("renewal"),
                   refinement=config.get("refinement",0),sampling=sampling,
                   outer=config.get("outer",16.),stripe=stripe)):
            write(rgb)
            failed.append(miss)
            if i%48==0 or i==n-1:
                print(f"Projection {i+1}/{n}, {perf_counter()-t0:.1f}s, {sum(failed)} unresolved",
                      flush=True)
    if len(failed)!=n:
        raise RuntimeError("Incomplete render")
    audit=dict(width=width,height=size[1],ss=ss,frames=n,step=step,unresolved=sum(failed),
               failed_by_frame=failed,source="Predicted pose, spin, time and attitude only",
               renewal=config.get("renewal"),refinement=config.get("refinement",0),
               extra_rays=sum(q["extra_rays"] for q in sampling),
               weights_sha256=config["weights_sha256"],controller=config.get("controller"),
               outer=config.get("outer",16.),stripe=stripe)
    dump(folder/"projection.json",audit)
    return audit
