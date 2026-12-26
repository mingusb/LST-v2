"""Native-resolution camera path for the video LRT.

The global ViT consumes an area-filtered 64 by 32 view of the detector.
The current camera exposure stays at native resolution through the decoder.
Only the previous and current images and the recurrent state are available.
"""

from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from .movies import frames,movie
from .sensors import HEIGHT,PATCH,PIXELS,POSE,SMALL,WIDTH,video_only
from .training import dump,load_net


def detector(rgb):
    return F.interpolate(rgb,size=(HEIGHT,WIDTH),mode="area").permute(0,2,3,1)


def grid(h,w,device,dtype):
    y,x=torch.meshgrid(torch.arange(h,device=device,dtype=dtype),
                       torch.arange(w,device=device,dtype=dtype),indexing="ij")
    return torch.stack(((x+.5)*(2./w)-1.,(y+.5)*(2./h)-1.),-1)


def displaced(image,velocity,base=None,padding="zeros"):
    """Sample directly in detector pixels. The flow uses 64 by 32 units."""
    if base is None:
        base=grid(*image.shape[-2:],image.device,image.dtype)
    dx,dy=velocity.unbind(1)
    back=torch.stack((dx*(2./WIDTH),dy*(2./HEIGHT)),-1)
    return F.grid_sample(image,base-back,mode="bilinear",padding_mode=padding,align_corners=False)


def readout(model,hidden):
    """Extract unnormalized motion fields and the inpainting proposal."""
    z=model.ln_f(hidden)
    field=model.transport.fields(z).reshape(-1,4,8,16)
    proposal=(model.rgb(z)-1.6).sigmoid().reshape(-1,HEIGHT,WIDTH,3).permute(0,3,1,2)
    return field,proposal


def lift_fields(field,shape):
    full=F.interpolate(field,size=shape,mode="bilinear",align_corners=False)
    return 9.*torch.tanh(full[:,:2]/4.),full[:,2:3]+1.5,.35*full[:,3:4].tanh()


def transport(current,field,proposal,*,mask_tiles=False):
    shape=current.shape[-2:]
    flow,gate,gain=lift_fields(field,shape)
    fixed=F.interpolate(proposal,size=shape,mode="bilinear",align_corners=False)
    if mask_tiles:
        if shape!=(HEIGHT,WIDTH):
            raise ValueError("The dead-tile mask is defined on the global detector")
        valid=(F.max_pool2d(current.amax(1,keepdim=True),PATCH)>0).to(current)
        visible=F.interpolate(valid,scale_factor=PATCH,mode="nearest")
    else:
        visible=torch.ones_like(current[:,:1])
    sample=displaced(torch.cat((current,visible),1),flow)
    weight=sample[:,3:].clamp(0,1)*gate.sigmoid()
    return torch.lerp(fixed,sample[:,:3]/sample[:,3:].clamp_min(.05)*(1+gain),weight).clamp(0,1)


def tensor(frame,device):
    return torch.from_numpy(frame).to(device).permute(2,0,1)[None].float()/255.


def bytes_rgb(x):
    return (x[0].permute(1,2,0)*255).round().clamp(0,255).byte().cpu().numpy()


@torch.no_grad()
def movie_camera(source,device):
    """Use exactly the detector and decoding path used by the native head."""
    exposures=[]
    for frame in frames(source):
        if frame.shape[1]!=2*frame.shape[0]:
            raise ValueError("The camera requires a 2:1 aspect ratio")
        exposures.append(detector(tensor(frame,device)))
    if not exposures:
        raise ValueError("An input movie is required")
    return torch.stack(exposures,1)


@torch.no_grad()
def native_video(model_folder,source,output, *, fps=24.,device="cuda",refiner=None,lossless=False,
                 compare=None,stabilize=False,sky=False,controller=None):
    """Emit one forecast per eligible input. The next frame only scores it."""
    model,cfg=load_net(model_folder,device)
    if model.transport is None:
        raise ValueError("Use an expanded checkpoint with the learned motion decoder")
    previous=None
    from .live import activate
    active=activate(model_folder,controller,device=device)
    cache=active.policy.initial(1) if active else model.init_state(1,device)
    hidden=[]
    stream=frames(source)
    current_pixels=next(stream)
    current=tensor(current_pixels,device)
    arc=None
    measures=[]
    if sky and not refiner:
        raise ValueError("Sky transport needs the native motion field")
    if stabilize:
        if not refiner:
            raise ValueError("Limb constraint needs a native decoder")
        from .limb import constraint,detect_arc
    h,w=current.shape[-2:]
    if w!=2*h:
        raise ValueError("The camera requires a 2:1 aspect ratio")
    result=[]
    estimates=[]
    observations=[]
    if refiner:
        from .detail import load_detail
        detail=load_detail(refiner,device,model_folder,controller=controller)
    with movie(output,(w,h),fps,crf=13,lossless=lossless) as write:
        while True:
            # The camera-to-forecast computation ends before reading the next
            # image. The final unscored prediction is discarded at EOF.
            token=video_only(detector(current)[:,None])
            if active:
                y,cache,hnow=active.step(token,cache)
            else:
                y,cache,info=model.step(token,cache)
                hnow=info["h_final"]
            field,proposal=readout(model,hnow)
            coarse=transport(current,field,proposal)
            if refiner:
                history=current if previous is None else previous
                geometry=None
                if stabilize:
                    latest=detect_arc(current_pixels)
                    geometry=torch.as_tensor(constraint(arc,latest),device=device)[None]
                    arc=latest
                prediction=detail(history,current,field,proposal,model.ln_f(hnow)[:,0],
                                  limb=geometry,sky=sky)
            else:
                prediction=coarse
            low=y[0,0,SMALL:].reshape(HEIGHT,WIDTH,3).permute(2,0,1)[None]
            low=F.interpolate(low,size=(h,w),mode="bilinear",align_corners=False)
            frame=next(stream,None)
            if frame is None:
                break
            if compare is not None:
                estimates.append(y[0,0,:POSE].clone())
                observations.append(token[0,0,:PIXELS].clone())
                if active:
                    hidden.append(hnow[0,0].clone())
            target=tensor(frame,device)
            write(bytes_rgb(prediction))
            reference=(target-prediction)
            row=torch.stack([reference.abs().mean(),(target-current).abs().mean(),
                             (target-low).abs().mean(),(target-coarse).abs().mean(),
                             reference.square().mean()]).tolist()
            result.append(row)
            if stabilize:
                measures.append(arc.dict() if arc is not None else None)
            current_pixels=frame
            previous,current=current,target
            if len(result)%48==0:
                print(f"{len(result)} native forecasts",flush=True)
    columns=["mae","hold","bilinear_preview","transport","mse"]
    if not result:
        raise ValueError("At least two exposures are required")
    means=dict(zip(columns,torch.tensor(result,dtype=torch.float64).mean(0).tolist()))
    equivalence={}
    if compare is not None:
        with np.load(compare) as check:
            observed=torch.stack(observations).cpu().numpy()
            poses=torch.stack(estimates).cpu().numpy()
            if not np.array_equal(observed,check["detector"].reshape(len(result),-1)):
                raise AssertionError("Physical and RGB decoders saw different camera inputs")
            diff=np.abs(poses-check["output"][:,:POSE])
            if not np.isfinite(diff).all() or diff.max()>2e-4:
                raise AssertionError(f"Inconsistent physical head {diff.max()}")
            equivalence=dict(comparison=str(compare),identical_sensor=True,
                             max_pose_discrepancy=float(diff.max()))
            if active:
                supplied=torch.stack(hidden).cpu().numpy()
                if not np.array_equal(supplied,check["control_hidden"]):
                    raise AssertionError("Native decoder and physical forecast used different controlled states")
                equivalence["identical_controlled_hidden"]=True
    audit=dict(width=w,height=h,targets=len(result),fps=fps,source=str(source),model=str(model_folder),
               weights_sha256=hashlib.sha256((Path(model_folder)/"model.pt").read_bytes()).hexdigest(),
               decoder_sha256=hashlib.sha256(Path(refiner).read_bytes()).hexdigest() if refiner else None,
               **equivalence,
               refiner=str(refiner) if refiner else None,
               variant=cfg.variant,seed=cfg.seed,columns=columns,means=means,frames=result,
               limb_constraint=stabilize,limb_measurements=measures,sky_transport=sky)
    if active:
        audit["controller"]=active.provenance
    dump(Path(output).with_suffix(".json"),audit)
    print(means,flush=True)
    return audit
