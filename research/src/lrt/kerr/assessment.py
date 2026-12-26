"""Flight-level metrics, causal replay and counterfactual navigation tests."""

from collections import deque
import math
from pathlib import Path

import numpy as np
import torch

from ..accelerate import CachedStep
from ..criticality import CriticalityEngine,METRIC_NAMES
from ..monitor import Snapshot,score_snapshot
from .corpus import HEIGHT,WIDTH,load_bank
from .sensors import (PIXELS,POSE,SMALL,angle_delta,decode_pose,encode_pose,observe,
                      supervision,unit_rgb,video_only)
from .training import dump


@torch.no_grad()
def predict(model,x,limit=1536):
    """Batched causal next-frame inference. Sequence boundaries are never joined."""
    if model.training:
        raise ValueError("Set eval() before scoring")
    return torch.cat([model(group)[0] for group in x.split(max(1,limit//x.size(1)))])


@torch.no_grad()
def free_forecast(model,prefix,steps):
    """Only the observed prefix is accepted. Future images are the model's own."""
    if model.training or prefix.size(1)<1 or steps<1:
        raise ValueError("Need an eval model, a real prefix and a positive horizon")
    out,_,state=model(prefix,return_state=True)
    forecast=[out[:,-1:]]
    for _ in range(1,steps):
        rgb=forecast[-1][...,SMALL:].reshape(len(out),1,HEIGHT,WIDTH,3)
        y,state,_=model.step(video_only(rgb),state)
        forecast.append(y)
    return torch.cat(forecast,dim=1)


@torch.no_grad()
def stream(model,x,interval=0,capture=True,*,feedback_after=None,replay_cache=None):
    """Strictly left-to-right. Snapshots can only be scored after prediction."""
    if model.training or len(x)!=1:
        raise ValueError("Use one flight with model.eval()")
    if feedback_after is not None and not 1<=feedback_after<=x.size(1):
        raise ValueError("Specify a positive observed prefix no longer than the stream")
    if replay_cache is not None and replay_cache.setdefault("owner",model) is not model:
        raise ValueError("A captured CUDA step is specific to its original model")
    state=model.init_state(1,device=x.device)
    preds=[]
    records=[]
    history=deque(maxlen=12)
    previous=None
    fast=None
    for t in range(x.size(1)):
        if feedback_after is not None and t>=feedback_after:
            # No true future instruments, validity bits or exposures enter this branch.
            current=video_only(preds[-1][...,SMALL:].reshape(1,1,HEIGHT,WIDTH,3))
        else:
            current=x[:,t:t+1]
        log=bool(interval and t>=7 and ((t-7)%interval==0 or t+1==x.size(1)))
        if (capture and current.is_cuda and model.cfg.transformer.use_rope
                and t>=model.cfg.transformer.max_cache_len and fast is None):
            fast=None if replay_cache is None else replay_cache.get("step")
            if fast is None:
                fast=CachedStep(model,current,state)
                if replay_cache is not None:
                    replay_cache["step"]=fast
        if fast is not None and not log:
            y,following,info=fast(current,state)
        else:
            y,following,info=model.step(current,state,return_attn=log)
        preds.append(y.clone())
        if interval:
            history.append(info["h_src"][0,0].clone())
            if log:
                records.append(Snapshot.capture(t+1,state,current,y,info,history,previous))
            previous=info["h_in"][0,0].clone()
        state=following
    return torch.cat(preds,1), records


def check_snapshots(model,records,targets,save_to):
    engine=CriticalityEngine(model.d_model,aligned=getattr(model,"matched_probes",False))
    rows=[]
    for snapshot in records:
        # Step 1 is the prediction for the second film frame.
        nxt=None if targets is None else targets[:,snapshot.step-1:snapshot.step]
        metrics,_,replay=score_snapshot(model,engine,snapshot,nxt)
        rows.append((snapshot.step,metrics.cpu().numpy(),replay.item()))
    steps,metrics,errors=map(np.asarray,zip(*rows))
    if not np.isfinite(metrics).all() or max(errors)>2e-3:
        raise ArithmeticError(f"Non-finite criticality probe or replay mismatch {max(errors)}")
    np.savez_compressed(save_to,frames=steps,metrics=metrics,errors=errors,names=METRIC_NAMES)
    return float(max(errors))


def inputs(bank,mode,seed=9361):
    rgb=bank["frames"][:,:-1]
    pose=encode_pose(bank)[:,:-1]
    n,t=rgb.shape[:2]
    gen=torch.Generator(device=rgb.device).manual_seed(seed)
    if mode in ("nav","rgb_gap","twins"):
        blind=torch.zeros_like(pose[...,0],dtype=torch.bool)
        if mode=="twins":
            # All camera exposures after the first 8 are missing. Only a
            # tracker packet at lap return may interrupt the common suffix.
            blind[:,8:]=True
        else:
            i=(t+1)//3
            blind[:,i:i+12]=True
        return observe(rgb,pose,mode="rgb" if mode=="rgb_gap" else "nav",generator=gen,
                       blind=blind,twins=mode=="twins")
    return observe(rgb,pose,mode=mode,generator=gen)


def metrics(output,x,bank,start=1):
    """Return scores indexed by flight and target frame. Angles in degrees."""
    stop=start+output.size(1)
    pred=decode_pose(output)
    truth=bank["pose"][:,start:stop].float()
    rgb=unit_rgb(bank["frames"][:,start:stop].flatten(2))
    d=pred["pose"]
    degree=180/math.pi
    px=output[...,SMALL:]
    dr=(px-rgb)
    # Hold the last seen exposure, including throughout a camera blackout.
    indices=(torch.arange(x.size(1),device=x.device)[None]*(x[...,PIXELS]>.5)).cummax(1).values
    last=x[torch.arange(len(x),device=x.device)[:,None],indices,:PIXELS]
    if last.size(1)!=output.size(1):
        last=last[:,-1:].expand_as(px)
    a=bank["a"].float()[:,None]
    return dict(
        rgb_mae=dr.abs().mean(-1),rgb_mse=dr.square().mean(-1),
        hold_mae=(last-rgb).abs().mean(-1),
        radius_pct=100*(d[...,0]/truth[...,0]-1.).abs(),
        latitude_deg=degree*(d[...,1]-truth[...,1]).abs(),
        angle_deg=degree*angle_delta(d[...,2],truth[...,2]).abs(),
        spin_mae=(a-pred["a"]).abs(),
        roll_deg=degree*angle_delta(pred["roll"],bank["roll"][:,start:stop].float()).abs(),
        inside=d[...,0] < 1+(1-pred["a"].square()).sqrt(),
        actual=truth[...,0] < 1+(1-a.square()).sqrt(),
        position_M=torch.linalg.vector_norm(
            pred["state"][...,1:4]-bank["state"][:,start:stop,1:4].float(),dim=-1))


def _first(mask):
    idx=mask.int().argmax(1)
    return torch.where(mask.any(1), idx, -1)


def summarize(series,blind=None):
    scores={k:v.mean(1) for k,v in series.items() if k not in ("actual","inside")}
    if blind is not None and blind.any():
        if not (blind.sum(1)>0).all():
            raise ValueError("Each scored flight must include a gap")
        for k in ("rgb_mae","hold_mae","angle_deg","radius_pct"):
            scores["blind_"+k]=(series[k]*blind).sum(1)/blind.sum(1)
    expected=_first(series["actual"])
    detected=_first(series["inside"])
    valid=expected>=0
    on_time=valid & (detected>=0) & ((expected-detected).abs()<=3)
    means={k:v.mean().item() for k,v in scores.items()}
    means.update(flights=len(expected),crossed=valid.sum().item(),
                 within_three=on_time.sum().item(),missed=(valid&(detected<0)).sum().item(),
                 false_crossing=((~valid)&(detected>=0)).sum().item())
    scores.update(expected=expected,detected=detected)
    return means,{k:v.detach().cpu().numpy() for k,v in scores.items()}


def twins_test(model,bank):
    x,closure=inputs(bank,"twins")
    half=len(x)//2
    t=_first(closure)
    if (t<17).any() or (t+9>=x.size(1)).any() or not torch.equal(t[:half],t[half:]):
        raise ValueError("Insufficient or unpaired return interval")
    ids=torch.arange(len(x),device=x.device)
    for offset in (-1,9):
        recent=x[ids[:,None],t[:,None]+offset-torch.arange(8,device=x.device)]
        if not torch.equal(recent[:half],recent[half:]):
            raise AssertionError("The two eight-frame histories must be bit-identical")
    y=predict(model,x)
    err=metrics(y,x,bank)["angle_deg"]
    target=bank["pose"][ids,t+1,2]
    separation=angle_delta(target[:half],target[half:]).abs()
    if (separation-math.pi).abs().max()>1e-6:
        raise AssertionError("Target bearings must be antipodal")
    rows={f"t{j:+d}":err[ids,t+j].cpu().numpy() for j in (-1,0,1,3,6,9)}
    rows["return_frame"]=t.cpu().numpy()
    return {k:float(v.mean()) for k,v in rows.items()},rows


@torch.no_grad()
def score(model,data,folder,split="dev",modes=("clean","nav","rgb_gap"),batch=32,*,accelerate=False):
    """Group per-flight errors before averaging. Test episodes are never tuned on."""
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    device=next(model.parameters()).device
    bank=load_bank(Path(data)/f"{split}.npz",device)
    if split in ("twins","twins_dev"):
        means,rows=twins_test(model,bank)
        np.savez_compressed(folder/f"{split}.npz",**rows)
        dump(folder/f"{split}.json",means)
        return means
    from .fast import Scorer
    process=Scorer(model,capture=accelerate)
    summary={}
    for mode in modes:
        shards=[]
        states=[]
        gaps=[]
        batch=min(batch,max(1,4608//bank["frames"].size(1)))
        for i in range(0,len(bank["frames"]),batch):
            flights={k:v[i:i+batch] for k,v in bank.items()}
            if mode=="free":
                steps=12
                prefix=10
                x=video_only(flights["frames"][:,:prefix])
                out=free_forecast(model,x,steps)
                shards.append(metrics(out,x,flights,prefix))
            else:
                x,_=inputs(flights,mode,seed=9361+i)
                out=process(x)
                shards.append(metrics(out,x,flights))
                gaps.append(x[...,PIXELS]==0)
            states.append(out[...,:POSE].clone().cpu().numpy())
            del out,x
        series={k:torch.cat([v[k] for v in shards]) for k in shards[0]}
        means,paths=summarize(series,torch.cat(gaps) if gaps else None)
        np.savez_compressed(folder/f"{split}_{mode}.npz",**paths,encoded_pose=np.concatenate(states),
                   **{f"curve_{k}":v.cpu().numpy() for k,v in series.items()})
        summary[mode]=means
        print(f"{split} {mode} | {means['rgb_mae']:.4f} MAE vs hold {means['hold_mae']:.4f}, "
              f"radius {means['radius_pct']:.2f}%, bearing {means['angle_deg']:.2f} deg",flush=True)
    dump(folder/f"{split}.json",summary)
    return summary
