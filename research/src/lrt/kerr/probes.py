"""Consistent film diagnostics at training checkpoints and in the live cache."""

import hashlib
from pathlib import Path
import numpy as np
import torch

from ..criticality import CriticalityEngine,METRIC_NAMES
from ..monitor import score_snapshot
from ..operating import OperatingProfile
from .assessment import stream
from .corpus import load_bank
from .sensors import video_only


def fixed_clips(root,device,n=6):
    """Independent evaluation inputs. These never enter a gradient update."""
    clips=[]
    for name in ("dev","whirl_dev"):
        with np.load(Path(root)/(name+".npz")) as data:
            rgb=torch.from_numpy(data["frames"][:n]).to(device)
        i=torch.linspace(0,rgb.size(1)-9,len(rgb),device=device).long()
        for j,start in enumerate(i.tolist()):
            clips.append(video_only(rgb[j:j+1,start:start+9]))
    return torch.cat(clips)


@torch.no_grad()
def observe(model,clips,engine):
    """Evaluate paired observations without updating a tensor in the model."""
    was=model.training
    model.eval()
    try:
        rows=[engine.evaluate_metrics(model,clip[None]).cpu().numpy() for clip in clips]
    finally:
        model.train(was)
    a=np.stack(rows)
    if not np.isfinite(a).all():
        raise ArithmeticError("Invalid matched-window diagnostic")
    return a.tolist()


def replay(model,clip):
    if clip.shape[1]!=9:
        raise ValueError("Eight observations and one withheld exposure are required")
    engine=CriticalityEngine(model.d_model,aligned=True)
    model.eval()
    probe=engine.evaluate_metrics(model,clip)
    _,samples=stream(model,clip[:,:8],interval=8,capture=False)
    live,_,error=score_snapshot(model,engine,samples[-1],clip[:,8:])
    delta=(live-probe).abs()/engine.calc.metric_scales(clip.device)
    return float(error),delta.cpu().numpy()


@torch.no_grad()
def record_flights(model,bank,indices,interval):
    engine=CriticalityEngine(model.d_model,aligned=True)
    frames=[]
    rows=[]
    errors=[]
    for i,j in enumerate(indices):
        z=video_only(bank["frames"][j:j+1])
        _,samples=stream(model,z[:,:-1],interval=interval)
        for s in samples:
            metric,_,err=score_snapshot(model,engine,s,z[:,s.step:s.step+1])
            frames.append([int(j),s.step])
            rows.append(metric)
            errors.append(err)
    return np.asarray(frames),torch.stack(rows).cpu().numpy(),torch.stack(errors).cpu().numpy()


def calibrate(model,ckpt,root,out,interval=8):
    """Create one profile from flights that never enter training or scoring."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    device=next(model.parameters()).device
    weights=hashlib.sha256((Path(ckpt)/"model.pt").read_bytes()).hexdigest()
    if (out/"profile.json").exists():
        old=OperatingProfile.read(out/"profile.json")
        if old.provenance["sha256"]!=weights:
            raise ValueError("An immutable profile exists for different weights")
        return old
    rows=[]
    provenance=dict(model=str(ckpt),sha256=weights,interval=interval,splits=[])
    for split in ("calibration","whirl_calibration"):
        bank=load_bank(Path(root)/(split+".npz"),device)
        keys,metrics,err=record_flights(model,bank,range(len(bank["frames"])),interval)
        if not np.isfinite(metrics).all() or np.max(err)>.002:
            raise ArithmeticError("Invalid calibration snapshot")
        np.savez_compressed(out/(split+".npz"),keys=keys,metrics=metrics,
                            names=METRIC_NAMES,errors=err)
        rows.append(metrics)
        provenance["splits"].append(dict(split=split,flights=len(bank["frames"]),
            samples=len(keys),max_replay_error=float(np.max(err))))
        print(provenance["splits"][-1],flush=True)
    # Keep both families equally represented. Choose uniformly over time
    # within each ordered set, independently of the measured values.
    size=min(len(r) for r in rows)
    selected=np.concatenate([r[np.linspace(0,len(r)-1,size).round().astype(int)] for r in rows])
    profile=OperatingProfile.fit(selected,model.d_model,provenance)
    profile.save(out/"profile.json")
    return profile
