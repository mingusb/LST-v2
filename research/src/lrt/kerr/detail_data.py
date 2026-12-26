"""High-resolution video training windows. Source trajectories remain disjoint."""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
from torch.nn import functional as F

from .corpus import load_bank
from .movies import expose
from .training import dump


FAMILIES=("","whirl_","dense_","polar_")
SEEDS={"train":45182,"dev":98214,"test":68213}


def draw_windows(root,split,n,length,seed,context):
    """Draw short high-resolution segments with an earlier coarse context.

    The decoder receives frames up to the current index only. Starting
    positions include a mix of ordinary and terminal portions of flights.
    """
    rng=np.random.default_rng(seed)
    records=[]
    for f,prefix in enumerate(FAMILIES):
        name=prefix+split
        meta=json.loads((Path(root)/(name+".json")).read_text())
        count=n//len(FAMILIES)
        order=np.concatenate([rng.permutation(meta["n"]) for _ in range(count//meta["n"]+1)])[:count]
        for j in range(count):
            end=meta["t"]-length
            if end<context:
                raise ValueError("This bank is shorter than the clip plus context")
            start=int(rng.integers(context,end+1))
            if split=="train" and j%6==1:
                start=max(context,end-int(rng.integers(0,max(1,meta["t"]//18))))
            records.append(dict(source=name,index=int(order[j]),first=start,kind=f))
    rng.shuffle(records)
    return records


def render_segments(data,root,split, *, n=256,width=512,length=6,context=14,ss=2,pack=16):
    """Store the native detector samples as uncompressed arrays in atomic packs."""
    if n%4 or length<3 or width%64 or n%pack:
        raise ValueError("Require equal family counts, at least 3 frames, and a complete pack")
    seed=SEEDS[split]+width*13
    folder=Path(root)/f"{split}_{width}"
    folder.mkdir(parents=True,exist_ok=True)
    settings=dict(n=n,width=width,length=length,ss=ss,seed=seed,context=context,pack=pack,split=split)
    plans=draw_windows(data,split,n,length,seed,context)
    manifest=folder/"segments.json"
    config=dict(settings=settings,windows=plans)
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError("Existing native bank has different settings")
    dump(manifest,config)
    banks={name:load_bank(Path(data)/(name+".npz")) for name in set(p["source"] for p in plans)}
    photos=pack*length
    t0=perf_counter()
    done=0
    height=width//2
    max_batch=max(1,min(16,int(1350000/(width*height*ss**2))))
    for offset in range(0,n,pack):
        target=folder/f"frames_{offset:05d}.npz"
        if target.exists():
            continue
        native=np.empty((pack,length,height,width,3),np.uint8)
        prefix=np.empty((pack,context,32,64,3),np.uint8)
        unresolved=np.zeros((pack,length),np.int32)
        batch=plans[offset:offset+pack]
        for polar in (False,True):
            ix=[i for i,item in enumerate(batch) if bool(item["kind"]%2)==polar]
            if not ix:
                continue
            data_list=[]
            for i in ix:
                row=batch[i]
                b=banks[row["source"]]
                k,t=row["index"],row["first"]
                prefix[i]=b["frames"][k,t-context:t].numpy()
                data_list.append((b["state"][k,t:t+length],b["a"][k].expand(length),
                   b["roll"][k,t:t+length],b["yaw"][k,t:t+length],b["pitch"][k,t:t+length]))
            state,a,roll,yaw,pitch=(torch.cat(v) for v in zip(*data_list))
            feed=expose(state,a,roll,yaw,(width,height),ss=ss,batch=max_batch,fov=91. if polar else 72.,
                        hdr=polar,pitch=pitch,fac=.062)
            for j,(rgb,bad) in enumerate(feed):
                i,t=ix[j//length],j%length
                native[i,t]=rgb
                unresolved[i,t]=bad
            if j+1!=len(ix)*length:
                raise RuntimeError("Premature end of segment")
        if unresolved.sum():
            raise ArithmeticError(f"{unresolved.sum()} unresolved rays in pack {offset}")
        tmp=target.with_suffix(".partial.npz")
        np.savez(tmp,frames=native,context=prefix,unresolved=unresolved)
        tmp.replace(target)
        done+=photos
        print(f"{split} {width} | {offset+pack}/{n} windows | {done/(perf_counter()-t0):.2f} fps",flush=True)
    dump(folder/"complete.json",dict(**settings,total_rays=n*length*height*width*ss*ss,unresolved=0))


def load_segments(folder, *, limit=None):
    folder=Path(folder)
    meta=json.loads((folder/"segments.json").read_text())
    p=meta["settings"]
    count=limit or p["n"]
    if count>p["n"] or count%p["pack"]:
        raise ValueError("Requested segment count does not cover whole packs")
    prefix=torch.empty(count,p["context"],32,64,3,dtype=torch.uint8)
    native=torch.empty(count,p["length"],p["width"]//2,p["width"],3,dtype=torch.uint8)
    for i in range(0,count,p["pack"]):
        with np.load(folder/f"frames_{i:05d}.npz",allow_pickle=False) as pack:
            assert not pack["unresolved"].any()
            prefix[i:i+p["pack"]].copy_(torch.from_numpy(pack["context"]))
            native[i:i+p["pack"]].copy_(torch.from_numpy(pack["frames"]))
    return native,prefix,meta["windows"][:count]


@torch.no_grad()
def features(model,native,prefix,device="cuda",batch=16,*,active=None):
    """Cache the temporal state from the frozen camera model for each input."""
    from .native import detector,readout
    from .sensors import video_only
    if model.training or model.recirc_gate is None or model.transport is None:
        raise ValueError("Expected a frozen full model with motion readout")
    result=[]
    for i in range(0,len(native),batch):
        prev=prefix[i:i+batch].to(device).float()/255.
        # A target at j+1 is excluded from the input token at j by the
        # strictly causal model. Never embed the last native frame.
        # Group exposure batches so 1280+ pixels fit on a laptop GPU.
        obs=native[i:i+batch,:-1]
        reduced=[]
        for chunk in obs.flatten(0,1).split(12):
            reduced.append(detector(chunk.to(device).permute(0,3,1,2).float()/255.))
        camera=torch.cat(reduced,0).reshape(len(obs),obs.size(1),32,64,3)
        x=video_only(torch.cat((prev,camera),1))
        if active is None:
            _,tr=model(x,return_traces=True)
            hidden=tr.h_src
        else:
            live,_=active.sequence(x)
            hidden=live["hidden"]
        h=hidden[:,prev.size(1)+1:].reshape(-1,model.d_model)
        field,proposal=readout(model,h)
        result.append((field,proposal,model.ln_f(h)))
    return tuple(torch.cat(v) for v in zip(*result))
