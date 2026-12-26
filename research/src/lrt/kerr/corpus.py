"""Deterministic, disjoint movie banks for training and blind-flight tests."""

from pathlib import Path
import json
from time import perf_counter

import numpy as np
import torch

from .flights import flights, Flight
from .movies import expose

WIDTH, HEIGHT, FOV = 64, 32, 72.
SPLITS = {
    # (independent flights, frames, scene seed, family)
    "pilot": (128, 48, 311, "both"),
    "dev": (96, 48, 401, "both"),
    "train": (2048, 48, 7321, "both"),
    "test": (256, 48, 78593, "both"),
    # Drawn after both initial controllers and their recovery rule were fixed.
    "reserve_test": (96, 48, 736273, "both"),
    "twins": (64, 48, 2107, "orbit"),
    "long": (32, 192, 71847, "orbit"),
    "hero": (1, 216, 282, "plunge"),
    "whirl_train": (160, 192, 71890, "whirl"),
    "whirl_dev": (12, 192, 56197, "whirl"),
    "whirl_test": (32, 192, 93207, "whirl"),
    "north": (1, 864, 413, "whirl"),
    "calibration": (32, 48, 974815, "both"),
    "whirl_calibration": (8, 192, 134663, "whirl"),
    "twins_dev": (24, 48, 334102, "orbit"),
    "dense_train": (192, 216, 177744, "both"),
    "dense_dev": (16, 216, 61393, "both"),
    "dense_test": (32, 216, 86112, "both"),
    "polar_train": (48, 864, 70046, "whirl"),
    "polar_dev": (4, 864, 81037, "whirl"),
    "polar_test": (8, 864, 68927, "whirl"),
}


def rotated_pairs(flight):
    """Rotate a whole orbit and its momentum by pi. Same metric, new sky."""
    partner = flight.state.clone()
    partner[..., [1,2,4,5]] *= -1
    doubled = {k:torch.cat((v,v)) for k,v in vars(flight).items()}
    doubled["state"] = torch.cat((flight.state,partner))
    return Flight(**doubled)


def generate(root, split, batch=128, ss=2, device="cuda"):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"{split}.npz"
    if path.exists():
        raise FileExistsError(path)
    n,t,seed,kind = SPLITS[split]
    t0=perf_counter()
    print(f"{split} | {n} x {t}, seed {seed}",flush=True)
    if kind=="whirl":
        from .whirl import captures
        traj,pitch = captures(n,t,seed,director=split=="north")
        fov=91.
    else:
        traj = flights(n,t,seed,kind,extended=(split=="long"),hero=(split=="hero"),
                       max_step=.012 if split!="hero" else .007)
        fov=FOV
        pitch=None
    if split in ("twins","twins_dev"):
        traj = rotated_pairs(traj)
        n *= 2
    audit = traj.check()
    print(f"Physics {audit}, {perf_counter()-t0:.1f} s",flush=True)
    cfg = dict(split=split, n=n, t=t, seed=seed, kind=kind, width=WIDTH,
               height=HEIGHT, fov=fov, ss=ss, temporal_order="increasing proper time",
               sky="NASA SVS Deep Star Maps 2020, Ernie Wright, 16K Galactic")
    total=n*t
    rgb = np.empty((n,t,HEIGHT,WIDTH,3),dtype=np.uint8)
    flat = rgb.reshape(total,HEIGHT,WIDTH,3)
    bad = np.zeros(total,dtype=np.int32)
    start=perf_counter()
    for i,(frame,missing) in enumerate(expose(traj.state.flatten(0,1),
                traj.a[:,None].expand(-1,t).flatten(),traj.roll.flatten(),traj.yaw.flatten(),
                (WIDTH,HEIGHT),ss=ss,fov=fov,batch=batch,device=device,hdr=kind=="whirl",
                pitch=None if pitch is None else pitch.flatten())):
        flat[i]=frame
        bad[i]=missing
        if (i+1)%4096==0 or i+1==total:
            print(f"{split} {i+1}/{total}, {(i+1)/(perf_counter()-start):.1f} fps, "
                  f"{int(bad.sum())} unresolved samples",flush=True)
    cfg.update(audit,unresolved_rays=int(bad.sum()),total_rays=int(rgb.size//3*ss*ss),
               seconds=perf_counter()-t0)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp,frames=rgb,**{k:v.numpy() for k,v in vars(traj).items()},
             pose=traj.pose.numpy(),bad=bad.reshape(n,t),config=json.dumps(cfg),
             pitch=np.zeros((n,t)) if pitch is None else pitch.numpy())
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    return cfg


def load_bank(path, device="cpu"):
    with np.load(path,allow_pickle=False) as raw:
        data={key:torch.from_numpy(raw[key]).to(device) for key in raw.files if key!="config"}
        data.setdefault("pitch",torch.zeros_like(data["roll"]))
        return data
