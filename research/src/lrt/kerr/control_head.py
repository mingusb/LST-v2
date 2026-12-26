"""An optional pose-only refit on training streams from a given controller."""
from dataclasses import asdict

import torch
import hashlib
from pathlib import Path
from .deployment import Law
from .device_plan import check_binding
from .pose_history import attach,LAGS


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(law_dict):
    return asdict(Law(**law_dict))


def validate_feature(index,identity,law,case,split,n,mode,source,first,stop):
    expected=dict(source=source,variant=case,init=identity["final"],calibration=identity["profile"],
                  law=asdict(law),split=split,mode=mode,n=n,first=first,stop=stop,version=1)
    check_binding(index,identity)
    normalized={**index,"law":canonical(index["law"])}
    if not all(normalized.get(key)==value for key,value in expected.items()):
        raise ValueError("Incompatible controlled training states")
    if split not in ("train","dense_train","polar_train","whirl_train"):
        raise ValueError("Only training states are allowed in this readout")


def load_adapter(net,path,identity,law,case,*,policy=None):
    """Accept only the pose residual of a verified compatible closed model."""
    if net.training or not net.sealed or net.extra_pose is None:
        raise ValueError("Need a sealed closed model with a separate pose head")
    stored=torch.load(path,weights_only=True,map_location="cpu")
    check_binding(stored,identity)
    if (stored["version"]!=1 or stored["base"]!=identity["final"]
            or stored["profile"]!=identity["profile"] or canonical(stored["law"])!=asdict(law)
            or stored["case"]!=case):
        raise ValueError("Readout fit does not match the controller and base weights")
    for item in stored["training"]:
        validate_feature(item,identity,law,case,item["split"],item["n"],item["mode"],
                         item["source"],item["first"],item["stop"])
    if not stored["training"] or not all(v.isfinite().all() for v in stored["head"].values()):
        raise ValueError("Invalid fitted readout")
    head=net.extra_pose
    if stored.get("lags"):
        if tuple(stored["lags"])!=LAGS or policy is None or policy.model is not net:
            raise ValueError("A history adapter needs its associated active controller")
        head=attach(policy)
    head.load_state_dict(stored["head"],strict=True)
    return dict(identity,readout=digest(path))
