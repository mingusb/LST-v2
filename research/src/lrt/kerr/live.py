"""One controller for physical forecasts, the native decoder and independent replay.

The detector, hidden recurrence and decoder share the requested device.
An adapter pins the original burn reference even across device changes.
The legacy paired measurements used one CPU thread.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import json

import numpy as np
import torch

from .control_head import digest,load_adapter
from .device_plan import reference_path
from .deployment import Law,controlled,rollout
from .pose_history import read_pose
from .training import load_net

PROFILE=Path("results/video_calibration/p1/profile.json")


@dataclass
class CameraLaw:
    policy: object
    rule: Law
    provenance: dict

    @property
    def model(self):
        return self.policy.model

    def _check_device(self,packet):
        if packet.device!=next(self.model.parameters()).device:
            raise ValueError("Camera and controller must share one device")

    @torch.no_grad()
    def sequence(self,x,every=0):
        self._check_device(x)
        return rollout(self.policy,x,self.rule,every=every)

    @torch.no_grad()
    def step(self,token,state):
        """Exactly one input, with no future exposure or truth argument."""
        if token.ndim!=3 or token.size(1)!=1:
            raise ValueError("One camera packet per step")
        self._check_device(token)
        y,new,info=self.policy.step(token,state,False)
        y=read_pose(self.policy,y,state,info,state.trunk.step_idx)
        return y,new,info["h_src"]


def control_id(controller):
    return digest(controller) if controller is not None else None


def activate(folder,controller,*,burn=False,profile=PROFILE,device="cuda"):
    if controller is None:
        return None
    folder=Path(folder)
    device=str(device)
    stored=torch.load(controller,weights_only=True,map_location="cpu")
    source,calibration=reference_path(folder,device,pinned=stored.get("calibration_device","cpu"))
    binding=digest(source)
    if stored.get("calibration_sha256",binding)!=binding:
        raise ValueError("The controller's calibration report changed")
    report=json.loads(source.read_text(encoding="utf8"))
    sig=report["signature"]
    expected={"profile":profile,"final":folder/"model.pt","after_burn":folder/"after_burn.pt",
              "log":folder/"training.json"}
    if (not report["locked"] or sig["device"]!=calibration or sig["precision"]!="highest"
            or any(digest(file)!=sig[key] for key,file in expected.items())):
        raise ValueError("Controller requires the matching locked development audit")
    if torch.get_float32_matmul_precision()!="highest":
        raise ValueError("Use highest precision for the audited recurrence")
    if device=="cpu" and torch.get_num_threads()!=1:
        raise ValueError("Historical CPU runs require one thread")
    if stored["base"]!=sig["final"] or stored["profile"]!=sig["profile"]:
        raise ValueError("Mismatched controller and training run")
    rule=Law(**stored["law"])
    if rule.order or rule.angular or rule.arrival:
        raise ValueError("This comparison preserves the original reference and outcome law")
    point=np.asarray(report["burn_point"])
    scale=np.asarray(json.loads(Path(profile).read_text(encoding="utf8"))["scale"])
    if (point.shape!=(50,) or point.shape!=scale.shape or not np.isfinite(point).all()
            or not np.isfinite(scale).all() or (scale<=0.).any()):
        raise ValueError("Invalid frozen reference")
    model,cfg=load_net(folder,device,"after_burn.pt" if burn else "model.pt")
    policy,reference,_=controlled(model,point,scale,rule)
    if not np.array_equal(reference,point):
        raise ValueError("A target changed between calibration and inference")
    if not burn:
        load_adapter(policy.model,controller,dict(sig,calibration_sha256=binding),rule,stored["case"],policy=policy)
    provenance=dict(case=stored["case"],variant=cfg.variant,seed=cfg.seed,law=asdict(rule),
             path=str(controller),sha256=control_id(controller),profile=sig["profile"],
             calibration=binding,device=device,
             after_burn=burn,history_lags=stored.get("lags",[]) if not burn else [])
    if calibration!=device:
        provenance["calibration_device"]=calibration
    return CameraLaw(policy,rule,provenance)
