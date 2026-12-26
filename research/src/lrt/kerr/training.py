"""Train the vision LST with held-out movies and exact incremental feedback."""

from dataclasses import asdict,dataclass,replace
import hashlib
import gc
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..accelerate import TrainingStep
from ..objectives import objective_rows
from ..criticality import CriticalityEngine, METRIC_NAMES
from ..trainer import _anchored_gradients,run_phase1_burn_in

from .corpus import load_bank
from .sensors import (INPUT, POSE, SMALL, HEIGHT,WIDTH,WindowSampler,angle_delta,decode_pose,
                      encode_pose,observe,video_only)
from .vision import VideoLRT
from .maintenance import GUARDED,PEAK,guarded_burn


@dataclass(frozen=True)
class Training:
    variant: str = "full"
    passes: int = 3
    width: int = 96
    seed: int = 101
    batch: int = 16
    length: int = 20
    burn: int = 40
    steps: int = 2400
    student: int = 350
    horizon: int = 4
    lr: float = .0009
    anchor_every: int = 125
    capture: bool = True
    pilot: bool = False
    expanded: bool = True
    multirate: bool = False
    matched: bool = False
    event: bool = False
    profile_hash: str = ""
    objective_set: str = "all50"

    def __post_init__(self):
        objective_rows(self.objective_set)

    def checkpoint_settings(self):
        # Preserve the exact settings format of the all-50 checkpoints.
        data=asdict(self)
        if self.objective_set=="all50":
            data.pop("objective_set")
        return data


def load_net(folder,device="cuda",name="model.pt"):
    ck=torch.load(Path(folder)/name,map_location="cpu",weights_only=True)
    cfg=Training(**{"expanded":False,**ck["settings"]})
    model=VideoLRT(cfg.variant,cfg.width,cfg.passes,cfg.expanded,cfg.matched,cfg.event)
    model.load_state_dict(ck["weights"])
    model.objective_set=cfg.objective_set
    if model.extra_pose is not None:
        model.lock_dynamics()
    return model.to(device).eval(),cfg


def dump(path,data):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def training_banks(data,device,pilot=False,multirate=False):
    folder=Path(data)
    splits=["pilot" if pilot else "train","whirl_train"]
    if multirate:
        splits+=["dense_train","polar_train"]
    return [load_bank(folder/(split+".npz"),device) for split in splits]


@torch.no_grad()
def quick_scores(model,validation):
    """Fixed validation subset. Does not update weights or choose a checkpoint."""
    was_training=model.training
    model.eval()
    n=validation["frames"].shape[0]
    device=validation["frames"].device
    gen=torch.Generator(device=device).manual_seed(8888)
    target=encode_pose(validation)
    rgb=validation["frames"]
    blind=torch.zeros_like(target[:,:-1,0],dtype=torch.bool)
    blind[:,20:31]=True
    x,_=observe(rgb[:,:-1],target[:,:-1],mode="nav",generator=gen,blind=blind)
    out=torch.cat([model(chunk)[0] for chunk in x.split(8)])
    if was_training:
        model.train()
    pose=decode_pose(out)["pose"]
    truth=validation["pose"][:,1:].float()
    err=(out[...,SMALL:]-rgb[:,1:].float().flatten(2)/255.).abs().mean(-1)
    head=angle_delta(pose[...,2],truth[...,2]).abs()*(180/math.pi)
    radial=(pose[...,0]/truth[...,0]-1.).abs()
    return dict(rgb_mae=err.mean().item(),blind_mae=err[blind].mean().item(),
                angle_deg=head.mean().item(),radius_rel=radial.mean().item(),
                blind_deg=head[blind].mean().item())


def clean_input(batch):
    """Repackage observed training frames as RGB only for geometry probes."""
    rgb=batch[...,INPUT+SMALL:].reshape(*batch.shape[:2],HEIGHT,WIDTH,3)
    return video_only(rgb)


def train(folder,settings,banks,validation,device="cuda", *, empirical=None,profile=None,clips=None,
          calibration_root=Path("data/kerr"),end_after_burn=False):
    folder=Path(folder)
    c=settings
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"training.json").exists():
        prev=json.loads((folder/"training.json").read_text(encoding="utf-8"))
        if asdict(Training(**{"expanded":False,**prev["settings"]}))!=asdict(c):
            raise ValueError(f"Existing settings differ at {folder}")
        print(f"Reusing {folder}",flush=True)
        return prev
    if not (c.length>c.horizon+2 and c.batch>=4 and c.steps>=1):
        raise ValueError("Training needs batch >=4 and a prefix of three or more frames")
    t0=perf_counter()
    def say(s):
        print(f"[{folder.name}, {perf_counter()-t0:.1f}s] {s}",flush=True)
    torch.manual_seed(c.seed)
    model=VideoLRT(c.variant,c.width,c.passes,c.expanded,c.matched,c.event).to(device)
    model.objective_set=c.objective_set
    prior=None
    equivalent=c.variant.replace("closed_","fixed_")
    guarded=equivalent in GUARDED
    parent=None
    sealed_source=None
    tangent_source=None
    if model.sealed:
        # Branch at the *saved* final burn. Do not restore parameters at the
        # end of optimization. The entire RGB feedback loop stays frozen.
        branch=folder.parent/equivalent
        source=branch/"after_burn.pt"
        base=torch.load(source,map_location="cpu",weights_only=True)
        parent=json.loads((branch/"training.json").read_text(encoding="utf-8"))
        if base["settings"]!=replace(c,variant=equivalent).checkpoint_settings() or base["settings"]!=parent["settings"]:
            raise ValueError("Closed loop needs an exactly matched after-burn checkpoint")
        model.load_state_dict(base["weights"])
        sealed_source=dict(source=equivalent,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        prior=parent["pretraining"]
        del base
    elif c.variant in ("fixed_warm","fixed_center") or guarded:
        if c.variant=="fixed_tangent":
            base="tangent"
        else:
            base="lagged" if c.variant in ("fixed_lagged","fixed_marginal","fixed_path") else "full"
        source=folder.parent/base/"model.pt"
        saved=torch.load(source,map_location="cpu",weights_only=True)
        expected=replace(c,variant=base)
        if saved["settings"]!=expected.checkpoint_settings():
            raise ValueError("A warm control requires the matching full model before recalibration")
        missing,extra=model.load_state_dict(saved["weights"],strict=False)
        if extra or not missing or not all(k.startswith("extra_pose.") or
                                              (c.variant=="fixed_regulated" and ".regulator." in k) or
                                              (c.variant in ("fixed_marginal","fixed_path") and ".marginal." in k) for k in missing):
            raise ValueError("Unexpected keys loading pretraining weights")
        prior=dict(source=base,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        del saved
    if c.variant in ("fixed_marginal","fixed_path"):
        from .marginal import pilot_attention
        if profile is None:
            raise ValueError("A calibrated attention distribution is required")
        prior["attention"]=pilot_attention(profile,calibration_root)
        for layer in model.layers:
            layer.marginal.calibrate(prior["attention"]["marginal"])
    if equivalent in ("tangent","fixed_tangent"):
        from .marginal import install_tangent
        if profile is None:
            raise ValueError("The tangent variant requires an empirical pilot")
        frozen={k:v.clone() for k,v in model.named_parameters() if not v.requires_grad}
        tangent_source=install_tangent(model,profile,calibration_root)
        if c.variant!="tangent" and any(not torch.equal(frozen[k],v) for k,v in
                                       model.named_parameters() if k in frozen):
            raise ValueError("Previously frozen transition changed since pilot initialization")
        del frozen
    if c.variant=="fixed_regulated":
        if profile is None:
            raise ValueError("A fixed pilot vector is required for feedback control")
        model.recirc_gate.regulator.calibrate(profile.center[39],profile.center[41])
        model.layers[-1].regulator.calibrate(profile.center[34])
    nparam=sum(p.numel() for p in model.parameters())
    gpu=next(model.parameters()).is_cuda
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    say(f"{nparam:,} parameters, {c.passes} middle passes, {c.steps}+{c.student} updates")
    train_sampler=WindowSampler(banks,c.seed+135,length=c.length,batch=c.batch,
                                mix_clean=c.expanded,terminal=c.event)
    if profile is not None and not c.matched:
        raise ValueError("Empirical profile requires a matched eight-state measurement")
    if c.variant in ("original_targets","no_criticality"):
        profile=None
    if c.variant=="point_targets":
        if profile is None:
            raise ValueError("A point target requires the pilot profile")
        empirical=profile.center
        profile=None
    if equivalent=="fixed_center" or guarded:
        if profile is None:
            raise ValueError("Need an observed target vector")
        # No dead zone during the concentration experiment. The pilot
        # intervals and scales for all evaluations remain untouched.
        profile=replace(profile,lower=profile.center,upper=profile.center)
    engine=CriticalityEngine(c.width,targets=empirical,aligned=c.matched,profile=profile,
                             objective_set=c.objective_set,
                             carry_history=guarded or c.variant in ("lagged","tangent"))
    anchor_engine=CriticalityEngine(c.width,aligned=c.matched,objective_set=c.objective_set) if c.variant=="bands_burn" else engine
    phases={}
    def save_model(name):
        tmp=folder/(name+".tmp")
        torch.save(dict(settings=c.checkpoint_settings(),weights=model.state_dict()),tmp)
        tmp.replace(folder/(name+".pt"))
    def checkpoint(name):
        if c.matched and clips is not None:
            from .probes import observe as measure
            phases[name]=measure(model,clips,engine)
    if model.sealed:
        phases["initial"]=parent["phases"]["initial"]
    else:
        checkpoint("initial")
    burn=dict(loss=[],metrics=[])
    anchors=[]
    if model.sealed:
        burn=parent["burn"]
        say(f"Resuming from the {equivalent} burn with the complete feedback loop frozen")
    elif guarded:
        burn=guarded_burn(model,engine,banks,c,say=say)
    elif c.burn and model.cfg.criticality.enabled:
        # Use a separate, disjoint random stream for probes so toggling
        # criticality never changes the supervised examples.
        sampler=WindowSampler(banks,c.seed+172, length=c.length,batch=c.batch,mix_clean=c.expanded)
        if c.matched:
            probes=torch.cat([clean_input(sampler()) for _ in range(8)])
        else:
            probes=torch.cat([sampler()[...,:INPUT].contiguous() for _ in range(4)])
        trace=run_phase1_burn_in(model,engine,probes,n_steps=c.burn,seq_len=9 if c.matched else 8,
                  lr=.000055 if prior else .00055,
                  log_every=1,real_only=True,generator=torch.Generator(device=device).manual_seed(c.seed+11))
        burn=dict(loss=trace.burn_in_loss,metrics=np.array(trace.burn_in_metrics).tolist())
        say(f"{len(engine.training_indices)} selected objectives, burn-in {burn['loss'][0]:.2f} -> {burn['loss'][-1]:.2f}")
        del probes
    if c.matched:
        save_model("after_burn")
    locked=model.extra_pose is not None
    if locked:
        model.lock_dynamics()
    checkpoint("after_burn")
    if model.sealed and not np.array_equal(phases["after_burn"],parent["phases"]["after_burn"]):
        raise AssertionError("Copied burn did not reproduce the reference measurements")
    if end_after_burn:
        if not c.matched or "after_burn" not in phases:
            raise ValueError("Reproduction requires logged comparison clips")
        return dict(settings=c.checkpoint_settings(),phases=phases,burn=burn)
    trainable=[p for p in model.parameters() if p.requires_grad]
    mutable=sum(p.numel() for p in trainable)
    if locked:
        say(f"Locked recurrent dynamics, {mutable:,} parameters in " +
            ("the pose readout only" if model.sealed else "the pose, motion and RGB readouts"))
    opt=torch.optim.AdamW(trainable,lr=c.lr,weight_decay=.01,betas=(.9,.97),fused=gpu)
    history=[]
    for stage,total,free,peak in (("teacher",c.steps,0,c.lr),("student",c.student,c.horizon,c.lr*.24)):
        if not total:
            continue
        graph=TrainingStep(model,lambda batch:model.losses(batch,free),train_sampler(),
                           capture=gpu and c.capture)
        running=[]
        every=max(25,min(200,total//4))
        for step in range(1,total+1):
            warm=min(100,max(1,total//10))
            lr=peak*min(1.,step/warm)*(.09+.91*.5*(1+math.cos(math.pi*max(0,step-warm)/max(1,total-warm))))
            opt.param_groups[0]["lr"]=lr
            batch=train_sampler()
            opt.zero_grad(set_to_none=True)
            objective,alignment=graph(batch)
            if not locked and c.anchor_every and step%c.anchor_every==0 and model.cfg.criticality.enabled:
                probe=clean_input(batch[:1,:9]) if c.matched else batch[:1,:8,:INPUT]
                m,loss=_anchored_gradients(model,anchor_engine,probe,model.cfg.criticality.task_crit_weight)
                anchors.append(dict(stage=stage,step=step,loss=float(loss),metrics=m.detach().cpu().tolist()))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            running.append(torch.stack((objective,alignment,norm)))
            if step==1 or step%every==0 or step==total:
                means=torch.stack(running).mean(0).tolist()
                running=[]
                if not all(math.isfinite(x) for x in means):
                    raise RuntimeError(f"Invalid gradient or objective {means}")
                row=dict(stage=stage,step=step,task=means[0],settling=means[1],grad=means[2],lr=lr)
                if step==total or step%max(500,2*every)==0:
                    row["dev"]=quick_scores(model,validation)
                history.append(row)
                report=" ".join(f"{k}={v:.4f}" for k,v in row.get("dev",{}).items())
                say(f"{stage} {step}/{total} task={means[0]:.5f} settling={means[1]:.5f} {report}")
        checkpoint("after_"+stage)
        if locked and c.matched:
            if not np.array_equal(phases["after_burn"],phases["after_"+stage]):
                delta=np.abs(np.subtract(phases["after_burn"],phases["after_"+stage]))
                raise AssertionError(f"Diagnostic change in a locked core {delta.max()}")
        # Release the captured training graph before allocating the next one.
        opt.zero_grad(set_to_none=True)
        del graph
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
    save_model("model")
    result=dict(settings=c.checkpoint_settings(),params=nparam,history=history,burn=burn,
                trainable_after_burn=mutable,locked=locked,pretraining=prior,
                  sealed_source=sealed_source,tangent_source=tangent_source,
                burn_lr=PEAK if guarded else .000055 if prior else .00055,
                metric_names=METRIC_NAMES,anchors=anchors,elapsed=perf_counter()-t0,
                peak_mib=(torch.cuda.max_memory_allocated()/2**20 if gpu else None),
                calibration=("guarded" if guarded else "concentrate" if equivalent=="fixed_center" else
                             "bands" if profile is not None else ("default" if empirical is None else "point")),
                anchor_profile=anchor_engine.profile is not None,phases=phases)
    if c.objective_set!="all50":
        result["criticality_objectives"]=list(objective_rows(c.objective_set))
    dump(folder/"training.json",result)
    say("Saved model and training log")
    return result
