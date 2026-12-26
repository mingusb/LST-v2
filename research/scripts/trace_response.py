"""Attribute the first growth of a camera perturbation without changing control.

Select the largest step-30 amplification for a given development trial,
then rerun the same batch with read-only observation of its local solves.
The projection of each term on the total step difference sums to one
before the hard magnitude limit, up to rounding. It is a diagnostic of the
local solver, not an attribution for the nonlinear recurrent system.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import torch

from control_path import CASES,source
from control_drive import digest
from lrt.kerr.controlled_impulse import response
from lrt.kerr.deployment import controlled
from lrt.kerr.sensors import video_only
from lrt.kerr.training import dump


def inspect(policy,when,rows):
    base=policy.linearize
    steps=[]
    positions=[str(i) for i in policy.active]+["pose"]*(policy.size-len(policy.active))
    tick=-1

    def collect(iteration,change,*params):
        nonlocal tick
        error,jac=base(iteration,change,*params)
        if iteration==0:
            tick+=1
        if tick not in when:
            return error,jac
        e=error[rows]
        j=jac[rows]
        x=change[rows]
        gram=j@j.transpose(1,2)+policy.settings.damping*policy.eye
        coef=torch.linalg.solve_ex(gram,e[...,None])[0]
        pieces=coef*j
        step=pieces.sum(1)
        w=policy.width
        db=params[0][rows]
        h=params[3][rows]
        history=params[4][rows,-1]
        size=db.norm(dim=-1,keepdim=True).clamp_min(1.e-9)
        hidden=h.norm(dim=-1,keepdim=True).clamp_min(1.e-9)
        dh=step[:,w:]@policy.recolor@policy.depth.T
        scale=(dh/hidden).square().sum(-1,keepdim=True)+.16*(step/size).square().sum(-1,keepdim=True)
        live=e.abs().amax(-1,keepdim=True)>1.e-8
        rate=(1.+scale/policy.pace**2).rsqrt()*live
        bound=policy.settings.limit*size
        y=x-rate*step
        frac=(bound/y.norm(dim=-1,keepdim=True).clamp_min(1.e-12)).clamp_max(1.)
        parts=pieces*rate[:,None]
        delta=parts[1]-parts[0]
        shift=delta.sum(0)
        projected=delta@shift/shift.square().sum().clamp_min(1.e-24)
        share={}
        for name,p in zip(positions,projected):
            share[name]=share.get(name,0.)+float(p)
        z=h+x[:,w:]@policy.recolor@policy.depth.T
        c=z-z.mean(-1,keepdim=True)
        order=c.abs().argsort(-1)
        rank=int(.1*(w-1))
        def rms(v):
            return float((v[0]-v[1]).square().mean().sqrt())
        steps.append(dict(time=tick,iteration=iteration,drive_rms=rms(db),previous_rms=rms(history),
            raw_rms=rms(h),hidden_rms=rms(z),step_rms=rms(parts.sum(1)),rate=rate[:,0].tolist(),
            alignment_sign=((db+x[:,:w])*history).sum(-1).sign().tolist(),
            next_rms=rms(h+(frac*y)[:,w:]@policy.recolor@policy.depth.T),
            fraction=frac[:,0].tolist(),error=e.abs().amax(-1).tolist(),
            min_singular=torch.linalg.svdvals(j)[:,-1].tolist(),quantile=order[:,rank:rank+2].tolist(),
            largest=sorted(share.items(),key=lambda pair:-abs(pair[1]))[:4]))
        return error,jac
    policy.linearize=collect
    return steps


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model,cfg,point,scale,identity=source(a.folder,a.profile,"cpu","model.pt")
    path=a.data/(a.split+".npz")
    with np.load(path) as data:
        x=video_only(torch.from_numpy(data["frames"][:16]))
    for key in a.cases:
        law=CASES[key]
        root=Path("results/controlled_response")/str(cfg.seed)/cfg.variant/key/"cpu/base"/a.split/"8"
        prior=json.loads((root/"summary.json").read_text())
        if (prior["law"]!=asdict(law) or prior["flights_sha256"]!=digest(path)
                or prior["signature"]!=identity):
            raise ValueError("Need exactly the same policy and data")
        with np.load(root/"traces.npz") as raw:
            old=raw["ratio"][0]
        worst=int(old[:,-1].argmax())
        gain=old[worst,1:]/np.maximum(old[worst,:-1],1.e-10)
        peak=1+int(gain.argmax())
        policy,_,_=controlled(model,point,scale,law)
        if not hasattr(policy,"linearize"):
            raise ValueError("Only continuous-step controllers have observable substeps")
        trace=inspect(policy,set(range(max(0,peak-3),min(31,peak+3))),[worst,2*len(x)+worst])
        result=response(policy,x,law)["ratio"][0].numpy()
        np.testing.assert_array_equal(result,old)
        print(key,"episode",worst,"growth at",peak,"endpoint",round(float(old[worst,-1]),3),flush=True)
        for tick in sorted({s["time"] for s in trace}):
            steps=[s for s in trace if s["time"]==tick]
            event=max(steps,key=lambda item:item["next_rms"]-item["hidden_rms"])
            print(tick,"RMS (x1000) prev/raw/final",np.round(np.array([steps[0]["previous_rms"],
                  steps[0]["raw_rms"],steps[-1]["next_rms"]])*1.e3,3),"step",event["iteration"],
                  [(k,round(w,2)) for k,w in event["largest"][:2]],"ranks",event["quantile"],
                  "sign",event["alignment_sign"],flush=True)
        dump(root/"growth.json",dict(episode=worst,lag=peak,diagnostics=trace))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_path"))
    p.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--cases",nargs="+",default=["anneal24x100t28_off_shape_hill","fill_power_shape_roll"])
    p.add_argument("--split",choices=("dev","whirl_dev"),default="whirl_dev")
    run(p.parse_args())
