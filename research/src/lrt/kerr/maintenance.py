"""Task-aware final burn, using a supervised update stream disjoint from probes."""
import math

import numpy as np
import torch

from ..accelerate import TrainingStep
from ..trainer import _anchored_gradients
from .sensors import INPUT,SMALL,HEIGHT,WIDTH,WindowSampler,video_only

GUARDED=("fixed_balanced","fixed_regulated","fixed_lagged","fixed_marginal","fixed_path","fixed_tangent")
UPDATES=8
PEAK=.000125
STRENGTH=2.


def probe(batch,iteration):
    # All four exposure rates contribute. The number of prior exposures is
    # cycled separately from the family, with the same eight-state statistic.
    length=batch.size(1)
    depth=min((8,12,16,20)[(iteration//2)%4],length)
    index=(iteration*7+iteration//16)%len(batch)
    example=batch[index:index+1,:depth]
    raw=example[...,INPUT+SMALL:].reshape(1,depth,HEIGHT,WIDTH,3)
    # For two of every three probes, use clean shifted exposures. Otherwise
    # use the actual noisy observation history, including intermittent gaps.
    # The withheld outcome is always a real exposure, with no pose label.
    if iteration%3==2:
        return torch.cat((example[...,:INPUT],video_only(raw[:,-1:])),1)
    if depth<length:
        return video_only(batch[index:index+1,:depth+1,INPUT+SMALL:].reshape(1,depth+1,HEIGHT,WIDTH,3))
    return video_only(raw)


def guarded_burn(model,engine,banks,c,*,say=print):
    if not engine.carry_history or c.length<10 or c.burn<=0:
        raise ValueError("The final burn requires matching history, outcome, and calibration steps")
    model.train()
    gpu=next(model.parameters()).is_cuda
    fit=WindowSampler(banks,c.seed+8191,length=c.length,batch=c.batch,mix_clean=True,terminal=True)
    examples=WindowSampler(banks,c.seed+8192,length=c.length,batch=c.batch,mix_clean=True,terminal=True)
    opt=torch.optim.AdamW(model.parameters(),lr=PEAK,weight_decay=.001,betas=(.9,.97),fused=gpu)
    penalty=None
    if c.variant in ("fixed_path","fixed_tangent"):
        from .homeostasis import PathPenalty
        penalty=PathPenalty(engine.profile,next(model.parameters()).device,objective_set=engine.objective_set)
    graph=TrainingStep(model,lambda batch:model.losses(batch,0,penalty),fit(),capture=gpu and c.capture)
    aux=[]
    metrics=[]
    losses=[]
    task=[]
    for j in range(c.burn):
        lr=PEAK*(.1+.9*.5*(1.+math.cos(math.pi*j/c.burn)))
        opt.param_groups[0]["lr"]=lr
        supervised=[]
        aligned=[]
        for step in range(UPDATES):
            opt.zero_grad(set_to_none=True)
            objective,extra=graph(fit())
            supervised.append(objective.clone())
            if penalty is not None:
                aligned.append(extra.clone())
            if step==UPDATES-1:
                signal=probe(examples(),j)
                m,loss=_anchored_gradients(model,engine,signal,STRENGTH)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        metrics.append(m.detach().cpu().tolist())
        losses.append(float(loss))
        task.append(float(torch.stack(supervised).mean()))
        if penalty is not None:
            aux.append(float(torch.stack(aligned).mean()))
        if not np.isfinite(losses[-1]+task[-1]+(aux[-1] if aux else 0.)):
            raise ArithmeticError("Non-finite objective during final burn")
        if j==0 or (j+1)%20==0:
            say(f"Calibration {j+1}/{c.burn} supervised={task[-1]:.5g} point loss={losses[-1]:.5g}")
    opt.zero_grad(set_to_none=True)
    result=dict(metrics=metrics,loss=losses,task=task,supervised=c.burn*UPDATES,
                relative_strength=STRENGTH,learning_rate=PEAK)
    if penalty is not None:
        result.update(path=dict(rows=list(penalty.rows),strength=penalty.strength,auxiliary=aux,
                      windows=c.burn*UPDATES*c.batch*(c.length-7)))
    return result
