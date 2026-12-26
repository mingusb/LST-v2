"""Finite impulses propagated through all time-dependent model memory.

Input, memory and output use different units. Gains are ratios of component RMS
changes to the input RGB RMS change. Over-time ratios use the norm of the
state perturbation at the instant of injection as a denominator.
"""
import torch
from .sensors import PIXELS, POSE, SMALL

MODES=("one_level","different_view")
FIELDS=("memory","delayed","cache","rgb","pose")


def perturb_frames(x,seed=869):
    """The same two counterfactual exposures for every trained variant."""
    if x.ndim!=3 or x.size(1)!=1 or len(x)<2 or not (x[...,PIXELS]==1).all():
        raise ValueError("Need a batch of at least two observed single exposures")
    original=x[...,:PIXELS]
    sign=torch.randint(0,2,original.shape,generator=torch.Generator().manual_seed(seed))
    noisy=(original+(2*sign.to(original)-1)/255.).clamp(0,1)
    swapped=original.roll(1,0)
    changed=torch.cat((noisy,swapped),0)
    delta=(changed-original.repeat(2,1,1)).flatten(1).square().mean(-1).sqrt()
    if delta.min()<=0:
        raise ValueError("Empty frame perturbation")
    # First two copies provide a same-batch numerical noise check.
    frame=x.repeat(4,1,1)
    frame[2*len(x):,:,:PIXELS]=changed
    return frame,delta.view(2,len(x))


def state_components(state,prediction):
    kv=torch.cat([tensor.flatten(1) for layer in state.kv_caches for tensor in layer],-1)
    prev=state.z_prev_s
    if prev is None:
        raise ValueError("A delayed source is required for this comparison")
    delayed=prev.flatten(1)
    return (torch.cat((kv,delayed),-1),delayed,kv,
            prediction[...,SMALL:].flatten(1),prediction[...,:POSE].flatten(1))


@torch.no_grad()
def response(model,x,step=7,horizon=30):
    """Perturb only one observed exposure. All following inputs are shared."""
    if model.training or step<0 or x.size(1)<=step+horizon or horizon<1:
        raise ValueError("Expected eval mode and a long enough clean stream")
    changed,amplitude=perturb_frames(x[:,step:step+1])
    state=model.init_state(4*len(x),device=x.device)
    responses=[]
    duplicates=[]
    for t in range(step+horizon+1):
        frame=changed if t==step else x[:,t:t+1].repeat(4,1,1)
        y,state,_=model.step(frame,state)
        if t<step:
            continue
        per=[]
        check=[]
        for a in state_components(state,y):
            control,duplicate,small,large=a.chunk(4)
            diff=torch.stack((small,large))-control
            per.append(diff.square().mean(-1).sqrt())
            check.append((control-duplicate).abs().max())
        responses.append(torch.stack(per,-1))
        duplicates.append(torch.stack(check))
    noise=torch.stack(duplicates).amax()
    rms=torch.stack(responses,2)
    if not rms.isfinite().all() or noise>1.e-6 or (rms[:,:,0,0]<=0).any():
        raise ArithmeticError("Invalid response or duplicate stream disagreement")
    gain=rms/amplitude[:,:,None,None]
    ratio=rms[...,0]/rms[:,:,0:1,0]
    return dict(rms=rms,amplitude=amplitude,gain=gain,ratio=ratio,duplicate_max=noise)
