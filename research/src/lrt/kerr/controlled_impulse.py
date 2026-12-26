"""Finite input disturbances with closed control and live memory."""
import torch

from .arrival import settlement
from .governor import signals
from .perturb import perturb_frames,state_components
from .sensors import POSE,SMALL
from .pose_history import read_pose


FIELDS=("memory","trunk","delayed","cache","history","rgb","pose","thumbnail","action")


def components(policy,state,y,info,law):
    trunk,delayed,cache,rgb,pose=state_components(state.trunk,y)
    prior=state.history[:,:-1].flatten(1)
    thumbnail=y[...,POSE:SMALL].flatten(1)
    # Report a common inclusive memory for every policy, together with
    # trunk alone. Do not count the latest delayed state twice. The older
    # six vectors feed the rolling constraints only on controllers using them.
    memory=[trunk,prior]
    if law.arrival:
        memory.append(thumbnail)
    visual=info["h_bu"]-info["original_drive"]
    addition=info["h_dest"]-policy.gate(info["h_bu"],state.history[:,-2:-1])[0]
    command=torch.cat((visual,addition),-1).flatten(1)
    return torch.cat(memory,-1),trunk,delayed,cache,prior,rgb,pose,thumbnail,command


@torch.no_grad()
def response(policy,x,law,step=7,horizon=30):
    """Use four copies, changing camera pixels at the injection frame only."""
    if policy.model.training or step<7 or x.size(1)<=step+horizon or horizon<1:
        raise ValueError("Expected a complete post-warm-up impulse and suffix")
    changed,amplitude=perturb_frames(x[:,step:step+1])
    state=policy.initial(4*len(x))
    deltas=[]
    noise=[]
    activity=[]
    previous=None
    for t in range(step+horizon+1):
        packet=changed if t==step else x[:,t:t+1].repeat(4,1,1)
        arrival=None
        if t and law.arrival:
            arrival=settlement(policy.model,packet,state.trunk.z_prev_s,previous,law.arrival,observed=True)
        y,nxt,info=policy.step(packet,state,False,arrival=arrival)
        y=read_pose(policy,y,state,info,t)
        previous=y
        if t>=step:
            per=[]
            for component in components(policy,nxt,y,info,law):
                control,duplicate,small,large=component.chunk(4)
                diff=torch.stack((small,large))-control
                per.append(diff.square().mean(-1).sqrt())
                noise.append((control-duplicate).abs().amax())
            deltas.append(torch.stack(per,-1))
            values=signals(state.history,info["h_src"][:,0],info["h_bu"][:,0],
                           info["h_dest"][:,0],info["h_in"][:,0])
            activity.append(torch.stack(values.chunk(4)))
        state=nxt
    floor=torch.stack(noise).max()
    rms=torch.stack(deltas,2)
    trace=torch.stack(activity,2)
    if not (rms.isfinite().all() and trace.isfinite().all()) or floor>1.e-6 or (rms[:,:,0,:2]<=0.).any():
        raise ArithmeticError("Invalid controlled perturbation or mismatched duplicate")
    return dict(rms=rms,amplitude=amplitude,gain=rms/amplitude[:,:,None,None],
             ratio=rms[...,0]/rms[:,:,0:1,0],trunk_ratio=rms[...,1]/rms[:,:,0:1,1],
             duplicate_max=floor,driven=trace)
