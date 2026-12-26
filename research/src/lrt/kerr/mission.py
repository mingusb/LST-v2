"""One irreversible control action driven by a sequence of causal estimates.

The burn target is a Cartesian longitude in the reference coordinates.
A simulated onboard trigger receives only model outputs, a command and
its arming time. The simulator applies the same local impulse to whichever
observer event the trigger reaches. All quantities are in G=c=M=1 units.
"""

import math
import torch
from torch.nn import functional as F

from .flights import _step
from .geometry import (dot,energy,hamiltonian2,metric,radius,rhs,scale,tetrad,to_pose)
from .sensors import KEY,PIXELS,STARS,angle_delta


def trigger(bearing,command,armed=5,lead=.14,late=.32):
    """Emit the first admissible next-frame index, or the last at timeout.

    This is a causal stopping time. Choosing a minimum over the entire
    trajectory would incorrectly use observations after the burn.
    """
    if not 1<=armed<=bearing.size(1):
        raise ValueError("Arming time is outside the flight")
    angle=angle_delta(bearing,command[:,None])
    candidates=(angle>=-lead)&(angle<late)
    candidates[:,:armed-1]=False
    accepted=candidates.any(1)
    idx=candidates.int().argmax(1)+1
    return torch.where(accepted,idx,bearing.size(1)),~accepted


def tracker_and_gyro(x):
    """A strong non-neural baseline using the same synthetic instruments.

    A nearest cosine match resolves each survey reading. Between fixes the
    odometer is integrated directly, including its unknown bias. The next
    increment is extrapolated from the latest three measurements.
    """
    aux=x[...,PIXELS:]
    if not (aux[...,2]==1).all() or not (aux[:,0,3]==1).all():
        raise ValueError("Requires navigation mode and a starting tracker fix")
    key=aux[...,5:5+KEY]
    book=aux[...,5+KEY:].unflatten(-1,(STARS,KEY+2))
    scores=F.cosine_similarity(key.unsqueeze(-2),book[...,:KEY],dim=-1)
    take=scores.argmax(-1,keepdim=True)
    unit=book[...,KEY:].gather(-2,take[...,None].expand(-1,-1,1,2)).squeeze(-2)
    fix=torch.atan2(unit[...,1],unit[...,0])+aux[...,4]
    omega=aux[...,1]*.25
    angle=fix[:,0]
    result=[]
    for i in range(x.size(1)):
        angle=torch.where(aux[:,i,3]>.5,fix[:,i],angle+omega[:,i])
        speed=omega[:,max(0,i-2):i+1].mean(1)
        result.append(angle+speed)
    return torch.stack(result,1)


def impulse(state,a,inward=.26,retrograde=.155):
    """Local Lorentz boost in the observer tetrad, independent of true pose.

    The forward basis axis points inward, the east axis points prograde.
    A single ideal, instantaneous velocity change is applied in that frame.
    This is a large, idealized impulse without a propellant budget.
    """
    v2=inward**2+retrograde**2
    if not 0<v2<1:
        raise ValueError("Require a subluminal nonzero burn")
    u,front,_,east=tetrad(state,a)
    boosted=(u+inward*front-retrograde*east)/math.sqrt(1-v2)
    q=state[...,1:4]
    _,h,ell=metric(q,a)
    k=boosted[...,0]+dot(ell,boosted[...,1:])
    p=boosted[...,1:]+scale(2*h*k,ell)
    y=torch.cat((state[...,:4],p),-1)
    return y,energy(q,p,a)


@torch.no_grad()
def deorbit(state,a, *, step=.018,limit=8.,inward=.26,retrograde=.155):
    """Propagate the impulse to the outer horizon. Return the first crossing.

    This function alone sees the realized state at the burn. The trigger
    cannot consult it. Bisection localizes each event in the final RK step.
    """
    y,e=impulse(state,a,inward,retrograde)
    if y.dtype!=torch.float64:
        raise ValueError("Evaluate burn trajectories in double precision")
    s=torch.cat((y,torch.zeros_like(y[:,:1])),-1)
    rh=1+(1-a.square()).sqrt()
    active=radius(s[:,1:4],a)>rh
    if not active.all():
        raise ValueError("The burn must occur outside the horizon")
    left=s.clone()
    steps=torch.full_like(e,step)
    for _ in range(math.ceil(limit/step)):
        right=_step(s,e,a,steps*active)
        crossing=active&(radius(right[:,1:4],a)<=rh)
        left=torch.where(crossing[:,None],s,left)
        s=right
        active=active&~crossing
        if not active.any():
            break
    low=torch.zeros_like(e)
    high=steps.clone()
    left=torch.where(active[:,None],s,left)
    for _ in range(28):
        mid=(low+high)*.5
        test=_step(left,e,a,mid)
        outside=radius(test[:,1:4],a)>rh
        low=torch.where(outside,mid,low)
        high=torch.where(outside,high,mid)
    final=torch.where(active[:,None],s,_step(left,e,a,high))
    err=(hamiltonian2(final[:,1:4],final[:,4:7],e,a)+1).abs()
    if not torch.isfinite(final).all():
        raise ArithmeticError("Invalid post-burn trajectory")
    return dict(captured=~active,final=final[:,:7],proper_time=final[:,7],energy=e,
                post_burn=y,final_pose=to_pose(final[:,:7],a),shell_error=err,
                radius_residual=radius(final[:,1:4],a)-rh)


def evaluate_trigger(predicted,command,bank,armed=5):
    """Impose the stopping rule before any simulator labels are accessed."""
    when,timeout=trigger(predicted,command,armed=armed)
    i=torch.arange(len(when),device=when.device)
    launch=bank["state"][i,when]
    realized=bank["pose"][i,when,2]
    error=angle_delta(realized,command).abs().rad2deg()
    return dict(when=when,timeout=timeout,launch=launch,realized=realized,error_deg=error,
                expected=predicted[i,when-1],command=command)
