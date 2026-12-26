"""Reconstruct the first controlled test orbit in continuous proper time.

The trigger is a sparse, instrumented navigation experiment. The later
high-resolution sequence re-exposes that actual trajectory on a faster camera.
Its independent RGB-only predictions never choose the impulse.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
import torch

from .flights import Flight, _clock, _smooth
from .geometry import hamiltonian2, metric, radius, rhs, to_pose
from .mission import impulse


def integrate(y,energy,a,end,*,sigma=False,events=()):
    f=_clock if sigma else rhs
    def equation(t,s):
        return f(torch.as_tensor(s),energy,a).numpy()
    solution=solve_ivp(equation,(0.,float(end)),y.numpy(),method="DOP853",
                        rtol=8.e-12,atol=2.e-13,dense_output=True,events=events)
    if not solution.success:
        raise ArithmeticError(solution.message)
    return solution


def check_arc(state,e,a):
    q,p=state[:,1:4],state[:,4:]
    shell=(hamiltonian2(q,p,e,a)+1).abs()
    l=torch.linalg.cross(q,p)[:,2]
    return dict(max_mass_shell_error=float(shell.max()),max_Lz_drift=float((l-l[0]).abs().max()))


def reconstruct(b,i,k,pre=240,post=288):
    """Dense, piecewise geodesic sampling. The impulse is at frame pre."""
    if pre<2 or post<4 or not 1<=k<b["state"].shape[1] or b["plunge"][i]:
        raise ValueError("Need a non-plunging flight, an admissible trigger and two camera segments")
    a=b["a"][i]
    e0=b["E"][i]
    launch=b["state"][i,k]
    start=b["state"][i,0]
    time0=b["tau"][i,:k+1]
    tau=float(time0[-1])
    horizon=1+float((1-a.square()).sqrt())
    before=integrate(start,e0,a,tau)
    dense=torch.from_numpy(before.sol(time0.numpy()).T)
    deviation=float((dense-b["state"][i,:k+1]).abs().max())
    if deviation>1.e-4:
        raise ArithmeticError(f"Sparse orbit and independent integration disagree by {deviation}")
    # Preserve the exact scored impulse and expose the pre-maneuver orbit
    # at its original angular cadence, subdividing each interval uniformly.
    old=np.arange(k+1)
    new=np.arange(pre)*k/pre
    interp=lambda a:PchipInterpolator(old,np.asarray(a))(new)
    t0=torch.from_numpy(interp(time0))
    s0=torch.from_numpy(before.sol(t0.numpy()).T)
    boosted,e1=impulse(launch,a)
    def cross(u,s):
        return float(radius(torch.as_tensor(s[1:4]),a))-horizon
    def end(u,s):
        return cross(u,s)+.24
    cross.direction=end.direction=-1
    end.terminal=True
    initial=torch.cat([boosted,launch.new_tensor([0.])])
    after=integrate(initial,e1,a,9.,sigma=True,events=(cross,end))
    if any(len(events)!=1 for events in after.t_events):
        raise ValueError("Reconstruction failed to cross or terminate")
    crossing=torch.from_numpy(after.y_events[0][0])
    sigma=float(after.t_events[1][0])
    points=torch.from_numpy(after.sol(np.linspace(0.,sigma,post)).T)
    s1=points[:,:7]
    t1=points[:,7]+tau
    pose=to_pose(s1,a)
    pan=_smooth(torch.log(12/pose[:,0])/math.log(12/1.45))
    blend=_smooth(torch.arange(post,dtype=a.dtype)/min(30.,post*.24))
    yaw0=torch.from_numpy(interp(b["yaw"][i,:k+1]))
    roll0=torch.from_numpy(interp(b["roll"][i,:k+1]))
    yaw1=torch.lerp(b["yaw"][i,k],pose[:,5].clamp_max(.36)+.02+1.43*pan,blend)
    roll1=b["roll"][i,k]-.17*torch.sin(torch.linspace(0.,3.,post,dtype=a.dtype))-.26*pan
    join=lambda x,y:torch.cat([x,y],0)[None]
    flight=Flight(join(s0,s1),join(t0,t1),a[None],join(e0.expand(pre),e1.expand(post)),
                  join(roll0,roll1),join(yaw0,yaw1),torch.ones(1,dtype=torch.bool))
    inside=flight.pose[0,:,0]<horizon
    if (not (flight.tau.diff(dim=1)>0).all() or not (flight.state[:,:,0].diff(dim=1)>0).all()
           or inside[pre] or not inside[-1] or (inside[:-1]&~inside[1:]).any()):
        raise ArithmeticError("Improper event ordering")
    first=int(inside.int().argmax())
    az=np.unwrap(flight.pose[0,:first,2].numpy())
    at=to_pose(crossing[:7],a)
    total=float(np.unwrap(np.append(az,float(at[2])))[-1]-az[0])
    _,h,_=metric(crossing[1:4],a)
    gamma=rhs(crossing[:7],e1,a)[0]/(1+2*h).sqrt()
    qa,qb=check_arc(s0,e0,a),check_arc(s1,e1,a)
    if max(max(qa.values()),max(qb.values()))>1.e-6:
        raise ArithmeticError("Conservation failure on a free-flight segment")
    info=dict(impulse_frame=pre,sparse_trigger=k,flight=i,spin=float(a),r_plus=horizon,
        cross_latitude=math.degrees(float(at[1])),first_frame_inside=first,
        cross_tau=float(crossing[7])+tau,crossing_after_impulse=float(crossing[7]),
        impulse_tau=tau,azimuth_turns=total/(2*math.pi),speed_cross_local=float((1-gamma**-2).sqrt()),
        speed_frame="normal to Kerr-Schild time slices",before=qa,after=qb,
        max_sparse_error=deviation,energy_before=float(e0),energy_after=float(e1),
        inward=.26,retrograde=.155)
    return flight,info,crossing
