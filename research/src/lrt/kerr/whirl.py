"""A high-energy, high-inclination zoom-whirl capture with no engine burns.

Use the separated Kerr equations in Mino time. This provides a physically
independent integration path to check the Cartesian Hamiltonian solver.
See docs/physics.md for the constants and the orbit selection procedure.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import root
import torch

from .flights import Flight
from .geometry import metric, rhs, to_pose


@dataclass(frozen=True)
class Approach:
    a: float = .75
    energy: float = 1.50
    inclination: float = 77.
    latitude: float = 7.
    radius: float = 35.
    fraction_below: float = 10**(-5.86330966)
    northbound: bool = False
    orientation: float = -.02


def momenta(config):
    a,E=config.a,config.energy
    c=math.cos(math.radians(config.inclination))
    def double_root(pair):
        r,L = pair
        P=E*(r*r+a*a)-a*c*L
        D=r*r-2*r+a*a
        B=r*r+L**2-2*a*E*c*L+a*a*E*E
        return P*P-D*B,4*r*E*P-(2*r-2)*B-2*r*D
    result=root(double_root,[3.,5*E],tol=1e-12)
    if not result.success and np.linalg.norm(result.fun)>1e-10:
        raise ValueError("No marginal orbit at this inclination")
    rc,critical=result.x
    L=critical*(1-config.fraction_below)
    return rc,critical,L*c,L**2*(1-c**2)


def solve(config=Approach(), tol=2.e-12):
    a,E=config.a,config.energy
    rc,Lcrit,Lz,Q=momenta(config)
    rh=1+math.sqrt(1-a*a)
    mu0=math.sin(math.radians(config.latitude))
    b=a*a*(E*E-1)
    w=math.sqrt(Q-(Lz*Lz+Q-b)*mu0**2-b*mu0**4)
    initial=[config.radius,mu0,w if config.northbound else -w,config.orientation,0.,0.]
    def radial(r):
        delta=r*r-2*r+a*a
        P=E*(r*r+a*a)-a*Lz
        B=r*r+(Lz-a*E)**2+Q
        sq=np.sqrt(P*P-delta*B)
        # Rationalized (P-sqrt(R))/Delta has no coordinate pole at r+.
        return sq, B/(P+sq)
    def ode(lam, values):
        r,mu,u,phi,T,tau=values
        sq,C=radial(r)
        sigma=r*r+a*a*mu*mu
        return (-sq,u,(b-Lz*Lz-Q)*mu-2*b*mu**3,
                Lz/(1-mu*mu)+a*(C-E),E*sigma+2*r*C,sigma)
    def horizon(lam, values):
        return values[0]-rh
    def finish(lam, values):
        return values[0]-.765*rh
    finish.terminal=True
    sol=solve_ivp(ode,(0,12),initial,events=(horizon,finish),dense_output=True,
                  method="DOP853",rtol=tol,atol=tol*.12,max_step=.007)
    if not sol.success or any(len(events)!=1 for events in sol.t_events):
        raise RuntimeError(sol.message)
    cross,end=(float(events[0]) for events in sol.t_events)

    def evaluate(lam):
        r,mu,u,phi,T,tau=sol.sol(np.atleast_1d(lam))
        _,C=radial(r)
        s=np.sqrt(1-mu*mu)
        d=r*r+a*a
        sigma=r*r+a*a*mu*mu
        az=phi+np.arctan(a/r)
        cp,sp=np.cos(az),np.sin(az)
        R=np.sqrt(d)*s
        pdr=C-E+a*Lz/d
        pth=-u/s
        pR=np.sqrt(d)*(r*s*pdr+mu*pth)/sigma
        pz=(d*mu*pdr-r*s*pth)/sigma
        state=np.stack((T,R*cp,R*sp,r*mu,pR*cp-Lz*sp/R,pR*sp+Lz*cp/R,pz),axis=-1)
        return torch.from_numpy(state), torch.from_numpy(tau)
    r,mu,_,phi,T,tau=sol.sol(cross)
    specific, _=evaluate(np.array([0.,cross]))
    _,h,_=metric(specific[:,1:4],a)
    gamma=rhs(specific,torch.full_like(h,E),a)[:,0]/(1+2*h).sqrt()
    speeds=(1-1/gamma.square()).sqrt().tolist()
    stats=dict(r_plus=r,rc=rc,Lcrit=Lcrit,Lz=Lz,Q=Q,spin=a,E=E,cross_mino=cross,
               cross_T=T,cross_tau=tau,cross_latitude=float(np.degrees(np.arcsin(mu))),
               azimuth_turns=(phi+np.arctan(a/r)-config.orientation-math.atan(a/config.radius))/(2*math.pi),
               speed_at_infinity=math.sqrt(1-1/E**2),speed_start_local=speeds[0],
               speed_cross_local=speeds[1],speed_frame="normal to Kerr-Schild time slices")
    return evaluate,stats,end


def whirl(frames, config=Approach(), view="track", smooth_time=True):
    """Retiming changes only the sampling of the single geodesic."""
    evaluate,stats,end=solve(config)
    dense=np.linspace(0,end,8193)
    track,tau=evaluate(dense)
    p=to_pose(track,config.a).numpy()
    az=np.unwrap(p[:,2])
    # Slow the launch, turns near the poles and plunge relative to Mino time.
    radial=np.log(config.radius/p[:,0])
    f=.39*dense/end+.28*radial/radial[-1]+.17*(az-az[0])/(az[-1]-az[0])
    f+=.16*np.clip((dense-(stats["cross_mino"]-.12))/(end-stats["cross_mino"]+.12),0,1)**2
    if smooth_time:
        # Allocate extra exposures during fast passages over the poles and
        # rapid changes of the aberrated velocity direction. No image warps.
        from .geometry import tetrad
        from scipy.ndimage import gaussian_filter1d
        _,forward,north,east=tetrad(track,config.a)
        cone=torch.nn.functional.normalize(torch.stack((forward[:,0],north[:,0],east[:,0]),-1),dim=-1)
        arc=torch.linalg.vector_norm(cone.diff(dim=0),dim=-1).numpy()
        s=np.cumsum(gaussian_filter1d(.7*arc + .3*np.abs(np.diff(p[:,1])),sigma=55))
        f=.73*f+.27*np.r_[0.,s/s[-1]]
    lam=PchipInterpolator(f,dense)(np.linspace(0,1,frames))
    state,tau=evaluate(lam)
    a=torch.tensor([config.a],dtype=state.dtype)
    E=torch.tensor([config.energy],dtype=state.dtype)
    pose=to_pose(state,a)
    r,lat,az,pr,pn,pe=pose.unbind(-1)
    if view=="track":
        yaw=pe.atan()+.12
        roll=.11*lat
    elif view=="out":
        yaw=pe.atan()+1.13
        roll=.11*lat
    else:
        raise ValueError(view)
    result=Flight(state[None],tau[None],a,E,roll[None],yaw[None],torch.tensor([True]))
    stats.update(result.check())
    stats["first_frame_inside"]=int(np.searchsorted(lam,stats["cross_mino"]))
    return result, stats


def heading(flight):
    """Flight direction in the rest tetrad of the probe.

    A normal observer at fixed Kerr-Schild time has covector (-alpha,0,0,0).
    Its spatial components in the probe frame are thus -alpha * axis^T.
    Looking opposite this flow points toward the relativistic forward cone.
    """
    from .geometry import tetrad
    u, f, n, e = tetrad(flight.state[0], flight.a)
    x,y,z=(axis[..., 0] for axis in (f,n,e))
    return torch.atan2(z,x),torch.atan2(y,torch.hypot(x,z))


def captures(n, frames, seed, director=False):
    """Movie bank of inclined unbound captures with varied attitudes and spin."""
    rng=np.random.default_rng(seed)
    fields=[]
    pitches=[]
    for i in range(n):
        if director:
            cfg=Approach()
        else:
            cfg=Approach(a=rng.uniform(.56,.835),energy=rng.uniform(1.32,1.65),
                         inclination=rng.uniform(59.,79.),latitude=rng.uniform(4.,12.),
                         radius=rng.uniform(24.,38.),fraction_below=10**rng.uniform(-6.55,-3.3),
                         northbound=bool(rng.uniform()<.38),orientation=rng.uniform(-math.pi,math.pi))
        scene,stats=whirl(frames,cfg)
        yaw,pitch=heading(scene)
        scene.yaw=yaw[None]
        fields.append(scene)
        pitches.append(pitch)
    return Flight(**{key:torch.cat([getattr(x,key) for x in fields])
                     for key in vars(fields[0])}), torch.stack(pitches)
