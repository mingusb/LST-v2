"""A relativistic flyby above the threshold for capture, without a burn."""
from dataclasses import asdict
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
import torch

from .flights import Flight
from .geometry import from_bl,tetrad,to_pose
from .ignition import integrate
from .whirl import Approach,momenta


RETRO=Approach(a=.82,energy=1.45,inclination=137.,latitude=11.,
               radius=33.,fraction_below=-.007,northbound=True,orientation=-.28)
PRO=Approach(a=.72,energy=1.34,inclination=28.,latitude=-9.,
             radius=36.,fraction_below=-.012,northbound=False,orientation=.19)


def scatter(config=RETRO):
    """Cross the outer radial turning point in the second-order Mino equations."""
    if config.energy<=1. or config.fraction_below>=0. or abs(config.a)>=1:
        raise ValueError("Require an unbound orbit above the critical angular momentum")
    a,E=config.a,config.energy
    rc,Lcrit,Lz,Q=momenta(config)
    horizon=1.+math.sqrt(1.-a*a)
    r0=config.radius
    mu=math.sin(math.radians(config.latitude))
    b=a*a*(E**2-1.)
    def radial(r):
        P=E*(r*r+a*a)-a*Lz
        B=r*r+(Lz-a*E)**2+Q
        D=r*r-2*r+a*a
        return P*P-D*B,P,B,D
    if not (horizon<rc<r0 and radial(rc)[0]<0.<radial(r0)[0]):
        raise ValueError("Expected an exterior turning point")
    rmin=brentq(lambda r:radial(r)[0],rc,r0)
    w=math.sqrt(Q+(b-Lz*Lz-Q)*mu**2-b*mu**4)
    u=w if config.northbound else -w
    y=[r0,-math.sqrt(radial(r0)[0]),mu,u,config.orientation,0.,0.]
    def ode(lam,v):
        r,s,mu,u,phi,t,tau=v
        _,P,B,D=radial(r)
        # Half of dR/dr has a finite nonzero value at periapsis.
        acc=2.*r*E*P-(r-1.)*B-r*D
        C=(P+s)/D
        sigma=r*r+a*a*mu*mu
        return (s,acc,u,(b-Lz*Lz-Q)*mu-2.*b*mu**3,
                Lz/(1.-mu*mu)+a*(C-E),E*sigma+2.*r*C,sigma)
    def periapsis(lam,v):
        return v[1]
    def outward(lam,v):
        return v[0]-r0
    outward.direction=periapsis.direction=1
    outward.terminal=True
    sol=solve_ivp(ode,(0.,9.),y,method="DOP853",rtol=8.e-14,atol=2.e-14,
                  dense_output=True,max_step=.0018,events=(periapsis,outward))
    if not sol.success or any(len(s)!=1 for s in sol.t_events):
        raise ArithmeticError("Failed to resolve both legs of the flyby")
    turn,end=[float(s[0]) for s in sol.t_events]
    if abs(sol.sol(turn)[0]-rmin)>1.e-6 or abs(2*turn-end)>1.e-6:
        raise ArithmeticError("Mismatch at radial turning point")
    def evaluate(lam):
        r,s,z,u,phi,T,tau=sol.sol(np.atleast_1d(lam))
        _,_,_,den=radial(r)
        arr=lambda x:torch.as_tensor(x,dtype=torch.float64)
        sin=np.sqrt(1.-z*z)
        th=np.arccos(z)
        state,_=from_bl(arr(a),arr(r),arr(th),arr(phi),arr(s/den),arr(-u/sin),
                        arr(np.full_like(s,Lz)),arr(np.full_like(s,E)))
        state[:,0]=arr(T)
        return state,arr(tau)
    stats=dict(origin="unbound Kerr scattering orbit",approach=asdict(config),
         spin=a,E=E,r_plus=horizon,Lz=Lz,Q=Q,Lcrit=Lcrit,critical_radius=rc,periapsis=rmin,
         turn_mino=turn,periapsis_tau=float(sol.sol(turn)[-1]),speed_at_infinity=math.sqrt(1.-E**-2),
         first_frame_inside=None,turn_error=abs(float(sol.sol(turn)[0])-rmin))
    return evaluate,stats,end


def target_ray(state,a):
    """Aim at the backward extension of an outward light ray with Lz=pθ=0."""
    q=state[...,1:4]
    r=to_pose(state,a)[...,0]
    th=torch.acos(q[...,2]/r)
    phi=torch.atan2(q[...,1],q[...,0])-torch.atan(a/r)
    den=r.square()-2*r+a*a
    pr=((r.square()+a*a).square()-den*(a*th.sin()).square()).sqrt()/den
    z=torch.zeros_like(r)
    photon,_=from_bl(a,r,th,phi,pr,z,z,torch.ones_like(r))
    _,f,n,e=tetrad(state,a)
    def look(v):
        return v[...,0]-(photon[...,4:]*v[...,1:]).sum(-1)
    x,y,z=map(look,(f,n,e))
    return torch.atan2(z,x),torch.atan2(y,torch.hypot(x,z))


def flyby(frames=384,config=RETRO,track=1.,roll=-.13,verify=True,sweep=0.):
    if frames<24 or not 0.<=track<=1. or not 0.<=sweep<=1.:
        raise ValueError("Expected a smooth passage and bounded gimbal blend")
    evaluate,stats,end=scatter(config)
    pos=np.linspace(0.,end,4097)
    state,_=evaluate(pos)
    spin=state.new_tensor([config.a])
    energy=state.new_tensor([config.energy])
    p=to_pose(state,spin).numpy()
    az=np.unwrap(p[:,2])
    yaw,pitch=target_ray(state,spin)
    movement=(.85*np.abs(np.diff(az))+1.1*np.abs(np.diff(np.log(p[:,0])))+
              np.abs(np.diff(np.unwrap(yaw.numpy())))+np.abs(np.diff(pitch.numpy()))+
              np.abs(np.diff(p[:,1])))
    cum=np.r_[0.,np.cumsum(gaussian_filter1d(movement,32))]
    pace=.15*pos/end+.85*cum/cum[-1]
    lam=PchipInterpolator(pace,pos)(np.linspace(0.,1.,frames))
    q,tau=evaluate(lam)
    yaw,pitch=target_ray(q,spin)
    lat=to_pose(q,spin)[:,1]
    phase=torch.linspace(0.,1.,frames,dtype=q.dtype)
    yaw=torch.from_numpy(np.unwrap(yaw.numpy()))*track+.045*torch.sin(phase*2*math.pi)
    pitch=pitch*track
    tilt=roll+.25*lat+.135*torch.sin(phase*math.pi*2.65)
    flight=Flight(q[None],tau[None],spin,energy,tilt[None],yaw[None],torch.tensor([False]))
    if sweep:
        # A smooth gimbal pan toward the local direction of movement and
        # back. It changes only the camera axes, never the integrated state.
        from .whirl import heading
        side,tilt_forward=heading(flight)
        side=torch.from_numpy(np.unwrap(side.numpy()))
        blend=sweep*torch.sin(math.pi*phase).square()
        flight.yaw=torch.lerp(flight.yaw,side[None],blend[None])
        pitch=torch.lerp(pitch,tilt_forward,blend)
        stats["forward_pan"]=sweep
    stats.update(flight.check())
    stats.update(orientation="outgoing zero-angular-momentum photon",track=track,roll=roll,
             closest_frame=int(np.argmin(abs(lam-stats["turn_mino"]))),
             azimuth_turns=float((az[-1]-az[0])/(2.*math.pi)),time="nonuniform proper time")
    if stats["max_mass_shell_error"]>1.e-6 or stats["max_Lz_drift"]>1.e-8:
        raise ArithmeticError("Conservation check failed")
    if verify:
        # Independent Cartesian Hamiltonian evolution in proper time.
        car=integrate(q[0],energy[0],spin[0],float(tau[-1]))
        diff=torch.from_numpy(car.sol(tau.numpy()).T)-q
        stats["hamiltonian_error"]=float(diff.abs().max())
        if stats["hamiltonian_error"]>2.e-4:
            raise ArithmeticError(f"Independent solver mismatch {stats['hamiltonian_error']}")
    return flight,pitch[None],stats
