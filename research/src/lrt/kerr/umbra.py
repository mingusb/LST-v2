"""Schwarzschild control flight and an independent angular reference.

The circular capture cone is computed analytically, independently of the null
integration and neural forecasts. The disk can obscure part of its boundary.
"""
import math
import numpy as np
import torch
from .geometry import from_bl,metric,rhs
from .flights import Flight,_smooth
from .ignition import integrate


def angle(r,released):
    """Angular radius of the critical cone in the radially falling rest frame.

    b=3 sqrt(3) M. The signed radial factor is (1-3/r) sqrt(1+6/r).
    Use a rationalized expression on the inner branch, finite through r=2.
    Angular diameter, apparent shadow and event horizon are different objects.
    """
    if released<=3 or (r<=0).any() or (r>released+1.e-7).any():
        raise ValueError("Inward fall from rest outside the photon sphere required")
    e=math.sqrt(1.-2./released)
    v=(2./r-2./released).clamp_min(0.).sqrt()
    mu=(1.-3./r)*(1.+6./r).sqrt()
    b=math.sqrt(27.)/r
    return torch.where(r>=3.,torch.atan2(b*(1.-2./r),e*mu+v),
                       torch.atan2(b*(v-e*mu),e**2*b.square()-1.))


def radial(n=360,release=29.,lat=.127,az=-.025,inside=1.55,roll=-.126):
    """Free fall from rest. Hold the view centered until the final pan."""
    if n<8 or not 1.<inside<2. or release<=12.:
        raise ValueError("Invalid recording interval")
    scalar=lambda x:torch.tensor(x,dtype=torch.float64)
    a=scalar(0.)
    start,e=from_bl(a,scalar(release),scalar(math.pi/2.-lat),scalar(az),a,a,a)
    sigma=lambda r:math.sqrt(2.)*math.acosh(math.sqrt(release/r))
    end=sigma(inside)
    sol=integrate(torch.cat((start,a[None])),e,a,end,sigma=True)
    p=torch.linspace(0.,1.,n,dtype=a.dtype)
    s=(.65*p+.35*p**3)*end
    measure=torch.from_numpy(sol.sol(s.numpy()).T)
    state=measure[:,:7]
    tau=measure[:,7]
    r=state[:,1:4].norm(dim=-1)
    # The reference solution from rest has r = r0 cos²(chi/2).
    radius=release/torch.cosh(s/math.sqrt(2.)).square()
    chi=2.*torch.acos((radius/release).clamp(0.,1.).sqrt())
    time=math.sqrt(release**3/8.)*(chi+chi.sin())
    rad_error=float((r-radius).abs().max())
    time_error=float((tau-time).abs().max())
    if rad_error>1.e-6 or time_error>1.e-6:
        raise ArithmeticError("Radial trajectory failed the closed-form check")
    pan=_smooth(torch.log(9./r)/math.log(9./inside))
    yaw=1.32*pan
    roll=roll+.16*(p*4.1).sin()-.29*pan
    flight=Flight(state[None],tau[None],a[None],e[None],roll[None],yaw[None],torch.tensor([True]))
    stats=flight.check()
    event=torch.from_numpy(sol.sol(sigma(2.)))
    _,h,_=metric(event[1:4],a)
    gamma=rhs(event[:7],e,a)[0]/(1.+2.*h).sqrt()
    stats.update(spin=0.,r_plus=2.,release=release,first_frame_inside=int((r<2.).nonzero()[0,0]),
           heading_change=int((yaw>0.).nonzero()[0,0]),cross_tau=float(event[7]),
           speed_cross_local=float((1.-1./gamma.square()).sqrt()),cross_latitude=math.degrees(lat),
           cross_half_angle=math.degrees(float(angle(scalar(2.),release))),
           time_error=time_error,radius_error=rad_error,origin="radial Schwarzschild geodesic",
           speed_frame="normal to Kerr-Schild time slices",time="nonuniform proper time")
    return flight,stats


def pixels(r,release,width,fov):
    """Valid for the inward-pointing pinhole camera before panning."""
    return width*angle(r,release).tan()/(2.*math.tan(math.radians(fov)*.5))


@torch.no_grad()
def vacuum_check(flight,report,width=1024,fov=72.,step=.042,device="cuda"):
    """Independent disk-free test with the same ray integrator used by the films."""
    from .optics import trace_cuda
    from .geometry import camera
    height=width//2
    cx,cy=width/2.,height/2.
    x=(torch.arange(width,device=device)+.5)-cx
    y=(torch.arange(height,device=device)+.5)-cy
    distance=(x[None,:].square()+y[:,None].square()).sqrt()
    # Also sample a wide, explicitly re-centered camera immediately inside
    # and outside r+ to test the analytic continuation across the horizon.
    first=report["first_frame_inside"]
    end=report["heading_change"]
    times=[(int(i),fov) for i in np.linspace(0,end-1,9)]
    times.extend((i,146.) for i in (first-1,first,len(flight.state[0])-1))
    rows=[]
    for j,aperture in times:
        a=flight.a.to(device)
        state=flight.state[:,j].to(device)
        ray=camera(state,a,flight.roll[:,j].to(device),a,width,height,fov=aperture)
        expected=float(pixels(flight.pose[0,j,0],report["release"],width,aperture))
        path=trace_cuda(state,a,ray,a+200.,16.,fac=step,steps=3200)
        tag=path[0,:,:,0]
        if not ((tag==0)|(tag==1)).all():
            raise ArithmeticError("Unresolved ray or an unintended disk interception")
        delta=distance-expected
        wrong=(delta<0.)!=(tag==0)
        rows.append(dict(index=j,r=float(flight.pose[0,j,0]),fov=aperture,expected_px=expected,
             disagreements=int(wrong.sum()),largest_disagreement_px=float((wrong*delta.abs()).max()),
             rays=width*height,near=float(distance[tag==1].min()),far=float(distance[tag==0].max())))
    return dict(step=step,width=width,frames=rows,rays=sum(q["rays"] for q in rows),
                errors=sum(q["disagreements"] for q in rows),
                max_discrepancy_px=max(q["largest_disagreement_px"] for q in rows))
