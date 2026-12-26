"""Run independent geodesic, photon, convergence and camera checks."""

from pathlib import Path
import argparse
import json
import math

import numpy as np
from scipy.integrate import solve_ivp
import torch

from lrt._vendor.bhsim import kerr as bl
from lrt.kerr.geometry import (advance,camera,circular_L,from_bl,from_pose,hamiltonian2,
                               inner,metric,radius,rhs,tetrad,to_pose)
from lrt.kerr.optics import isco,trace_cuda,transfer
from lrt.kerr.whirl import captures,whirl


def geometry():
    r=torch.linspace(8,18,32,dtype=torch.float64)
    a=torch.linspace(0,.97,32,dtype=torch.float64)
    z=r*0.
    l=circular_L(r,a)
    state,e=from_bl(a,r,z+math.pi/2,z,z,z,l)
    u=rhs(state,e,a)
    omega=torch.linalg.cross(state[:,1:4],u[:,1:4])[:,2]/(r**2+a**2)/u[:,0]
    result=dict(angular_rate_max=(omega-1/(r**1.5+a)).abs().max().item())
    for _ in range(400):
        state=advance(state,e,a,.25)
    result["circular_radius_max"]=(radius(state[:,1:4],a)-r).abs().max().item()
    state,e=from_bl(a,r,z+1+a,r,z-.24,l*.1,l*.94)
    q=state[:,1:4].clone().requires_grad_(True)
    p=state[:,4:].clone().requires_grad_(True)
    H=hamiltonian2(q,p,e,a)
    dq,dp=torch.autograd.grad(.5*H.sum(),[q,p])
    v=rhs(state,e,a)
    result.update(shell_max=(H.detach()+1).abs().max().item(),
        pose_max=(from_pose(to_pose(state,a),a,z)-state).abs().max().item(),
        hamiltonian_gradient_max=max((v[:,4:]+dq).abs().max().item(),(v[:,1:4]-dp).abs().max().item()))
    _,h,ell=metric(state[:,1:4],a)
    axes=tetrad(state,a)
    D=[-1,1,1,1]
    result["orthonormality_max"]=max((inner(x,y,h,ell)-(D[i] if i==j else 0)).abs().max().item()
                                      for i,x in enumerate(axes) for j,y in enumerate(axes))
    k=camera(state,a,z+.18,z-.21,14,8,pitch=z+.37)
    result["null_max"]=hamiltonian2(state[:,None,None,1:4],k[...,1:],k[...,0],
                                      a[:,None,None]).abs().max().item()
    if any(not math.isfinite(v) or v>(2.e-6 if k=="circular_radius_max" else 1.e-10)
           for k,v in result.items()):
        raise ArithmeticError(result)
    return result


def path():
    f,stats=whirl(1601)
    rh=f.horizon[0].item()
    def event(t,y):
        return float(radius(torch.from_numpy(y[1:4]),.75)-rh)
    def deriv(t,y):
        return rhs(torch.from_numpy(y)[None],f.E,f.a).numpy()[0]
    s=solve_ivp(deriv,(0,f.tau.max().item()),f.state[0,0].numpy(),method="DOP853",
                t_eval=f.tau[0].clip(0).numpy(),rtol=2e-13,atol=4e-15,events=event)
    if not s.success or len(s.y_events[0])!=1:
        raise ArithmeticError(s.message)
    cross=s.y_events[0][0]
    t=s.t_events[0][0]
    az=np.arctan2(s.y[2],s.y[1])
    through=np.unwrap(np.r_[az[s.t<t],np.arctan2(cross[2],cross[1])])
    turns=(through[-1]-through[0])/(2*np.pi)
    latitude=np.rad2deg(np.arcsin(cross[3]/rh))
    result=dict(steps=int(s.nfev),sample_count=s.t.size,
                state_max=float(abs(s.y.T-f.state[0].numpy()).max()),cross_tau=float(t),
                cross_time_error=float(abs(t-stats["cross_tau"])),latitude_deg=float(latitude),
                turns=float(turns),turn_error=float(abs(turns-stats["azimuth_turns"])),
                latitude_error_deg=float(abs(latitude-stats["cross_latitude"])),
                whirl={k:float(v) for k,v in stats.items() if isinstance(v,(float,int,np.number))})
    if (result["state_max"]>2e-5 or result["cross_time_error"]>2e-6 or
            result["latitude_error_deg"]>1e-3 or result["turn_error"]>1.e-5):
        raise ArithmeticError(result)
    return result


@torch.no_grad()
def independent(a,w=160,h=96):
    y,e,lz=bl.camera_rays(a,22,math.radians(74),w,h,63,"cuda",torch.float64)
    st,e=from_bl(a,*y[1:],lz,e)
    spin=e[:1]*0+a
    k=torch.cat((e[:,None],st[:,4:]),-1).view(1,h,w,4)
    ours=trace_cuda(st[:1],spin,k,isco(spin),17,.057,1000,70.).reshape(-1,8)
    # The batched BL reference is independent of the fused GPU kernel.
    other=bl.trace(a,tuple(v.cpu() for v in y),e.cpu(),lz.cpu(),direction=-1.,h_fac=.10,max_steps=560,
                   disk=(bl.r_isco(a),17),check_every=80,lz_snap=.001)
    ours=ours.cpu()
    reference=other["escaped"].float()+other["disk_hit"].float()*2.
    mask=~other["bad"]
    ok=ours[:,0]==reference
    disk=mask & (ours[:,0]==2)&(reference==2)
    delta=((ours[:,1]-other["hit_r"])/ours[:,1])[disk].abs()
    result=dict(spin=a,total=w*h,reference_flagged=int((~mask).sum()),matched=int(ok.sum()),
                matched_reliable=int((ok&mask).sum()),valid_reference=int(mask.sum()),
                unresolved=int((ours[:,0]<0).sum()),disk_rays=int(disk.sum()),
                disk_radius_rel_median=float(delta.median()),disk_radius_rel_p99=float(delta.quantile(.99)),
                endpoints=torch.bincount(ours[:,0].long().clamp_min(0)).tolist())
    # Resolve disagreements with a finer BL step and a double-precision
    # Cartesian RK4 trajectory. Keep the coarse mismatches in the report.
    if (~ok).any():
        subs=(~ok).nonzero().flatten()
        def location(index):
            return [int(index)//w,int(index)%w]
        indices=subs.tolist()
        check=bl.trace(a,tuple(u.cpu()[subs] for u in y),e.cpu()[subs],lz.cpu()[subs],
                       direction=-1.,h_fac=.02,max_steps=3000,disk=(bl.r_isco(a),17),
                       check_every=80,lz_snap=0.)
        tag=check["escaped"].float()+check["disk_hit"].float()*2.
        from lrt.kerr.optics import trace_torch
        test=trace_torch(st[:1].cpu(),spin.cpu(),k.view(1,-1,4).cpu()[:,subs],isco(spin).cpu(),
                         17,fac=.01,steps=6000,escape=70.)[0]
        result["disagreements"]=[
            dict(pixel_yx=location(idx),cuda=int(ours[idx,0]),bl=int(reference[idx]),
                 bl_fine=int(tag[j]),ks_fine=int(test[j,0]),ks_radius=float(test[j,1]),
                 bl_hit=float(other["hit_r"][idx]),bl_hit_fine=float(check["hit_r"][j]))
            for j,idx in enumerate(indices)]
    if not (ok[mask].float().mean()>.998 and delta.quantile(.99)<.003 and not result["unresolved"]):
        raise ArithmeticError(result)
    return result


@torch.no_grad()
def convergence():
    f,p=captures(1,864,413,True)
    i=torch.where(f.pose[0,:,0]<f.horizon[0])[0][0].item()
    sel=[0,371,i-1,i,i+16,863]
    st=f.state[0,sel].cuda()
    a=f.a.expand(len(sel)).cuda()
    roll=f.roll[0,sel].cuda()
    yaw=f.yaw[0,sel].cuda()
    pitch=p[0,sel].cuda()
    def evaluate(step):
        return transfer(st,a,roll,yaw,160,80,fov=91.,fac=step,pitch=pitch,feather=True)
    standard=evaluate(.071)
    fine=evaluate(.0355)
    extra=evaluate(.01775)
    rows=[]
    for j,frame in enumerate(sel):
        r=float(f.pose[0,frame,0])
        d=dict(frame=frame,r=r,inside=r<float(f.horizon[0]),rays=160*80)
        for key,trial in (("standard",standard),("half",fine)):
            tag=trial[j,...,0]
            ref=extra[j,...,0]
            common=(tag==2)&(ref==2)
            error=(trial[j,...,1]/extra[j,...,1]-1.).abs()[common]
            fail=((trial[j,...,::8]<0)|(extra[j,...,::8]<0)).sum().item()
            d[key]=dict(mismatches=int((tag!=ref).sum()),unresolved=int(fail),
                        max_disk_p99=float(error.quantile(.99)) if len(error) else None)
            if d[key]["mismatches"]>.01*d["rays"] or fail:
                raise ArithmeticError(d)
        rows.append(d)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu",action="store_true")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    torch.set_num_threads(4)
    result={"analytic":geometry(),"orbit":path()}
    print(json.dumps(result,indent=2),flush=True)
    if not args.cpu:
        result["gpu"]=torch.cuda.get_device_name()
        result["convergence"]=convergence()
        print(result["convergence"],flush=True)
        result["photons"]=[]
        for spin in (0.,.82):
            result["photons"].append(independent(spin))
            print(result["photons"][-1],flush=True)
    out=args.out or Path("results/kerr_check_cpu.json" if args.cpu else "results/kerr_check.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
