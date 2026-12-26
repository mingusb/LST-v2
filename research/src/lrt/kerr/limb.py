"""Causal shape constraint for the neural transport field.

The detector measures an arc on a dark-to-light boundary in an exposure.
It sees no simulated coordinates and never paints a circle into the output.
It can decline a fit, e.g. when the camera points away from the shadow.
"""

from dataclasses import asdict,dataclass
import numpy as np


@dataclass(frozen=True)
class Arc:
    # Pixel centers in 64 by 32 detector units, origin at upper left.
    x: float
    y: float
    r: float
    coverage: float
    residual: float
    points: int

    def dict(self):
        return asdict(self)


def _resize(rgb):
    """Use an averaged grid with width in [384,768)."""
    h,w=rgb.shape[:2]
    if w<192 or 2*h!=w or rgb.dtype!=np.uint8:
        raise ValueError("Require a 2:1 camera, at least 192 pixels wide, RGB uint8")
    factor=max(1,w//384)
    while h%factor:
        factor-=1
    v=rgb[:,:,1].astype(np.float32)*.68+rgb[:,:,0]*np.float32(.24)+rgb[:,:,2]*np.float32(.08)
    if factor>1:
        v=v.reshape(h//factor,factor,w//factor,factor).mean((1,3))
    return v*(1./255.)


def _points(luma):
    """Measure oriented thresholds with a flat, dark side behind them."""
    h,w=luma.shape
    px=64./w
    parts=[]
    for k,v in enumerate((luma,luma.T)):
        for sign in (1,-1):
            u=v[:,::sign]
            lo,hi=u[:,:-1],u[:,1:]
            threshold=.236
            y,x=np.where((lo<threshold)&(hi>=threshold)&(hi-lo>.032))
            ok=(x>=5)&(x<u.shape[1]-2)&(y>=1)&(y<u.shape[0]-1)
            y,x=y[ok],x[ok]
            if not len(x):
                continue
            dark=np.maximum(u[y,x-2],u[y,x-5])
            along=hi[y,x]-lo[y,x]
            across=.25*(lo[y+1,x]+hi[y+1,x]-lo[y-1,x]-hi[y-1,x])
            ok=(dark<.151)&(np.abs(across)<1.4*along)
            a=along[ok]
            b=across[ok]
            dist=(threshold-lo[y,x][ok])/a
            xpos=x[ok]+dist+.5
            ypos=y[ok]+.5
            xpos=xpos if sign>0 else u.shape[1]-xpos
            mag=np.hypot(a,b).clip(1e-4)
            nx,ny=sign*a/mag,b/mag
            if k:
                xpos,ypos,nx,ny=ypos,xpos,ny,nx
            parts.append(np.stack((xpos*px,ypos*px,nx,ny,a),axis=-1))
    if not parts:
        return np.empty((0,5),np.float32)
    return np.concatenate(parts).astype(np.float32)


def _hypotheses(points,rng,trials):
    p,q,r=points[rng.integers(len(points),size=(3,trials)),:2]
    ux,uy=(q-p).T
    vx,vy=(r-p).T
    det=2*(ux*vy-vx*uy)
    ok=np.abs(det)>3.
    den=np.where(ok,det,1.)
    a=ux*ux+uy*uy
    b=vx*vx+vy*vy
    hx=(a*vy-b*uy)/den
    hy=(b*ux-a*vx)/den
    x,y=p[:,0]+hx,p[:,1]+hy
    radius=np.hypot(hx,hy)
    ok &= (radius>=2.3)&(radius<=36)&(x>-14)&(x<78)&(y>-10)&(y<42)
    return np.stack([x[ok],y[ok],radius[ok]],1)


def _support(candidates,points,tolerance):
    x,y,nx,ny,_=points.T
    a,b,r=candidates.T[:,:,None]
    dx=x-a
    dy=y-b
    dr=np.abs(dx*dx+dy*dy-r*r)/(2*r)
    # The gradient must point outward from the dark region.
    return ((dr<tolerance)&((dx*nx+dy*ny)>.80*r)),dr


def detect_arc(rgb,trials=960,seed=587):
    image=_resize(rgb)
    scale=64./image.shape[1]
    points=_points(image)
    if len(points)<25:
        return None
    rng=np.random.default_rng(seed)
    # Temporal consistency must come from the exposures. No prior supplied.
    candidates=_hypotheses(points,rng,trials)
    if not len(candidates):
        return None
    sample=points if len(points)<=320 else points[rng.choice(len(points),320,replace=False)]
    tol=max(.23,2.6*scale)
    keep,d=_support(candidates,sample,tol)
    quality=(keep*(1.-.66*(d/tol).clip(0,1))).sum(1)
    q=candidates[quality.argmax()].astype(np.float64)
    for cutoff in (tol*1.25,tol,tol*.76,tol*.70):
        good,_=_support(q[None],points,cutoff)
        xy=points[good[0],:2].astype(np.float64)
        if len(xy)<20:
            return None
        p=xy-q[:2]
        length=np.linalg.norm(p,axis=1)
        jac=np.column_stack((p/length[:,None],np.ones(len(p))))
        shift=np.linalg.lstsq(jac,length-q[2],rcond=None)[0]
        q=q+shift
        if not 2.2<q[2]<36.:
            return None
    p=xy-q[:2]
    angles=(np.arctan2(p[:,1],p[:,0])/(2*np.pi))%1
    occupied=np.unique((angles*72).astype(int))
    share=len(occupied)/72.
    # An arc needs a substantial span and a consistently dark interior.
    radial=np.linalg.norm(p,axis=1)
    residual=np.sqrt(np.mean((radial-q[2])**2))
    inside=q[:2]+p*np.clip(1.-.85/q[2],.62,.96)
    ix,iy=np.floor(inside/scale).astype(int).T
    ok=(ix>=0)&(ix<image.shape[1])&(iy>=0)&(iy<image.shape[0])
    if (share<.265 or len(xy)*scale<q[2]*.86 or not ok.any()
            or (image[iy[ok],ix[ok]]<.135).mean()<.79):
        return None
    return Arc(*map(float,q),float(share),float(residual),len(xy))


def constraint(previous,current):
    """Pre-flight values for a shape-preserving projection of learned flow.

    6 numbers are sufficient for the preceding and current measurements.
    If the previous arc was absent, only neural motion is used.
    """
    if current is None:
        return np.zeros(6,dtype=np.float32)
    p,q=previous,current
    if p is not None and (abs(p.r/q.r-1)>.17 or np.hypot(p.x-q.x,p.y-q.y)>min(4.2,.37*q.r)):
        p=None
    return np.array([q.x,q.y,q.r,0 if p is None else p.x,
                      0 if p is None else p.y,0 if p is None else p.r],dtype=np.float32)


def constrain_motion(velocity,base,rgb,measurements):
    """Project the model's *backward* displacement onto a shared similarity.

    Motion near an observed limb is restricted to a translation, a rotation
    and a uniform zoom. This maps smooth circles to smooth circles, without
    imposing an arbitrary mask on the scene. Occluding material is allowed
    to move separately. There is still one sample per pixel.
    """
    import torch
    import torch.nn.functional as F
    if velocity.shape[1]!=2 or tuple(measurements.shape)!=(len(velocity),6):
        raise ValueError("Incompatible flow and optical measurements")
    s=base.new_tensor((32.,16.))
    centers=measurements[:,:2]
    radius=measurements[:,2].clamp_min(1.)
    n=128
    theta=torch.arange(n,device=base.device,dtype=base.dtype)*(2.*np.pi/n)
    dirs=torch.stack((theta.cos(),theta.sin()),1)
    cross=torch.stack((-theta.sin(),theta.cos()),1)
    rim=centers[:,None]+dirs*radius[:,None,None]
    def sample(field,points):
        return F.grid_sample(field,points/s-1.,padding_mode="border",align_corners=False)
    probe=base.new_tensor([-.95,-.62,-.40,-.28,-.16,-.04,.08,.20,.32,.44])
    locations=rim[:,None]+probe[None,:,None,None]*dirs[None,None]
    image=sample(rgb,locations)
    lum=image[:,0]*.24+image[:,1]*.68+image[:,2]*.08
    dark=lum[:,:2].mean(1)
    light=lum[:,2:].amax(1)
    visible=(((.22-dark)/.10).clamp(0,1)*((light-dark-.065)/.09).clamp(0,1))
    visible*=((rim>0)&(rim<2*s)).all(2)
    velocity_rim=sample(velocity,rim[:,None])[:,:,0].transpose(1,2)
    angles=dirs[None].expand(len(velocity),-1,-1)
    axes=cross[None].expand_as(angles)
    # Regularized least squares. Subtract the weighted centroid to make the
    # translation orthogonal to radial and tangential motion on partial arcs.
    def mean(x):
        w=(.015+visible)[...,None]
        return (w*x).sum(1)/w.sum(1)
    mean_dir,mean_tan=mean(angles),mean(axes)
    mean_v=mean(velocity_rim)
    residual=velocity_rim-mean_v[:,None]
    d=angles-mean_dir[:,None]
    c=axes-mean_tan[:,None]
    den=mean(d.square()).sum(1).clamp_min(.12)
    dilation=mean(d*residual).sum(1)/den/radius
    spin=mean(c*residual).sum(1)/den/radius
    dilation=dilation.clamp(-.16,.16)
    spin=spin.clamp(-.11,.11)
    shift=mean_v-radius[:,None]*(dilation[:,None]*mean_dir+spin[:,None]*mean_tan)
    # A two-observation kinematic prior reduces errors in blazingly thin
    # arcs. Variations in the neural displacement still steer the result.
    prior=measurements[:,3:5]
    r0=measurements[:,5]
    mix=(r0>0).to(radius)*.72
    expected=(1.-r0/radius).clamp(-.17,.17)
    dilation=torch.lerp(dilation,expected,mix)
    shift=torch.lerp(shift,(centers-prior)*(1.-expected[:,None]),mix[:,None])
    spin=spin*.55
    rel=(base[None]+1.)*s-centers[:,None,None,:]
    ortho=torch.stack((-rel[...,1],rel[...,0]),-1)
    projected=shift[:,None,None,:]+dilation[:,None,None,None]*rel+spin[:,None,None,None]*ortho
    pos=rel-projected
    distance=torch.linalg.vector_norm(pos,dim=-1)
    # Smooth angular visibility protects foreground material. Convolve a
    # periodic silhouette measurement, then look up its direction.
    hint=F.max_pool1d(F.pad(visible[:,None],(3,3),mode="circular"),7,1)
    hint=F.avg_pool1d(F.pad(hint,(4,4),mode="circular"),9,1)
    phase=(torch.atan2(pos[...,1],pos[...,0])*(n/(2*np.pi)))%n
    lookup=F.pad(hint[:,None],(0,1,0,0),mode="circular")
    u=torch.stack((phase*(2./n)-1.,torch.zeros_like(phase)),-1)
    support=F.grid_sample(lookup,u,padding_mode="border",align_corners=True)[:,0]
    band=radius[:,None,None]
    mismatch=torch.linalg.vector_norm(projected-velocity.permute(0,2,3,1),dim=-1)
    feather=torch.maximum(1.45+.18*band,(mismatch*1.85).clamp_max(6.))
    t=((distance-band).abs()-(.78+.064*band))/feather
    t=t.clamp(0.,1.)
    strength=(visible.sum(1)/18).clamp(0,1)*(measurements[:,2]>0)
    weight=(1-t*t*(3.-2*t))*support*strength[:,None,None]
    return torch.lerp(velocity,projected.permute(0,3,1,2),weight[:,None]),weight[:,None]
