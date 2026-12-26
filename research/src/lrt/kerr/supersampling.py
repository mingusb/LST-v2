"""Adaptive focal-plane quadrature for unresolved relativistic images.

Subdivide pixels only where the ordinary rays disagree on which surface
they reach, or change sharply in emission delay. Carry an extra subpixel
on the lower and right sides of each patch so a forward difference of
the texture footprint never samples an unrelated patch. All resampling
precedes tone mapping. No contour or geometric shape is painted.
"""
import torch
from torch.nn import functional as F
from .geometry import camera
from .optics import isco,trace_cuda


def cells(paths,ss):
    """Return output locations (row, column) with surface or delay edges."""
    if paths.size(0)!=1 or ss<1 or paths.size(1)%ss or paths.size(2)%ss:
        raise ValueError("Use one camera and a complete sample grid")
    # Distinguish the surface behind a feathered rim using the second tag.
    code=paths[...,0]
    if paths.size(-1)==16:
        code=code+3.*paths[...,8]
    def difference(v):
        return F.max_pool2d(v,3,stride=1,padding=1)+F.max_pool2d(-v,3,stride=1,padding=1)
    # Only large changes in delay *on the disk* need extra surface samples.
    band=(difference(code)>0)|((code==2.)&(difference(paths[...,2])>1.25))
    mask=F.max_pool2d(band.float(),ss)
    # Include one pixel on either side in case a thin ring straddles cells.
    return torch.nonzero(F.max_pool2d(mask,3,stride=1,padding=1)[0],as_tuple=False)


def coordinates(locations,rate):
    """Disjoint (rate+1) square patches concatenated vertically."""
    w=rate+1
    sample=(torch.arange(w,device=locations.device,dtype=torch.float32)+.5)/rate
    y=locations[:,0,None,None]+sample[None,:,None]
    x=locations[:,1,None,None]+sample[None,None,:]
    shape=(len(locations),w,w)
    return (x.expand(shape).reshape(-1,w),y.expand(shape).reshape(-1,w))


@torch.no_grad()
def selective(light,paths,state,spin,roll,yaw,width,height,fov,ss,refinement,*,pitch=None,
              phase=None,outer=16.,fac=None,renewal=None,sampling=None):
    """Reintegrate selected focal-plane pixels with an independent subgrid."""
    from .radiance import emission
    if not state.is_cuda or refinement<=ss or refinement>32:
        raise ValueError("Selective integration needs CUDA and a denser sample grid up to 32x32")
    spots=cells(paths,ss)
    base=F.avg_pool2d(light.permute(0,3,1,2),ss).permute(0,2,3,1).contiguous()
    failures=spots.new_zeros(())
    size=refinement+1
    for ij in torch.split(spots,max(128,300000//(size*size))):
        if not len(ij):
            continue
        # Match the uniform camera's arithmetic exactly by putting sample
        # centers in the units of the high resolution focal plane.
        grid=tuple(t*refinement for t in coordinates(ij,refinement))
        rays=camera(state,spin,roll,yaw,width*refinement,height*refinement,
                    fov=fov,pitch=pitch,coordinates=grid)
        extra={} if fac is None else dict(fac=fac,steps=max(1024,int(105/fac)))
        p=trace_cuda(state,spin,rays,isco(spin),outer,feather=True,**extra)
        failures+=((p[...,0]<0)|(p[...,8]<0)|~torch.isfinite(p).all(-1)).sum()
        flux=emission(spin.float(),state[:,0].float(),p.float(),outer,phase,renewal=renewal)
        pixels=flux.reshape(len(ij),size,size,3)[:,:-1,:-1].mean((1,2))
        base[0,ij[:,0],ij[:,1]]=pixels
    if int(failures):
        raise ArithmeticError(f"{int(failures)} unresolved rays in adaptive quadrature")
    if sampling is not None:
        sampling.append(dict(pixels=len(spots),extra_rays=len(spots)*size*size,unresolved=0))
    return base
