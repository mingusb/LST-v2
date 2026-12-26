"""Carry observed point-source detail with the predicted motion field.

The neural decoder's low spatial frequencies are left intact. A high-frequency
branch transports the camera's own fine sky structure. No catalogue or future
exposure is provided to this branch.
"""
import torch
from torch.nn import functional as F


def luminance(rgb):
    return .2126*rgb[:,0:1]+.7152*rgb[:,1:2]+.0722*rgb[:,2:3]


def box(a,size):
    return F.avg_pool2d(a,size,1,size//2,count_include_pad=False)


def halo(a,size):
    return F.max_pool2d(a,size,1,size//2)


def sky_weight(rgb):
    # Restrict transfer to cool, relatively dim sky. Extend the exclusion
    # zone around any hot disk filament before deciding where to add detail.
    smooth=box(rgb,5)
    r,g,b=smooth.split(1,1)
    l=luminance(smooth)
    warm=((r-b-.015)*25.).clamp(0.,1.)
    bright=((l-.49)*8.).clamp(0.,1.)
    return (1.-halo(torch.maximum(warm,bright),11))*((b-r+.023)*28.).clamp(0.,1.)


def carry_sky(current,prediction,flow,base,strength=.92):
    """Bicubic point samples under the learned backward flow, in 64x32 units."""
    if not 0<=strength<=1:
        raise ValueError("Expected a blend between zero and one")
    dx,dy=flow.unbind(1)
    positions=base-torch.stack((dx/32.,dy/16.),-1)
    carried=F.grid_sample(current,positions,mode="bicubic",align_corners=False,
                         padding_mode="border").clamp(0.,1.)
    support=sky_weight(carried)*sky_weight(prediction)
    inside=(positions.abs().amax(-1,keepdim=False)<.996).to(current)[:,None]
    residual=carried-box(carried,5)
    original=prediction-box(prediction,5)
    # Avoid sharpening blank detector regions or the broad galactic band.
    peaks=halo((luminance(residual)-.012).clamp(0,.045),5)/.045
    weight=strength*inside*support*peaks
    return (prediction+weight*(residual-original)).clamp(0.,1.)


def points(rgb,contrast=.08):
    """A diagnostic of compact bright sky features, not celestial identifications."""
    y=luminance(rgb)
    marked=(y-box(y,7)>contrast)&(y==halo(y,3))&(sky_weight(rgb)>.5)
    return marked.float()


def compare_points(predicted,target,tolerance):
    # Precision and recall are computed with two directional searches.
    # Several neighboring detections can share the same match.
    width=2*tolerance+1
    def count(a):
        return a.sum((1,2,3))
    return torch.stack((count(predicted),count(target),count(predicted*halo(target,width)),
                        count(target*halo(predicted,width))),-1)


def warp_native(x,v,base,pad="zeros",mode="bilinear"):
    h,w=x.shape[-2:]
    delta=torch.stack((v[:,0]/(w/2),v[:,1]/(h/2)),-1)
    return F.grid_sample(x,base-delta,mode=mode,padding_mode=pad,align_corners=False)


def texture(image):
    # Bright compact sources and faint galactic filaments both carry phase.
    l=luminance(image)
    return ((l-box(l,7))/.08).clamp(-1.,2.)*sky_weight(image)


def local_phase(current,previous,size=64,stride=32):
    """Measure the translation in overlapping, smoothly tapered sky windows.

    Returns one displacement and a peak-to-RMS reliability per patch. Inputs
    have one channel. The sign is positive for motion to the right and down.
    """
    if current.shape!=previous.shape or current.size(1)!=1:
        raise ValueError("Expected aligned single-channel images")
    b,_,h,w=current.shape
    height=(h+stride-1)//stride
    width=(w+stride-1)//stride
    margin=(size-stride)//2
    pad=(margin,margin+width*stride-w,margin,margin+height*stride-h)
    taper=torch.hann_window(size,periodic=False,device=current.device,dtype=current.dtype).sqrt()
    def transform(frame):
        blocks=F.pad(frame,pad).unfold(2,size,stride).unfold(3,size,stride)
        blocks=blocks.reshape(-1,size,size)*(taper[:,None]*taper[None])
        return torch.fft.rfft2(blocks)
    f=transform(current)
    g=transform(previous)
    spectrum=f*g.conj()
    phase=spectrum/spectrum.abs().clamp_min(.025).pow(.78)
    corr=torch.fft.irfft2(phase,s=(size,size))
    flat=corr.flatten(1)
    peak,idx=flat.max(-1)
    row=idx//size
    col=idx%size
    def at(r,c):
        k=(r%size)*size+(c%size)
        return flat.gather(1,k[:,None]).squeeze(1)
    def shift(x,a,z):
        value=torch.where(x>size//2,x-size,x)
        return value+.5*((z-a)/(2*peak-a-z).clamp_min(1.e-7)).clamp(-1.,1.)
    u=shift(col,at(row,col-1),at(row,col+1))
    v=shift(row,at(row-1,col),at(row+1,col))
    snr=(peak/flat.square().mean(-1).clamp_min(1.e-8).sqrt()).clamp_min(0.)
    snr=snr*(torch.maximum(u.abs(),v.abs())<.45*size).to(snr)
    patch=torch.stack((u,v,snr),-1).view(b,height,width,3)
    return patch.permute(0,3,1,2).contiguous()


def patch_estimate(c,p,initial,base):
    # Two independent searches. A stationary prior helps slow fields where
    # even subpixel bias can noticeably dim a star. The learned prior extends
    # the search in rapidly moving regions.
    step=32
    b,_,h,w=c.shape
    prior=F.avg_pool2d(initial,step,step,ceil_mode=True,count_include_pad=False)
    def up(field):
        x=F.interpolate(field,scale_factor=step,mode="bilinear",align_corners=False)
        return x[:,:,:h,:w]
    a=local_phase(c,p)
    b=local_phase(c,warp_native(p,up(prior),base))
    prefer=b[:,2:3]>a[:,2:3]*1.06
    velocity=torch.where(prefer,b[:,:2]+prior,a[:,:2])
    reliability=torch.where(prefer,b[:,2:3],a[:,2:3])
    confidence=((reliability-5)/8).clamp(0.,1.)
    numerator=up(velocity*confidence)
    weight=up(confidence)
    solution=numerator/weight.clamp_min(.04)
    # Mostly trust measures that can explain the preceding pair.
    support=(weight*2.3).clamp(0.,1.)
    return torch.lerp(up(prior),solution,support),support


def refine_velocity(reference,past,v,base):
    """Fit local, subpixel translation after the wider Fourier search.

    Taylor expand the previous image at the current backward displacement.
    Use the average of the two spatial gradients, with diagonal damping for
    patches that contain few stars or are near the edge of an exposure.
    """
    def gradient(a):
        x=F.pad(a,(1,1,1,1),"replicate")
        return torch.cat((x[:,:,1:-1,2:]-x[:,:,1:-1,:-2],
                          x[:,:,2:,1:-1]-x[:,:,:-2,1:-1]),1)*.5
    here=gradient(reference)
    history=torch.cat((past,gradient(past)),1)
    for size,limit in ((13,.95),(9,.58),(7,.32)):
        there=warp_native(history,v,base)
        gx,gy=(.5*(there[:,1:]+here)).split(1,1)
        diff=there[:,:1]-reference
        weight=1./(1.+(.85*diff).square())
        xx,xy,yy,bx,by=box(weight*torch.cat((gx*gx,gx*gy,gy*gy,gx*diff,gy*diff),1),size).split(1,1)
        xx=xx+.0012
        yy=yy+.0012
        det=(xx*yy-xy.square()).clamp_min(1.e-6)
        d=torch.cat((yy*bx-xy*by,xx*by-xy*bx),1)/det
        # Local measurements describe an entire patch. Smooth the proposed
        # change before advection so adjacent samples share their motion.
        v=v+box(d.clamp(-limit,limit),5)
    return v


def align_sky(previous,current,prediction,flow,base,refine=False):
    """Extrapolate measured sky motion by one tick in the learned predictor.

    Only the two available camera exposures, previous and current, enter
    phase estimation. Unreliable patches retain the learned next image.
    """
    h,w=current.shape[-2:]
    hint=flow*(w/64.)
    c,p=texture(current),texture(previous)
    measured,conf=patch_estimate(c,p,hint,base)
    if refine:
        measured=refine_velocity(c,p,measured,base)
    # A velocity measured at the *current* coordinates has to be transported
    # to the next coordinates before evaluating the backwards sampling map.
    v=warp_native(measured,measured,base,"border")
    previous_fit=warp_native(p,measured,base)
    window=15
    num=box(c*previous_fit,window)
    den=box(c.square()+previous_fit.square(),window)
    agreement=(2*num/(den+.00045)).clamp(0.,1.)
    good=warp_native(conf*(.36+.64*agreement),v,base,"border")
    advected=warp_native(current,v,base,"border","bicubic").clamp(0.,1.)
    support=torch.minimum(sky_weight(prediction),sky_weight(advected))
    visible=warp_native(torch.ones_like(p),v,base).clamp(0.,1.)
    # Keep the base decoder's shading where the texture match is ambiguous.
    diff=advected-prediction
    low=box(diff,5)
    high=diff-low
    texture_gate=(1.6*good).clamp(0.,1.)
    low_gate=(good-.26).clamp(0.,1.)*1.1
    if refine=="peaks":
        # Compensate for the small amount of interpolation blur only in
        # compact confirmed features. Keep broad diffuse structures smooth.
        excess=luminance(advected-box(advected,5))
        peak=halo(((excess-.032)*21.).clamp(0.,1.),3)
        certain=peak*((good-.49)*3.6).clamp(0.,1.)
        support= support+(.92*certain)*(support.clamp(0.,1.).sqrt()-support)
        high=high+.32*certain*(advected-box(advected,3))
    elif refine:
        # The same two images provide both the alignment and the evidence
        # for sharpening. A bright knot is admissible only in cool regions.
        support=(support*1.48).clamp(0.,1.)
        texture_gate=((good-.08)*2.4).clamp(0.,1.)
        low_gate=((good-.22)*1.45).clamp(0.,1.)
        high=high+.18*(advected-box(advected,3))
    transfer=texture_gate*high+low_gate*low
    return (prediction+visible*support*transfer).clamp(0.,1.)
