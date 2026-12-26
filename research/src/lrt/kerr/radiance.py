"""Synthetic visible-light emission and optics for the simulated instrument.

Light paths, time delays, and equatorial redshifts come from the metric.
The flowing filaments, stellar environment and film response are original
art direction, not a calibrated accretion-flow simulation or telescope data.
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

from .geometry import scale, vector
from .optics import isco, transfer


def smooth(x):
    u = x.clamp(0., 1.)
    return u*u*(3. - 2.*u)


@lru_cache(maxsize=2)
def _plates(device):
    """Periodic noise for the gas. NASA SVS/Ernie Wright for the actual sky."""
    from pathlib import Path
    import OpenEXR

    rng = torch.Generator().manual_seed(146291)
    noise = torch.randn(1, 1, 512, 512, generator=rng)
    noise = F.pad(noise, (0, 1, 0, 1), mode="circular").to(device)
    file = Path(__file__).resolve().parents[3] / "assets" / "starmap_2020_16k_gal.exr"
    if not file.exists():
        raise FileNotFoundError("Run python scripts/fetch_sky.py once to obtain the star data")
    exr = OpenEXR.File(str(file))
    table = torch.from_numpy(exr.channels()["RGB"].pixels).to(device=device)
    # Keep a pyramid of linear radiance so a pixel covering many stars has
    # stable brightness. The wrapping column handles right ascension zero.
    table = table.permute(2,0,1)[None].float()
    maps = []
    for level in range(8):
        if device.type == "cuda" or level >= 2:
            maps.append(table)
        table = F.avg_pool2d(table, 2)
    return noise, maps


def footprint(x):
    """Maximum local change across the detector, without wrapping the frame."""
    dx = x[..., 1:] - x[..., :-1]
    dy = x[:, 1:] - x[:, :-1]
    dx = torch.cat((dx, dx[..., -1:]), -1)
    dy = torch.cat((dy, dy[:, -1:]), 1)
    return torch.maximum(dx.abs(), dy.abs())


def heavens(maps, x, y, z):
    """Rotate to galactic coordinates and filter across the lens caustic."""
    # The sky's orientation is a scene parameter, independent of the probe.
    az = math.radians(161)
    inc = math.radians(36)
    x1 = math.cos(az)*x - math.sin(az)*y
    y1 = math.sin(az)*x + math.cos(az)*y
    y2 = math.cos(inc)*y1 - math.sin(inc)*z
    z2 = math.sin(inc)*y1 + math.cos(inc)*z
    u = -torch.atan2(y2, x1)/math.pi
    v = -torch.asin(z2.clamp(-1,1))*(2/math.pi)
    wu = footprint(u)
    wv = footprint(v)
    # The lens stretches in one direction and compresses in the other.
    # Geometric mean preserves the narrow arc of a magnified point source.
    wu = torch.minimum(wu, 2.-wu)
    span = (.5*wu*wv).clamp_min(1e-16).sqrt()*maps[0].size(-1)*.5
    lod = (span.clamp_min(1.).log2()-.24).clamp(0, len(maps)-1)
    rgb = 0.
    for i, table in enumerate(maps):
        rgb = rgb + scale((1.-(lod-i).abs()).clamp_min(0), sample(table, u, v))
    # A cool film stock for the background. Lift individual bright stars
    # relative to the Milky Way, without adding a screen-space star layer.
    r, g, b = rgb.unbind(-1)
    return scale(1.32+4.0*rgb.mean(-1).sqrt(), vector(.63*r, .96*g, 1.65*b))


def sample(table, x, y):
    grid = vector(x, y).reshape(1, -1, x.shape[-1], 2)
    values = F.grid_sample(table, grid, mode="bilinear", align_corners=True, padding_mode="border")
    return values[0].movedim(0,-1).reshape(*x.shape, -1)


def fb(x, y, table):
    return sample(table, x*(2/512) - 2*torch.floor(x/512) - 1,
                  y*(2/512) - 2*torch.floor(y/512) - 1)[...,0]


def _disk(a, time, paths, outer, phase, noise, renewal=None):
    _, r, lag, x, y, z, E, L = paths.unbind(-1)
    a = a[:, None, None]
    rin = isco(a)
    r = torch.maximum(r, rin+.0001).clamp_max(outer)
    omega = 1/(r.pow(1.5) + a)
    # Proper frequency relative to a prograde circular equatorial emitter.
    g = (1 - 2/r + 4*a*omega/r - omega.square()*(r*r+a*a+2*a*a/r)).clamp_min(.0001).sqrt()
    g = (g / (E - omega*L).clamp_min(.01)).clamp(.05, 4.)
    log_r = (r / rin).log()
    t = time[:, None, None] + lag
    ph = torch.atan2(y,x) - (0 if phase is None else phase[:,None,None])
    if renewal is None:
        n=_filaments(ph-omega*t,log_r,noise)
    else:
        n=_renew(ph,omega,t,log_r,noise,renewal)
    return _color(n,outer,r,rin,g)


def _renew(ph,omega,t,log_r,noise,period):
    """Two staggered generations of finite-lived, differentially rotating gas.

    The emission time already includes the ray delay. For either generation,
    the local pattern rotates at the same angular rate as a circular emitter.
    Give each generation a different region of the procedural texture. Fade
    it to zero before replacing it to avoid an angular discontinuity and
    prevent indefinite shear from collapsing the field to thin rings.
    """
    if period<=0.:
        raise ValueError("Positive renewal time required")
    u=t/period
    def generation(k):
        angle=ph-omega*(t-k*period)-2.39996323*k
        return _filaments(angle,log_r,noise,53.651*k)
    even=2.*torch.floor(.5*u+.5)
    odd=2.*torch.floor(.5*u)+1.
    # Smooth, unit-squared-sum weights keep contrast steady through turnover.
    theta=1.57079632679*smooth((u-even).abs())
    return theta.cos()*generation(even)+theta.sin()*generation(odd)


def _filaments(ang,log_r,noise,drift=None):
    # Advect periodic texture in the source plane. Angular noise is sampled
    # on circles, so wrapping through +/-pi leaves no seam.
    def field(angle, radial, freq, offset):
        rad = radial + offset
        if drift is not None:
            rad=rad+drift
        return fb(rad + freq*angle.cos(), .28*rad + freq*angle.sin()+offset, noise)

    warp = .023*field(ang, 9*log_r, 1.9, 50.) + .012*field(ang, 29*log_r, 2.6, 28.)
    v = log_r + warp + .018*(ang*3 + 8*log_r).sin()
    # Two angular scales produce irregular, co-moving clumps. Use the
    # local projected size of each filament to fade unresolved frequencies.
    v += .006*field(ang, 52*v, 9., 65.) + .0026*field(ang, 123*v, 25., 127.)
    size = footprint(v)
    n = .57*field(ang, 8*v, 3.9, 71.) + .38*field(ang, 21*v, 6., 232.)
    for f, m, bias, strength in ((40, 5, 48, .46), (94, 11, 91, .40),
                                  (202, 18, 197, .34), (497, 30, 77, .25),
                                  (939, 52, 174, .18), (2180, 87, 327, .12)):
        amp = (1 + (size*f).square()).rsqrt()
        n += strength*amp*field(ang, f*v, m, bias)
    n += .23*(2*ang+11*log_r).cos() + .12*(5*ang+43*log_r).sin()
    # Localized, widening patches of emission, with delays from the photon
    # integrator. The emission clock never samples a future gas state.
    hotspot = torch.exp(-((log_r-.52)/.085).square() - (1-(ang-1.2).cos())*14.)
    n += 1.30*hotspot
    return n


def _color(n,outer,r,rin,g):
    # Zero-torque temperature envelope with a tapered outer edge.
    s = r/rin
    flux = 17.65 * (1-s.rsqrt())/s.pow(3)
    outer_fade = smooth((outer-r)/(outer*.34))
    density = (1.1*n).exp() * outer_fade
    lum = .61 * flux * g.pow(3.1) * density
    heat = flux.pow(.25) * g.pow(.62) * density.pow(.115)
    red = lum
    green = lum*(.11 + .36*smooth((heat-.41)/.72) + .47*smooth((heat-1.02)/.66))
    blue = lum*(.029 + .143*smooth((heat-.44)/.65) + .91*smooth((heat-1.08)/.68))
    disk = vector(red, green, blue)

    return disk


def emission(a, time, paths, outer, phase=None, renewal=None):
    """Evaluate a thin, optically thick, shearing disk at emission time."""
    noise, sky = _plates(paths.device)
    tag, r, lag, x, y, z, E, L = paths[..., :8].unbind(-1)
    if outer==0.:
        # Vacuum. The integrator was given a disk of zero outer radius.
        # Skip disk shading entirely, including the edge taper division.
        return scale(E.clamp(.28,3.).pow(-3)*(tag==1),heavens(sky,x,y,z))
    disk = _disk(a, time, paths[..., :8], outer, phase, noise, renewal)
    transmittance = (tag==2) * (1-smooth((outer-r)/(outer*.29)))
    if paths.shape[-1] == 16:
        # The thin rim can reveal the opposite image of the disk.
        second = paths[..., 8:]
        sx, sy, sz = torch.where((transmittance>0)[...,None], second[..., 3:6],
                                  paths[..., 3:6]).unbind(-1)
        stars = heavens(sky, sx, sy, sz)
        # Use the front layer outside the overlap to prevent bad derivatives
        # across the boundary of the auxiliary buffer.
        rear = torch.where((second[..., 0]==2)[...,None], second, paths[..., :8])
        behind = _disk(a, time, rear, outer, phase, noise, renewal)
        disk = disk + scale((second[...,0]==2) * transmittance, behind)
        visibility = (tag==1).float() + transmittance * (second[...,0]==1)
    else:
        stars = heavens(sky, x, y, z)
        visibility = (tag==1).float()
    stars = scale(E.clamp(.28, 3.).pow(-3)*visibility, stars)
    return (tag==2)[...,None]*disk + stars


def develop(light, ss=1, glare=True, hdr=False):
    """Linear sample integration, multiscale lens scatter, then a film curve."""
    im = light.permute(0,3,1,2)
    if ss > 1:
        im = F.avg_pool2d(im, ss)
    if hdr=="shoulder":
        # A C1 roll-off leaves the calibrated detector unchanged at low
        # radiance. A common RGB scale preserves hue before film response.
        peak=im.amax(1,keepdim=True)
        above=(peak-.42).clamp_min(0.)
        mapped=.42+.38*torch.log1p(above/.38)
        im=im*torch.where(peak>.42,mapped/peak.clamp_min(.42),1.)
    elif hdr:
        # Fixed highlight shoulder for the severely blueshifted forward view.
        im = .23*torch.log1p(im/.27)
    if glare:
        lo = im.clamp_max(8.)
        halo = torch.zeros_like(lo)
        for weight in (.055, .040, .027, .021, .016, .012, .009):
            if min(lo.shape[-2:]) < 4:
                break
            lo = F.avg_pool2d(lo, 2, ceil_mode=True)
            blur = F.avg_pool2d(lo,3,1,1,count_include_pad=False)
            halo += weight * F.interpolate(blur, im.shape[-2:],mode="bilinear",align_corners=False)
        im = im + halo
    im = (.98*im).clamp_min(0)
    im = im * (2.51*im+.03) / (im*(2.43*im+.59)+.14)
    im = im.clamp(0,1).pow(1/2.2)
    return im.permute(0,2,3,1)


@torch.no_grad()
def emission_bands(a,time,paths,outer,phase=None,renewal=None,rows=0):
    """Bound intermediate storage while preserving the full angular footprint.

    Ray tracing has already used full-image coordinates. A one-row overlap on
    either side preserves both the forward differences and the duplicated
    last difference. Filter, glare and sampling operate on the joined image.
    """
    if rows<0:
        raise ValueError("Negative stripe height")
    h=paths.size(1)
    if not rows or h<=rows:
        return emission(a,time,paths,outer,phase,renewal)
    parts=[]
    for start in range(0,h,rows):
        lo=max(start-1,0)
        stop=min(start+rows,h)
        band=paths[:,lo:min(stop+1,h)]
        light=emission(a,time,band,outer,phase,renewal)
        parts.append(light[:,start-lo:stop-lo])
    return torch.cat(parts,1)


def render(state, a, roll, yaw, width, height, *, ss=1, fov=71., outer=16.,
           glare=True, fac=None, fast=True, phase=None, diagnostics=False, pitch=None, hdr=False,
           renewal=None, refinement=0, sampling=None, stripe=0):
    if outer<0:
        raise ValueError("A finite disk radius or zero for vacuum is required")
    paths = transfer(state, a, roll, yaw, width*ss, height*ss, fov,
                     outer=outer, fac=fac, fast=fast, feather=True, pitch=pitch)
    light = emission_bands(a.float(),state[:,0].float(),paths.float(),outer,phase,renewal,rows=stripe)
    if refinement:
        from .supersampling import selective
        light=selective(light,paths,state,a,roll,yaw,width,height,fov,ss,refinement,pitch=pitch,
                        outer=outer,fac=fac,phase=phase,renewal=renewal,sampling=sampling)
        ss=1
    image = develop(light, ss, glare, hdr=hdr)
    if diagnostics:
        return image, paths
    return image
