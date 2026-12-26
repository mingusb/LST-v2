"""Observation and supervision boundaries for the causal movie benchmark.

Only exposure RGB, a validity bit, and optional *simulated* navigation
instruments reach the network. Time stamps, positions and crossing events
are withheld. The RGB-only route can also take decoded MP4 frames.
"""

import math
import torch
import torch.nn.functional as F

from .corpus import HEIGHT, WIDTH
from .geometry import from_pose, vector

PIXELS = HEIGHT * WIDTH * 3
POSE = 12
PATCH = 8
LUMA = (HEIGHT // 4) * (WIDTH // 4)
SMALL = POSE + LUMA
KEY, STARS = 16, 6
AUX = 5 + KEY + STARS * (KEY+2)
INPUT = PIXELS + AUX
OUTPUT = SMALL + PIXELS
FIELDS = ("log_radius", "latitude", "east_x", "east_y", "radial_p", "north_p",
          "east_p", "spin", "roll", "yaw", "pitch", "clock")


def encode_pose(data):
    r, lat, az, pr, pn, pe = data["pose"].float().unbind(-1)
    time = data["state"][..., 0].float()
    a = data["a"].float()[:, None].expand_as(r)
    return vector((r/12.).log(), torch.asinh(lat/.23), az.cos(), az.sin(),
                  torch.asinh(pr/.18), torch.asinh(pn/.09), torch.asinh(pe/.22)-1,
                  (a-.5)*4, data["roll"].float()/.23, data["yaw"].float()-.4,
                  data["pitch"].float()/.36, (torch.log1p(time/15)-2.5)/1.75)


def decode_pose(y):
    """Fixed physical output ranges only. Never reads a simulator trajectory."""
    logr,lat,c,s,pr,pn,pe,a,roll,yaw,pitch,t = y[..., :POSE].unbind(-1)
    a=(.5+a/4).clamp(0.,.94)
    # These bounds avoid the ring singularity, not the outer horizon.
    pose=vector((12*logr.exp()).clamp(.95,60),(.23*lat.sinh()).clamp(-1.50,1.50),
                torch.atan2(s,c),(.18*pr.sinh()).clamp(-2,11),
                (.09*pn.sinh()).clamp(-6,6),(.22*(pe+1).sinh()).clamp(-2,6))
    state=from_pose(pose,a,(15*torch.expm1(1.75*t+2.5)).clamp(0,30000))
    return dict(pose=pose,state=state,a=a,roll=roll*.23,yaw=yaw+.4,pitch=pitch*.36)


def thumbnail(rgb):
    """16x8 box-filtered brightness proxy for the training-only feedback path."""
    gray=rgb.reshape(*rgb.shape[:-1],HEIGHT//4,4,WIDTH//4,4,3).mean((-1,-2,-4))
    return (gray.flatten(-2)-.18)*4


def unit_rgb(rgb):
    """Byte exposures or a floating-point area detector already in [0,1]."""
    return rgb.float()/255. if rgb.dtype==torch.uint8 else rgb


def video_only(rgb, seen=None):
    """The file input route. No pose, true clock, IMU or catalogue is required."""
    x=unit_rgb(rgb.flatten(-3))
    if seen is None:
        seen=x.new_ones(x.shape[:-1])
    else:
        seen=seen.to(x.dtype)
    return torch.cat((x*seen[...,None],seen[...,None],x.new_zeros(*x.shape[:-1],AUX-1)),-1)


def angle_delta(a,b):
    return torch.atan2((a-b).sin(),(a-b).cos())


def observe(rgb, pose, *, mode, generator=None, blind=None, twins=False, mix_clean=False):
    """Assemble a causal sequence. No inputs are functions of later frames.

    A synthetic star tracker queries an independently randomized survey
    catalogue on acquisition. Its descriptors are instrument packets, not
    features claimed to be extracted from the NASA sky. They provide a
    separate test of attention and dead reckoning during optical dropout.
    """
    if mode not in ("train","rgb","nav","clean"):
        raise ValueError(mode)
    b,t=rgb.shape[:2]
    device=rgb.device
    def rand(*dims):
        return torch.rand(b,*dims,device=device,generator=generator)
    def normal(*dims):
        return torch.randn(b,*dims,device=device,generator=generator)
    time=torch.arange(t,device=device)[None]
    visible=torch.ones((b,t),device=device,dtype=torch.bool)
    az=torch.atan2(pose[...,3],pose[...,2])
    da=angle_delta(az[:,1:],az[:,:-1])
    da=F.pad(da,(1,0))
    sweep=da.cumsum(1)
    laps=torch.floor(sweep.clamp_min(0)/(2*math.pi))
    closure=laps>F.pad(laps[:,:-1],(1,0))
    fix=(time==0)|closure
    use_aux=torch.ones((b,1),device=device,dtype=torch.bool)
    if mode=="train":
        use_aux=rand(1)<.67
        # Place dropouts independently of scene depth or the crossing time.
        first=(rand(1)*(t*.53)+t*.16).long()
        duration=(rand(1)*max(2,t*.52)+2).long()
        missing=(time>=first)&(time<first+duration)&(rand(1)<.82)
        visible &= ~missing
        fix |= ((time==(t*(.36+.51*rand(1))).long()) & (rand(1)<.77))
    elif mode in ("rgb","clean"):
        use_aux=torch.zeros_like(use_aux)
    if blind is not None:
        visible &= ~blind
    # Raw camera. There is no sensor noise on an absent exposure.
    clean=rgb.float()/255
    if mode!="clean":
        tile=rand(t,HEIGHT//PATCH,WIDTH//PATCH)>.09
        tile=tile.repeat_interleave(PATCH,2).repeat_interleave(PATCH,3)
        noisy=(clean+.026*normal(1,HEIGHT,WIDTH,3)+.024*normal(t,HEIGHT,WIDTH,1)).clamp(0,1)
        camera=torch.round(noisy*255)*tile[...,None]/255
        if mix_clean and mode=="train":
            clean_clip=rand(1)<.40
            camera=torch.where(clean_clip[...,None,None,None],clean,camera)
    else:
        camera=clean
    camera=camera*visible[...,None,None,None]
    # The azimuth odometer has per-flight bias and additive white noise.
    gyro=da + .025*normal(1)+.018*normal(t)
    gyro=(gyro*(time>0)).clamp(-1.2,1.2)
    if twins:
        # The physical increments are invariant under a global rotation.
        # Couple their noise exactly; eliminate even floating-point hints.
        gyro=torch.cat((gyro[:b//2],gyro[:b//2]))
    keys=normal(STARS,KEY)
    # Survey at the initial bearing plus regular, randomly indexed directions.
    slots=torch.arange(STARS,device=device)[None]
    shift=(rand(1)*STARS).long()
    base=az[:,:1]+(rand(1)-.5)*.24
    angles=base+(slots-shift)*(2*math.pi/STARS)
    index=((az-base)*(STARS/(2*math.pi))).round().long()+shift
    index=torch.where(closure,shift,index.remainder(STARS))
    rows=torch.arange(b,device=device)[:,None]
    query=keys[rows,index]+.18*normal(t,KEY)
    residual=angle_delta(az,angles[rows,index])+.012*normal(t)
    survey=torch.cat((keys,angles.cos()[...,None],angles.sin()[...,None]),-1)
    packet=torch.cat((residual[...,None],query,survey.flatten(1)[:,None].expand(-1,t,-1)),-1)
    aux=torch.cat((visible[...,None],(gyro/.25)[...,None]*use_aux[...,None],
                   use_aux.expand(-1,t)[...,None],(fix&use_aux)[...,None],
                   packet*(fix&use_aux)[...,None]),-1)
    return torch.cat((camera.flatten(2),aux),-1), closure


def supervision(frames, pose):
    rgb=unit_rgb(frames.flatten(2))
    return torch.cat((pose,thumbnail(rgb),rgb),-1)


class WindowSampler:
    """Sample within a flight. The target for exposure i is exposure i+1."""
    def __init__(self, banks, seed, length=20, batch=24, mix_clean=False, terminal=False):
        self.mix_clean=mix_clean
        self.terminal=terminal
        self.device=banks[0]["frames"].device
        self.rng=torch.Generator(device=self.device).manual_seed(seed)
        self.size=(batch,length)
        self.data=[(bank["frames"],encode_pose(bank)) for bank in banks]
        self.offsets=torch.arange(length+1,device=self.device)[None]

    def __call__(self):
        b,t=self.size
        take=b//4
        if len(self.data)==1:
            sizes=[b]
        elif len(self.data)==2:
            sizes=[b-take,take]
        elif len(self.data)==4 and b>=8:
            # With b=16 this allocates 8 ordinary, 4 whirling, 2 high-rate
            # ordinary and 2 high-rate polar clips. No mixing across windows.
            sizes=[b-take-2*(b//8),take,b//8,b//8]
        else:
            raise ValueError("Use 1, 2 or 4 banks, with batch >= 8 for four")
        windows=[]
        for (frames,pose),n in zip(self.data,sizes):
            idx=torch.randint(frames.size(0),(n,1),device=self.device,generator=self.rng)
            start=torch.randint(frames.size(1)-t,(n,1),device=self.device,generator=self.rng)
            if self.terminal:
                # Uniform starts undersample the final exposure. Give every
                # flight, including stable orbits, the same end-window chance.
                last=torch.rand(n,1,device=self.device,generator=self.rng)<.22
                start=torch.where(last,frames.size(1)-t-1,start)
            ts=start+self.offsets
            windows.append((frames[idx,ts],pose[idx,ts]))
        rgb,truth=(torch.cat(v) for v in zip(*windows))
        x,_=observe(rgb[:,:-1],truth[:,:-1],mode="train",generator=self.rng,
                    mix_clean=self.mix_clean)
        return torch.cat((x,supervision(rgb[:,1:],truth[:,1:])),dim=-1)
