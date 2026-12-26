"""Features and learned one-step transport on the exposure lattice.

Everything here acts on the current exposure or a causal hidden state.
The coefficients of the Euler step are learned. They have no access to
the Kerr trajectory, its parameters, a flow oracle or the next image.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .sensors import HEIGHT, PATCH, PIXELS, WIDTH


class FeatureLift(nn.Module):
    """Color interactions and continuous Fourier features within each patch."""
    def __init__(self, out=48):
        super().__init__()
        # Average each quadrant of the patch. Each of the four retains RGB.
        i,j=torch.triu_indices(3,3)
        self.register_buffer("i",i,persistent=False)
        self.register_buffer("j",j,persistent=False)
        self.register_buffer("basis",torch.randn(12,16)*(.32/math.sqrt(12)))
        self.project=nn.Linear(4*6+32,out,bias=False)

    def forward(self, patches, quadratic=True, fourier=True):
        p=patches.reshape(*patches.shape[:-1],2,PATCH//2,2,PATCH//2,3)
        cell=p.mean((-2,-4))
        products=cell.index_select(-1,self.i)*cell.index_select(-1,self.j)
        phase=(2*math.pi)*cell.flatten(-3)@self.basis
        waves=torch.cat((phase.cos(),phase.sin()),-1)
        z=torch.cat((products.flatten(-3)*(.3 if quadratic else 0.),
                     waves*(.45 if fourier else 0.)),-1)
        return self.project(z)


class Transport(nn.Module):
    """Learn an Euler backtrace over one exposure plus a visibility gate.

    A 16x8 field of horizontal and vertical pixel velocities is interpolated
    over the image. New or occluded regions can come from the direct RGB
    decoder. When there is no exposure the entire image is predicted.
    """
    def __init__(self,width):
        super().__init__()
        self.fields=nn.Sequential(nn.Linear(width,192),nn.GELU(),nn.Linear(192,8*16*4))
        nn.init.normal_(self.fields[-1].weight,std=.008)
        nn.init.zeros_(self.fields[-1].bias)
        y,x=torch.meshgrid(torch.arange(HEIGHT),torch.arange(WIDTH),indexing="ij")
        scale=torch.tensor([2./WIDTH,2./HEIGHT])
        self.register_buffer("grid",(torch.stack((x,y),-1)+.5)*scale-1.,persistent=False)
        self.register_buffer("scale",scale,persistent=False)

    def forward(self,hidden,observation,direct):
        image=observation[...,:PIXELS].reshape(-1,HEIGHT,WIDTH,3).permute(0,3,1,2)
        seen=observation[...,PIXELS:PIXELS+1]
        field=self.fields(hidden).reshape(-1,4,8,16)
        vx,vy,alpha,gain=F.interpolate(field,size=(HEIGHT,WIDTH),
                           mode="bilinear",align_corners=False).unbind(1)
        velocity=9.*torch.tanh(torch.stack((vx,vy),-1)/4.)
        source=self.grid-velocity*self.scale
        # A dead tile in the noisy-camera stream is all zero. If a fully
        # dark patch in a clean exposure also triggers, the learned proposal
        # is used in that patch. Gaps are handled by the separate seen bit.
        valid=(F.max_pool2d(image.amax(1,keepdim=True),PATCH)>0).to(image)
        valid=F.interpolate(valid,scale_factor=PATCH,mode="nearest")
        warped=F.grid_sample(torch.cat((image,valid),1),source,mode="bilinear",
                             padding_mode="zeros",align_corners=False)
        density=warped[:,3:4]
        rgb=(warped[:,:3]/density.clamp_min(.05))*(1.+.35*gain.tanh()[:,None])
        weight=density*(alpha[:,None]+1.5).sigmoid()*seen.reshape(-1,1,1,1)
        fill=direct.reshape(-1,HEIGHT,WIDTH,3).permute(0,3,1,2)
        return torch.lerp(fill,rgb,weight).clamp(0,1).permute(0,2,3,1).reshape_as(direct)
