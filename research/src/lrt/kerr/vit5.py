"""A small ViT-5-style spatial encoder for 64x32 movies.

The six learned blocks and middle-repeat schedule follow Yang, Moon and
Bhattad (arXiv:2612.37755, Table 2). See Wang et al. (arXiv:2602.08071)
for the design of the single pass. Adapted width, heads, patch size and
readout for the onboard raster. No ImageNet weights are loaded.
"""

import torch
from torch import nn
from torch.nn import functional as F


def grid_angles(h,w,head,base):
    if head%4:
        raise ValueError("2-D rotary embedding requires a multiple of four")
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing="ij")
    freq=base**(-torch.arange(head//4,dtype=torch.float32)/(head//4))
    return torch.cat([v.reshape(-1,1)*freq for v in (x,y)],-1).repeat_interleave(2,-1)


def rotate(x, c, s):
    pairs=x.unflatten(-1,(-1,2))
    rot=torch.stack((-pairs[...,1],pairs[...,0]),-1).flatten(-2)
    return x*c+rot*s


class Block(nn.Module):
    def __init__(self,width,heads,spatial=True):
        super().__init__()
        self.heads=heads
        self.spatial=spatial
        self.pre=nn.RMSNorm(width,eps=1.e-6)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.q=nn.RMSNorm(width//heads,eps=1.e-6)
        self.k=nn.RMSNorm(width//heads,eps=1.e-6)
        self.out=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.RMSNorm(width,eps=1.e-6),nn.Linear(width,4*width),
                              nn.GELU(),nn.Linear(4*width,width))
        self.gain=nn.Parameter(torch.full((2,width),.075))

    def forward(self,x,c,s):
        b,t,d=x.shape
        u=self.qkv(self.pre(x)).reshape(b,t,3,self.heads,d//self.heads)
        q,k,v=u.permute(2,0,3,1,4).unbind(0)
        q=rotate(self.q(q),c,s)
        k=rotate(self.k(k),c,s)
        if self.spatial:
            z=F.scaled_dot_product_attention(q,k,v)
        else:
            z=F.gelu(q)*k+v
        z=z.transpose(1,2).reshape(b,t,d)
        x=x+self.gain[0]*self.out(z)
        return x+self.gain[1]*self.ff(x)


class MiddleViT(nn.Module):
    def __init__(self,h=4,w=8,width=48,heads=3,passes=3,spatial=True):
        super().__init__()
        if passes<1:
            raise ValueError("Expected one or more passes through the middle")
        self.passes=passes
        self.blocks=nn.ModuleList([Block(width,heads,spatial) for _ in range(6)])
        self.registers=nn.Parameter(.03*torch.randn(1,4,width))
        phase=torch.cat((grid_angles(h,w,width//heads,100.),
                         grid_angles(2,2,width//heads,10000.)))
        self.register_buffer("cos",phase.cos()[None,None],persistent=False)
        self.register_buffer("sin",phase.sin()[None,None],persistent=False)

    def forward(self,x):
        """Repetition is spatial within one exposure. No state crosses flights."""
        x=torch.cat((x,self.registers.expand(len(x),-1,-1)),1)
        c,s=self.cos.to(x),self.sin.to(x)
        x=self.blocks[0](x,c,s)
        for _ in range(self.passes):
            for i in range(1,5):
                x=self.blocks[i](x,c,s)
        return self.blocks[-1](x,c,s)[:,:-4]
