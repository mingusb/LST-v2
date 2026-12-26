"""LRT-conditioned multiscale neural motion and native RGB correction.

A learned field is refined against the previous two exposures. No frames
after t are parameters of the forward method. Neither Kerr coordinates nor
a generator of synthetic light are used at prediction time.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .native import displaced,grid,lift_fields


def resize(x,size):
    if tuple(x.shape[-2:])==tuple(size):
        return x
    return F.interpolate(x,size=size,mode="bilinear",align_corners=False)


def shrink(x,size):
    if tuple(x.shape[-2:])==tuple(size):
        return x
    return F.interpolate(x,size=size,mode="area")


def final_conv(inputs,outputs):
    layer=nn.Conv2d(inputs,outputs,3,padding=1)
    nn.init.normal_(layer.weight,std=.001)
    nn.init.zeros_(layer.bias)
    return layer


class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.fn=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,c,3,padding=1))

    def forward(self,x):
        return x+.5*self.fn(x)


class Refine(nn.Module):
    def __init__(self,c,depth):
        super().__init__()
        # Six 3-vectors, four field channels, a grid and eight global features.
        self.net=nn.Sequential(nn.Conv2d(32,c,3,padding=1),nn.SiLU(),
                     *[Residual(c) for i in range(depth)],nn.SiLU(),final_conv(c,4))

    def forward(self,current,previous,state,proposal,context):
        h,w=current.shape[-2:]
        base=grid(h,w,current.device,current.dtype)
        projected=displaced(torch.cat((current,previous),1),state[:,:2],base,"border")
        left,right=projected.chunk(2,1)
        location=base.permute(2,0,1)[None].expand(len(current),-1,-1,-1)
        inputs=torch.cat((current*2.,previous*2.,left*2.,right*2.,
                    (current-right)*3.,proposal*2.,state,location,
                    context[...,None,None].expand(-1,-1,h,w)),1)
        return self.net(inputs)


class NativeDecoder(nn.Module):
    """A learned residual pyramid with a final convolution at camera resolution."""
    def __init__(self,width,ablation="full"):
        super().__init__()
        self.width=width
        self.ablation=ablation
        self.project=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,8),nn.Tanh())
        self.stages=nn.ModuleList([Refine(40,3),Refine(32,2),Refine(24,1)])
        # 3 current + 3 warped + 3 previous warped + 3 fill + 3 difference +
        # confidence, gain, visibility and 2 velocity channels.
        self.local=nn.Sequential(nn.Conv2d(20,16,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(16,16,3,padding=1),nn.SiLU(),final_conv(16,6))

    def forward(self,previous,current,field,proposal,hidden,aux=False,limb=None,sky=False,return_flow=False):
        if self.ablation=="no_previous":
            previous=current
        if self.ablation=="no_lrt":
            field=field*0.
            hidden=hidden*0.
            proposal=shrink(current,(32,64))
        latent=self.project(hidden)
        v,g,b=lift_fields(field,(32,64))
        state=torch.cat((v,g,b),1)
        levels=[]
        # The flow is measured in low-resolution pixel units at every scale.
        # Each stage estimates a progressively smaller residual.
        for i,(h,extent) in enumerate(((32,2.6),(64,1.),(128,.45))):
            shape=(h,2*h)
            c,p=shrink(current,shape),shrink(previous,shape)
            state=resize(state,shape)
            update=self.stages[i](c,p,state,resize(proposal,shape),latent)
            delta=torch.cat((extent*update[:,:2].tanh(),1.2*update[:,2:3].tanh(),
                             .18*update[:,3:4].tanh()),1)
            state=state+delta
            if aux:
                levels.append((displaced(p,state[:,:2],padding="border"),c))
        h,w=current.shape[-2:]
        base=grid(h,w,current.device,current.dtype)
        u=resize(state,(h,w))
        v,gate,gain=u[:,:2],u[:,2:3],u[:,3:4]
        projected=displaced(torch.cat((current,previous,torch.ones_like(current[:,:1])),1),v,base)
        valid=projected[:,6:7].clamp(0,1)
        warped=projected[:,:3]/valid.clamp_min(.05)
        prev_warped=projected[:,3:6]/valid.clamp_min(.05)
        fill=resize(proposal,(h,w))
        local=self.local(torch.cat((current,warped,prev_warped,fill,(current-prev_warped)*3.,
                                    gate,gain,valid,v),1))
        # Last correction is bounded in *native* pixels. It can align a fine
        # filament without translating the entire image to reduce a local loss.
        v=v+(1.45*64./w)*local[:,:2].tanh()
        if limb is not None:
            from .limb import constrain_motion
            v,confidence=constrain_motion(v,base,current,limb)
            local=local*(1.-confidence)
            gate=gate+confidence*6.
            gain=gain*(1.-.7*confidence)
        projected=displaced(torch.cat((current,torch.ones_like(current[:,:1])),1),v,base)
        valid=projected[:,3:4].clamp(0,1)
        warped=projected[:,:3]/valid.clamp_min(.05)
        weight=valid*(gate+2.*local[:,2:3].tanh()).sigmoid()
        prediction=torch.lerp(fill,warped*(1.+gain.clamp(-.6,.6)),weight)
        prediction=(prediction+.10*local[:,3:].tanh()).clamp(0.,1.)
        if sky=="phase":
            from .stars import align_sky
            prediction=align_sky(previous,current,prediction,v,base)
        elif sky:
            from .stars import carry_sky
            prediction=carry_sky(current,prediction,v,base)
        if return_flow:
            return prediction,v
        if aux:
            return prediction,levels,state
        return prediction

    def loss(self,previous,current,field,proposal,hidden,target):
        prediction,levels,state=self(previous,current,field,proposal,hidden,aux=True)
        diff=prediction-target
        pixel=diff.abs().mean()
        grad=diff.diff(dim=2).abs().mean()+diff.diff(dim=3).abs().mean()
        pooled=F.avg_pool2d(diff,4,4).abs().mean()
        # Align the preceding pair without requiring optical-flow labels.
        history=sum((x-y).abs().mean() for x,y in levels)/len(levels)
        flow=state[:,:2]
        tv=flow.diff(dim=2).abs().mean()+flow.diff(dim=3).abs().mean()
        total=pixel+.75*diff.square().mean()+.22*grad+.14*pooled+.08*history+.003*tv
        return total,pixel


def fingerprint(folder):
    return hashlib.sha256((Path(folder)/"model.pt").read_bytes()).hexdigest()


def load_detail(source,device,model_folder=None,*,controller=None):
    d=torch.load(source,map_location="cpu",weights_only=True)
    if model_folder is not None and d["base_sha256"]!=fingerprint(model_folder):
        raise ValueError("This native decoder was trained with a different LRT checkpoint")
    from .live import control_id
    if d.get("controller_sha256")!=control_id(controller):
        raise ValueError("This decoder was trained under a different feedback law")
    model=NativeDecoder(d["width"],d["ablation"])
    model.load_state_dict(d["weights"])
    return model.eval().to(device=device,memory_format=torch.channels_last)
