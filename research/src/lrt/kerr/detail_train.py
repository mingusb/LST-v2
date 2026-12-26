"""Train and score the full-raster decoder on disjoint simulation windows."""

from dataclasses import dataclass,asdict
from pathlib import Path
from time import perf_counter
import math
import json

import numpy as np
import torch
from torch.nn import functional as F

from .detail import NativeDecoder, fingerprint, load_detail, resize
from .detail_data import load_segments,features
from .native import transport
from .training import dump,load_net
from .live import activate,control_id


@dataclass(frozen=True)
class Options:
    seed: int=1805
    steps: int=1800
    batch: int=4
    lr: float=.0014
    ablation: str="full"
    limit: int=0
    graph: bool=True
    resident: bool=False
    width: int=512
    init: str=""


class Clips:
    """Unroll triples (previous, current, target) strictly within segments."""
    def __init__(self,folder,model,device,limit=None,resident=False,*,active=None):
        pixels,context,self.windows=load_segments(folder,limit=limit)
        self.features=features(model,pixels,context,device,active=active)
        self.device=device
        self.T=pixels.size(1)
        self.m=self.T-2
        self.size=len(pixels)*self.m
        self.pixels=pixels.flatten(0,1).to(device) if resident else pixels.flatten(0,1)
        self.shape=pixels.shape[2:4]
        if not all(len(v)==self.size for v in self.features):
            raise ValueError("Feature and raster time axes disagree")

    def sample(self,index):
        """CPU indices allow loading large clips without GPU residency."""
        start=index//self.m*self.T+index%self.m
        ix=start[:,None]+torch.arange(3)[None]
        p=self.pixels.index_select(0,ix.flatten().to(self.pixels.device))
        images=p.to(self.device,non_blocking=True).view(len(ix),3,*self.shape,3).permute(0,1,4,2,3)
        previous,current,target=images.unbind(1)
        k=index.to(self.device)
        return (previous,current,*(v.index_select(0,k) for v in self.features),target)


def rgb(a):
    return (a.float()/255.).contiguous(memory_format=torch.channels_last)


def objective(net,inputs):
    p,c,flow,fill,context,t=inputs
    return net.loss(rgb(p),rgb(c),flow,fill,context,rgb(t))


class Graph:
    def __init__(self,net,sample,capture):
        self.net=net
        self.parameters=tuple(net.parameters())
        self.graph=None
        if not capture:
            return
        self.inputs=tuple(x.clone() for x in sample)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step(self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.results=self.step(self.inputs)

    def step(self,sample):
        loss,pixel=objective(self.net,sample)
        grads=torch.autograd.grad(loss,self.parameters)
        return loss.detach(),pixel.detach(),grads

    def __call__(self,sample):
        if self.graph is None:
            loss,pixel,grads=self.step(sample)
        else:
            for dst,src in zip(self.inputs,sample):
                dst.copy_(src)
            self.graph.replay()
            loss,pixel,grads=self.results
        for p,g in zip(self.parameters,grads):
            p.grad=g
        return loss,pixel


def scores(rgb,target):
    """Display-space error and luminance SSIM with a 7 by 7 box window."""
    diff=rgb-target
    z=diff.abs().mean((1,2,3))
    edge=.5*(diff.diff(dim=2).abs().mean((1,2,3))+diff.diff(dim=3).abs().mean((1,2,3)))
    def lum(image):
        return image[:,0:1]*.2126+image[:,1:2]*.7152+image[:,2:3]*.0722
    x,y=lum(rgb),lum(target)
    def box(a):
        return F.avg_pool2d(a,7,1)
    a,b=box(x),box(y)
    cov=box(x*y)-a*b
    total=box(x*x+y*y)-a*a-b*b
    ssim=(2*a*b+.0001)*(2*cov+.0009)/((a*a+b*b+.0001)*(total+.0009))
    return torch.stack((z,diff.square().mean((1,2,3)),edge,ssim.mean((1,2,3))),-1)


@torch.no_grad()
def evaluate(net,data,batch=4,limit=None,folder=None):
    net.eval()
    out=[]
    for index in torch.arange(min(data.size,limit or data.size)).split(batch):
        p,c,field,fill,h,t=data.sample(index)
        p,c,t=rgb(p),rgb(c),rgb(t)
        prediction=net(p,c,field,fill,h)
        base=transport(c,field,fill)
        small=transport(shrink_current(c),field,fill,mask_tiles=True)
        estimates=(prediction,base,c,resize(small,t.shape[-2:]))
        out.append(torch.stack([scores(v,t) for v in estimates],1))
    results=torch.cat(out,0).cpu().numpy()
    methods=["native","motion","hold","resized"]
    metrics=["mae","mse","edge_mae","ssim"]
    if not np.isfinite(results).all():
        raise ArithmeticError("Nonfinite native forecast")
    if folder is not None:
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/"scores.npz",scores=results,methods=methods,metrics=metrics,
                            source=[x["source"] for x in data.windows],
                            flight=[x["index"] for x in data.windows],
                            start=[x["first"] for x in data.windows])
    means={name:{k:float(z) for k,z in zip(metrics,v)} for name,v in
           zip(methods,results.mean(0,dtype=np.float64))}
    if folder is not None:
        dump(folder/"metrics.json",dict(comparisons=means,targets=len(results),windows=len(data.windows)))
    net.train()
    return means


def shrink_current(x):
    return F.interpolate(x,size=(32,64),mode="area")


def fit(base,folder,root,cfg,device,*,controller=None):
    start=perf_counter()
    folder=Path(folder)
    root=Path(root)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"training.json").exists():
        info=json.loads((folder/"training.json").read_text())
        if (info["base_sha256"]!=fingerprint(base) or info["settings"]!=asdict(cfg)
            or info.get("controller_sha256")!=control_id(controller)):
            raise ValueError("Mismatched native decoder training settings")
        print(f"Reusing {folder}")
        return
    def log(msg):
        print(f"{perf_counter()-start:.1f}s | {msg}",flush=True)
    model,setup=load_net(base,device)
    log("Extracting recurrent features without updating the base model")
    active=activate(base,controller,device=device)
    cid=control_id(controller)
    train=Clips(root/f"train_{cfg.width}",model,device,cfg.limit or None,cfg.resident,active=active)
    val=Clips(root/f"dev_{cfg.width}",model,device,active=active)
    del model,active
    torch.manual_seed(cfg.seed)
    gen=torch.Generator().manual_seed(cfg.seed+1)
    gpu=torch.device(device).type=="cuda"
    if cfg.init:
        net=load_detail(cfg.init,device,base,controller=controller).train()
        if net.ablation!=cfg.ablation:
            raise ValueError("Inconsistent decoder variant")
    else:
        net=NativeDecoder(setup.width,cfg.ablation).to(device=device,memory_format=torch.channels_last)
    nparam=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=cfg.lr,fused=gpu,weight_decay=.003)
    log(f"{nparam:,} parameters, {train.size} triples")
    graph=Graph(net,train.sample(torch.arange(cfg.batch)),cfg.graph and gpu)
    history=[]
    progress=[]
    for i in range(1,cfg.steps+1):
        warm=min(80,max(2,cfg.steps//10))
        lr=cfg.lr*min(1.,i/warm)*(.12+.44*(1+math.cos(math.pi*max(0,i-warm)/max(cfg.steps-warm,1))))
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        batch=train.sample(torch.randint(train.size,(cfg.batch,),generator=gen))
        objective,mae=graph(batch)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        progress.append(torch.stack((objective,mae,norm)))
        if i%100==0 or i in (1,10,cfg.steps):
            metrics=torch.stack(progress).mean(0).tolist()
            progress=[]
            if not all(math.isfinite(x) for x in metrics):
                raise ArithmeticError(metrics)
            history.append(dict(step=i,loss=metrics[0],mae=metrics[1],norm=metrics[2],lr=lr))
            log(f"step {i}/{cfg.steps} | loss {metrics[0]:.5f} | MAE {metrics[1]:.5f}")
        if i%500==0 or i==cfg.steps:
            report=evaluate(net,val,min(4,cfg.batch),limit=None if i==cfg.steps else 48,
                            folder=folder/"dev" if i==cfg.steps else None)
            history[-1]["dev"]=report
            log("development MAE "+", ".join(f"{k} {d['mae']:.5f}" for k,d in report.items()))
            ck=dict(weights=net.state_dict(),base_sha256=fingerprint(base),controller_sha256=cid,step=i,
                    width=setup.width,ablation=cfg.ablation)
            torch.save(ck,folder/"detail.tmp")
            (folder/"detail.tmp").replace(folder/"detail.pt")
    dump(folder/"training.json",dict(history=history,settings=asdict(cfg),seconds=perf_counter()-start,
          parameters=nparam,base=str(base),base_sha256=fingerprint(base),train_triples=train.size,
          controller_sha256=cid,controller=str(controller) if controller else None))
