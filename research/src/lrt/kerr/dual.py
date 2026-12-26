"""Minimum-norm control using two genuine inputs to the recurrent trunk.

One innovation perturbs the visual packet after encoding. A second additive
input joins it just after the delayed feedback gate and before the first
temporal layer. All weights remain frozen. Neither layer can be skipped.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from .governor import Controlled
from .levelset import LevelSet,Projection


@dataclass(frozen=True)
class DualPlan(Projection):
    leverage: float = 1.
    safeguard: float = 0.
    independent: bool = False


class DualDrive(LevelSet):
    def __init__(self,model,point,scales,settings=DualPlan()):
        if not 0.<settings.leverage<=1. or settings.safeguard<0.:
            raise ValueError("Expected a positive, bounded second drive and nonnegative safeguard")
        super().__init__(model,point,scales,settings)
        self.leverage=settings.leverage
        if settings.safeguard:
            # Fixed after burn. Protect the first six directions where a
            # small correction is amplified most in the next hidden vector.
            self.guards=torch.linalg.svd(self.w2@self.w1).U[:,:6].T.contiguous()
            self.size+=len(self.guards)
            self.eye=torch.eye(self.size,dtype=self.w1.dtype,device=self.w1.device)

    def residual(self,param,hist,mix0,first0,src0):
        b,aux=param.chunk(2,-1)
        if self.settings.independent:
            mixed=mix0+self.leverage*aux
        else:
            mixed=self.gate(b,hist[...,-1,:])[0]+self.leverage*aux
        first=first0+F.linear(mixed-mix0,self.w1)
        h=src0+F.linear(first-first0,self.w2)
        cost=[(self.subset(hist,h,b,mixed,first)-self.goal)/self.units]
        if self.settings.keep_pose:
            cost.append(self.settings.keep_pose*(self._pose(h)-self._pose(src0))*self.pose_weight)
        if self.settings.safeguard:
            cost.append(self.settings.safeguard*F.linear(h-src0,self.guards))
        return torch.cat(cost,-1)

    @torch.no_grad()
    def step(self,x,state,return_attn=False,*,arrival=None):
        if x.size(1)!=1:
            raise ValueError("Supply one live query")
        m=self.model
        b=m.encode_inputs(x,pos_offset=state.trunk.step_idx)
        if arrival is not None:
            if arrival.shape!=b.shape:
                raise ValueError("Mismatched outcome correction")
            b=b+arrival
        raw=m.step_encoded(x,b,state.trunk,return_attn)
        y,trunk,info=raw
        observed=state.history
        aux=torch.zeros_like(b)
        if observed.size(1)>=getattr(self,"minimum_history",7) and self.settings.steps and self.settings.limit:
            u=torch.cat((b[:,0],aux[:,0]),-1)
            w=self.correction(u,observed,info["h_dest"][:,0],info["h_in"][:,0],
                             info["h_src"][:,0])
            chosen,command=w.chunk(2,-1)
            aux=command[:,None]*self.leverage
            if self.settings.independent:
                # Coordinates are the changes in the pre- and post-gate
                # activations. Convert back to the actual additive command.
                # The gate and two layers are then executed from scratch.
                previous=state.trunk.z_prev_s
                current=chosen[:,None] if previous is None else self.gate(chosen[:,None],previous)[0]
                aux=info["h_dest"]+aux-current
            y,trunk,info=m.step_driven(x,chosen[:,None],state.trunk,return_attn,gate_drive=aux)
        denom=b[:,0].norm(dim=-1).clamp_min(1.e-9)
        top=(info["h_bu"]-b)[:,0].norm(dim=-1)/denom
        mid=aux[:,0].norm(dim=-1)/denom
        info["gate_action"]=mid
        info["visual_action"]=top
        info["intervention"]=torch.hypot(top,mid)
        info["original_drive"]=b
        info["original_hidden"]=raw[2]["h_src"]
        info["original_prediction"]=raw[0]
        hist=torch.cat((observed[:,-6:],info["h_src"]),1)
        return y,Controlled(trunk,hist,info["h_in"]),info
