"""Experimental causal regulation of the visual drive during deployment.

This is an external controller for a frozen, delayed LRT. It can change
only the vector between the encoder and the temporal layers. It accepts
the current packet and the LRT's already observed past. It never changes
weights, scores or references, and it has no access to the next exposure.

The conventional local probes condition on the chosen drive and caches.
The whole controlled system also depends on seven preceding hidden states.
Remeasure sensitivity with this memory and the controller in the loop.
"""
from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.func import jacrev,vmap

from ..model import InferenceState
from .lagged import LaggedBlock,AffineFeedback


# The other rows depend solely on the operators, attention already determined
# by past keys, or the unknown outcome. Row 11 follows automatically from
# hidden variance and the depth spectrum when the variance branch is fixed.
DRIVEN=(10,16,17,24,25,26,27,28,29,30,31,35,36,41,42,45,47,48)


@dataclass(frozen=True)
class Settings:
    strength: float = .20   # regularization on squared distance to raw encoder
    limit: float = .22       # bound on norm of intervention / original norm
    steps: int = 5
    damping: float = .035
    keep_pose: float = 0.


@dataclass
class Controlled:
    trunk: InferenceState
    history: Tensor
    previous_input: Optional[Tensor]


def signals(history,h,drive,mixed,layer_input,eps=1.e-5):
    """The 18 endogenous values that today's visual drive can change.

    Use ordinary derivatives through the empirical channel variance and
    quantile floor. The historical training objective stops those derivatives.
    The values of the measurements are the same in both cases.
    """
    d=h.size(-1)
    hist=torch.cat((history,h.unsqueeze(-2)),-2)
    prev,older=history[...,-1,:],history[...,-2,:]
    norm2=lambda v:v.square().sum(-1)
    length=lambda v:(norm2(v)+eps).sqrt()
    c=h-h.mean(-1,keepdim=True)
    var=h.var(-1,unbiased=False)+eps
    prior=prev.var(-1,unbiased=False)+eps
    diff=h-prev
    before=prev-older
    scales=hist.var(-2,unbiased=False)+eps
    v=((diff.square()/(scales+eps)).mean(-1)+.5*((var-prior)/(var+eps)).square()+eps).sqrt()
    logprod=((c.square()/(var[...,None]+eps)+.001).log().mean(-1)+1.27036).clamp(-3.,3.).exp()
    quant=.10*(d-1)
    j=int(quant)
    s=c.abs().sort(-1).values
    floor=(1.-(quant-j))*s[...,j]+(quant-j)*s[...,j+1]+.001
    hill=1.+1./(((c.abs()+eps)/floor[...,None]).log().clamp_min(0.).mean(-1)+.1)
    rel=hist-hist.mean(-2,keepdim=True)
    r=length(rel)
    branch=r[...,-1]/(r[...,-2]+eps)
    def lag(i):
        return F.cosine_similarity(rel[...,i:,:],rel[...,:-i,:],dim=-1).mean(-1)
    decay=lag(4)/(lag(1).abs()+.1)
    kurt=(c.pow(4)/(var.square()[...,None]+eps)).mean(-1)-3.
    energy=torch.fft.rfft(c,dim=-1).abs().square()+eps
    q=energy/energy.sum(-1,keepdim=True)
    entropy=-(q*q.log()).sum(-1)/math.log(q.shape[-1])
    spread=r.std(-1,unbiased=False)/(r.mean(-1)+eps)
    jerk=length(h-2.*prev+older)/(length(diff)+.001)
    storage=((rel[...,-1,:]*rel[...,-2,:]).sum(-1)/(r[...,-1]*r[...,-2]+eps)).square()
    step=length(h-layer_input)/length(layer_input)
    drive_alignment=F.cosine_similarity(drive,h,dim=-1)
    feedback_alignment=F.cosine_similarity(drive,prev,dim=-1).abs()
    innovation=torch.linalg.vector_norm(mixed-drive,dim=-1)/length(drive)
    goal=d/(2.*math.pi*math.e)
    turn=(diff*before).sum(-1)/(norm2(diff)*norm2(before)+eps**2).sqrt()
    return torch.stack([v,logprod,hill,norm2(diff)/(2.*d*var+eps),branch,decay,
        kurt.clamp(-3.,20.),entropy,spread,jerk,storage,step,drive_alignment,
        feedback_alignment,innovation,(var-goal).abs()/goal,
        turn.clamp(-.999,.999).acos()/math.pi,scales.std(-1,unbiased=False)/(scales.mean(-1)+eps)],-1)


class Governor:
    """Regularized Gauss–Newton with per-example trust regions and line search."""
    def __init__(self,model,point,scale,settings=Settings()):
        if (model.training or len(model.layers)!=2 or not isinstance(model.recirc_gate,AffineFeedback)
            or not all(isinstance(l,LaggedBlock) for l in model.layers) or not model.matched_probes):
            raise ValueError("An evaluation-mode affine delayed model is required")
        if (settings.damping<=0. or settings.strength<0. or not 0.<=settings.limit<=1.
                or settings.steps<0 or settings.keep_pose<0.):
            raise ValueError("Invalid correction settings")
        self.model=model
        self.settings=settings
        self.w1,self.w2=(l.direct.weight.detach() for l in model.layers)
        self.gate=model.recirc_gate
        indices=[i-1 for i in DRIVEN]
        self.point=torch.as_tensor(point,device=self.w1.device,dtype=self.w1.dtype)[indices]
        self.scale=torch.as_tensor(scale,device=self.w1.device,dtype=self.w1.dtype)[indices]
        if (not (self.scale>0.).all() or not torch.isfinite(self.point).all()
                or not torch.isfinite(self.scale).all()):
            raise ValueError("A fixed, finite calibration is required")
        self.rates=self.w1.new_tensor([1.,.5,.25,.125,0.])
        self.size=len(DRIVEN)
        if settings.keep_pose:
            from .sensors import POSE
            self.size+=POSE
            self.pose_weight=self.w1.new_tensor([1.5,1.,2.,2.,.25,.25,.25,.25,.8,1.,1.,.2])
        self.eye=torch.eye(self.size,dtype=self.w1.dtype,device=self.w1.device)
        self.grad=vmap(jacrev(self._one,has_aux=True))

    def initial(self,batch):
        return Controlled(self.model.init_state(batch,device=self.w1.device),
                          self.w1.new_empty(batch,0,self.model.d_model),None)

    def _pose(self,h):
        from .sensors import POSE
        x=self.model.ln_f(h)
        # Only the immutable base proposal may affect the control action.
        # The additional post-burn pose readout remains strictly downstream.
        return self.model.unembed(x)[...,:POSE]

    def residual(self,b,hist,mix0,first0,src0):
        # Cache content is independent of today's input in this architecture.
        # Therefore these affine increments reproduce both actual layers.
        mixed=self.gate(b,hist[...,-1,:])[0]
        first=first0+F.linear(mixed-mix0,self.w1)
        h=src0+F.linear(first-first0,self.w2)
        measured=signals(hist,h,b,mixed,first)
        error=(measured-self.point)/self.scale
        if self.settings.keep_pose:
            pose=(self._pose(h)-self._pose(src0))*self.pose_weight
            error=torch.cat((error,self.settings.keep_pose*pose),-1)
        return error

    def _one(self,*args):
        err=self.residual(*args)
        return err,err

    def _cost(self,e,shift):
        return e.square().sum(-1)+self.settings.strength*shift.square().sum(-1)

    def trial_shifts(self,delta,move,J,e,radius):
        query=delta[:,None,:]-self.rates[:,None]*move[:,None,:]
        norm=torch.linalg.vector_norm(query,dim=-1,keepdim=True).clamp_min(1.e-10)
        return query*(radius[:,None,:]/norm).clamp_max(1.)

    @torch.no_grad()
    def correction(self,original,hist,mix,first,src):
        """One action per camera. Trials never advance the cache."""
        pars=(hist,mix,first,src)
        cfg=self.settings
        radius=cfg.limit*torch.linalg.vector_norm(original,dim=-1,keepdim=True)
        reg=cfg.strength+cfg.damping
        b=original
        # A vectorized line search includes zero intervention at the first
        # iteration and the last accepted action at every subsequent update.
        expanded=tuple(t.unsqueeze(1).expand(-1,len(self.rates),*t.shape[1:]) for t in pars)
        for j in range(cfg.steps):
            J,e=self.grad(b,*pars)
            delta=b-original
            p=delta*(cfg.strength/reg)
            rhs=e[...,None]-J@p[...,None]
            system=J@J.transpose(-2,-1)+reg*self.eye
            v=torch.linalg.solve_ex(system,rhs)[0]
            move=p+(J.transpose(-2,-1)@v).squeeze(-1)
            query=self.trial_shifts(delta,move,J,e,radius)
            candidates=original[:,None,:]+query
            costs=self._cost(self.residual(candidates,*expanded),query)
            k=costs.argmin(-1)
            b=candidates.gather(1,k[:,None,None].expand(-1,1,original.size(1))).squeeze(1)
        return b

    @torch.no_grad()
    def step(self,x,state,return_attn=False,*,arrival=None):
        if x.size(1)!=1:
            raise ValueError("The controller accepts only the current camera packet")
        m=self.model
        original=m.encode_inputs(x,pos_offset=state.trunk.step_idx)
        if arrival is not None:
            if arrival.shape!=original.shape:
                raise ValueError("Incompatible settling correction")
            original=original+arrival
        raw=m.step_encoded(x,original,state.trunk,return_attn)
        y,trunk,info=raw
        observed=state.history
        if observed.size(1)==7 and self.settings.steps and self.settings.limit:
            b=self.correction(original[:,0],observed,info["h_dest"][:,0],info["h_in"][:,0],
                              info["h_src"][:,0])
            y,trunk,info=m.step_encoded(x,b[:,None],state.trunk,return_attn)
        action=info["h_bu"]-original
        denom=torch.linalg.vector_norm(original[:,0],dim=-1).clamp_min(1.e-8)
        info["intervention"]=torch.linalg.vector_norm(action[:,0],dim=-1)/denom
        info["original_drive"]=original
        info["original_hidden"]=raw[2]["h_src"]
        info["original_prediction"]=raw[0]
        hist=torch.cat((observed[:,-6:],info["h_src"]),1)
        return y,Controlled(trunk,hist,info["h_in"]),info


class GramMotion:
    """Reach a feasible constant-lag trajectory via an actual change in drive.

    With past keys held fixed, the two lagged layers are invertible affine
    maps in the instantaneous drive. Solve the gate and both layers in
    reverse to propose an action. Always run a new ordinary forward step.
    The new cache, output and history come entirely from this execution.
    """
    def __init__(self,model,reference,order=7,mean=0.):
        if (model.training or len(model.layers)!=2 or not isinstance(model.recirc_gate,AffineFeedback)
                or not all(isinstance(l,LaggedBlock) for l in model.layers) or not model.matched_probes):
            raise ValueError("An evaluation-mode affine delayed model is required")
        if order<0 or order>7 or model.d_model!=reference["width"]:
            raise ValueError("Check lag order and width")
        self.model=model
        self.ref=reference
        self.order=order
        self.mean=mean
        self.gate=model.recirc_gate
        weights=[l.direct.weight.detach().double() for l in model.layers]
        self.w1,self.w2=weights
        if max(float(torch.linalg.cond(w)) for w in weights)>200.:
            raise ArithmeticError("Badly conditioned temporal operators")
        self.inv1,self.inv2=map(torch.linalg.inv,weights)
        self.r=reference["radius"]
        self.c=self.w1.new_tensor(reference["lags"])
        self.identity=torch.eye(model.d_model,device=self.w1.device,dtype=self.w1.dtype)
        self._newton=vmap(jacrev(lambda b:b*self.gate.bottom(b).sigmoid()))

    def initial(self,batch):
        w=self.model.layers[0].direct.weight
        return Controlled(self.model.init_state(batch,device=w.device),
                          w.new_empty(batch,0,self.model.d_model),None)

    def basis(self,recent,proposal):
        """Separate a fixed parallel part from a free orthogonal direction."""
        center=lambda t:t-t.mean(-1,keepdim=True)
        x=center(proposal.double())
        k=min(recent.size(1),self.order)
        if not k:
            return torch.zeros_like(x),x,self.r,None
        h=center(recent[:,-k:].double())
        gram=h@h.transpose(-2,-1)
        inv=torch.linalg.solve(gram,h)
        target=self.c[1:k+1].flip(0)*self.r**2
        parallel=(target[None,None]@inv).squeeze(1)
        radius2=self.r**2-parallel.square().sum(-1,keepdim=True)
        if (radius2<=0.).any() or not torch.isfinite(radius2).all():
            raise ArithmeticError("Motion constraints lost their feasible intersection")
        tangent=x-((x[:,None,:]@inv.transpose(-2,-1))@h).squeeze(1)
        return parallel,tangent,radius2.sqrt(),(h,inv)

    def desired(self,history,h):
        parallel,tangent,offset,_=self.basis(history,h)
        if (tangent.norm(dim=-1)<1.e-9).any():
            raise ArithmeticError("The observation supplies no direction")
        return self.mean+parallel+offset*F.normalize(tangent,dim=-1)

    def invert(self,incoming,base,z):
        """Recover b with beta(b)*b + alpha*B*z = incoming."""
        if z is None:
            return incoming.to(base)
        fixed=self.gate.cap*self.gate.gain.sigmoid()*self.gate.feedback(z)
        target=incoming.to(base)-fixed
        b=base
        for _ in range(12):
            b=target/self.gate.bottom(b).sigmoid().clamp_min(1.e-5)
        err=b*self.gate.bottom(b).sigmoid()-target
        if err.abs().max()<=2.e-6:
            return b
        # Damped Newton fallback for a slowly contracting gate.
        for _ in range(6):
            j=self._newton(b)
            step=torch.linalg.solve(j.double(),err.double()[...,None]).squeeze(-1).to(b)
            cand=b[:,None,:]-step[:,None,:]*b.new_tensor([1.,.5,.25,.125,0.])[:,None]
            residual=cand*self.gate.bottom(cand).sigmoid()-target[:,None,:]
            i=residual.square().sum(-1).argmin(-1)
            idx=torch.arange(len(i),device=i.device)
            b,err=cand[idx,i],residual[idx,i]
            if err.abs().max()<=2.e-6:
                break
        if (err.abs().max()>1.e-4 or not b.isfinite().all()):
            raise ArithmeticError("Gate inversion did not converge")
        return b

    @torch.no_grad()
    def propose(self,base,h,initial_mix,history,delayed):
        wanted=self.desired(history,h[:,0])
        z=delayed[:,0] if delayed is not None else None
        incoming=initial_mix[:,0].double()
        delta=F.linear(F.linear(wanted-h[:,0],self.inv2),self.inv1)
        drive=self.invert(incoming+delta,base[:,0],z)
        return drive,wanted

    @torch.no_grad()
    def step(self,x,state,return_attn=False,*,arrival=None):
        if x.size(1)!=1:
            raise ValueError("Single packet only")
        model=self.model
        base=model.encode_inputs(x,pos_offset=state.trunk.step_idx)
        if arrival is not None:
            if arrival.shape!=base.shape:
                raise ValueError("Incompatible settling correction")
            base=base+arrival
        before=model.step_encoded(x,base,state.trunk,False)
        h=before[2]["h_src"][:,0]
        drive,wanted=self.propose(base,before[2]["h_src"],before[2]["h_dest"],state.history,state.trunk.z_prev_s)
        y,trunk,info=model.step_encoded(x,drive[:,None],state.trunk,return_attn)
        attained=info["h_src"][:,0]
        deviation=(attained-wanted).abs().amax(-1)
        if not torch.isfinite(y).all() or deviation.max()>2.e-4:
            raise ArithmeticError(f"Controlled forward pass did not reproduce trajectory {float(deviation.max())}")
        info["intervention"]=(drive-base[:,0]).norm(dim=-1)/base[:,0].norm(dim=-1).clamp_min(1.e-8)
        info["target_error"]=deviation
        info["original_drive"]=base
        info["original_hidden"]=h[:,None]
        info["original_prediction"]=before[0]
        hist=torch.cat((state.history[:,-6:],info["h_src"]),1)
        return y,Controlled(trunk,hist,info["h_in"]),info
