"""Retry difficult sphere intersections from several nearby directions.

All candidates operate on the same already-observed history. The alternatives
change only the proposal used for the nonlinear solve. Their real drives
are computed from the original incoming mixture, followed by an ordinary
network evaluation. A failed command is always reported by the outer audit.
"""
import torch

from .governor import Controlled,DRIVEN,signals
from .trajectory import Trajectory,fit_camera


class Continuation(Trajectory):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.idx=[k-1 for k in DRIVEN]
        self.goal=self.point[self.idx]
        self.unit=self.scale[self.idx]
        self.episodes=0
        self.retries=0
        self.roundoff=0

    def cost(self,hist,wanted,b,m,f):
        values=signals(hist,wanted,b,m,f)
        return ((values-self.goal)/self.unit).abs().amax(-1)

    def candidate(self,history,b0,h,f,m,shift):
        # The first and last layer are affine in the drive at fixed history.
        # Moving both proposal and proposal input preserves their relation.
        proposal=h+shift
        first=f+shift@self.inv2.T
        target=self.select(history,proposal,first)
        change=(target-h)@self.inv2.T
        mixed=m+change@self.inv1.T
        b=fit_camera(b0,target,history[:,-1].double(),mixed,self.align,self.past,self.ratio)
        score=self.cost(history.double(),target,b,mixed,f+change)
        return target,b,mixed,score

    def best(self,history,b0,h,f,m):
        best=self.candidate(history,b0,h,f,m,torch.zeros_like(h))
        self.episodes+=len(h)
        for j,amplitude in enumerate((.04,.15,.44)):
            missed=best[-1]>3.e-6
            if not missed.any():
                break
            self.retries+=int(missed.sum())
            # Deterministic, seed-free directions, the same for each member
            # of the batch. Select the closest feasible perturbation.
            z=h[missed]
            residual=z-history[missed,-1]
            r=residual.norm(dim=-1,keepdim=True)
            pieces=[]
            for move in (1,17,43):
                shift=residual.roll(move+5*j,-1)
                shift=shift/shift.norm(dim=-1,keepdim=True).clamp_min(1.e-10)
                pieces.extend([amplitude*shift*r,-amplitude*shift*r])
            shifts=torch.stack(pieces,dim=1)
            n,k=shifts.shape[:2]
            pack=lambda v:v[missed].repeat_interleave(k,dim=0)
            y,drive,mix,e=self.candidate(pack(history),pack(b0),pack(h),pack(f),pack(m),
                                        shifts.flatten(0,1))
            e=e.reshape(n,k)
            distance=(y.reshape(n,k,-1)-z[:,None]).norm(dim=-1)
            cost=torch.where(e<=3.e-6,distance/(1.+distance),1.+e)
            good=cost.argmin(-1)
            where=torch.arange(n,device=z.device)*k+good
            better=e.flatten()[where]<best[-1][missed]
            take=missed.nonzero(as_tuple=True)[0][better]
            for old,new in zip(best,(y,drive,mix,e.flatten())):
                old[take]=new[where[better]]
        return best[:3]

    @torch.no_grad()
    def step(self,x,state,return_attn=False,*,arrival=None):
        if state.history.size(1)<7:
            return super().step(x,state,return_attn,arrival=arrival)
        if x.size(1)!=1:
            raise ValueError("Only the current exposure may enter")
        model=self.model
        raw=model.encode_inputs(x,pos_offset=state.trunk.step_idx)
        if arrival is not None:
            raw=raw+arrival
        pre=model.step_encoded(x,raw,state.trunk,False)
        h,f,m=[pre[2][k][:,0].double() for k in ("h_src","h_in","h_dest")]
        target,b,mixed=self.best(state.history,raw[:,0].double(),h,f,m)
        b=b.to(raw)[:,None]
        gate=self.gate(b,state.trunk.z_prev_s)[0]
        command=mixed[:,None].to(raw)-gate

        def apply(u):
            y,trunk,info=model.step_driven(x,b,state.trunk,return_attn,gate_drive=u)
            v=[info[k][:,0] for k in ("h_src","h_bu","h_dest","h_in")]
            err=self.cost(state.history,*v)
            return (y,trunk,info),err

        result,err=apply(command)
        # Iterative refinement of the actual command, never of stored states.
        # Each candidate is applied to the same pre-query state.
        impulse=(target-result[2]["h_src"][:,0])
        original=command.clone()
        for j,weight in enumerate((1.,.5,1.5,-.5)):
            active=(err>8.0e-6)&(err<.0001)
            if not active.any():
                break
            change=((impulse@self.inv2.T)@self.inv1.T)[:,None]
            proposal=(original.double()+weight*change).to(raw)
            new=torch.where(active[:,None,None],proposal,command)
            _,candidate=apply(new)
            improved=active&(candidate<err)
            if improved.any():
                self.roundoff+=int(improved.sum())
                command=torch.where(improved[:,None,None],new,command)
                result,err=apply(command)
        y,trunk,info=result
        gap=(info["h_src"][:,0]-target).abs().amax(-1)
        if not torch.isfinite(y).all() or gap.max()>2.e-4:
            raise ArithmeticError("Non-finite prediction or mismatched action")
        norm=raw[:,0].norm(dim=-1).clamp_min(1.e-8)
        top=(b-raw)[:,0].norm(dim=-1)/norm
        mid=command[:,0].norm(dim=-1)/norm
        info.update(intervention=torch.hypot(top,mid),gate_action=mid,visual_action=top,
                    target_error=gap,original_drive=raw,original_hidden=pre[2]["h_src"],
                    original_prediction=pre[0])
        hist=torch.cat((state.history[:,-6:],info["h_src"]),1)
        return y,Controlled(trunk,hist,info["h_in"]),info
