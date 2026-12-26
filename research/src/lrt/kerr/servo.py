"""Analytic, double precision corrections to the visual and mixed drives.

The original single precision network is rerun with the selected actions.
All reference values and metric evaluation code remain outside the solver.
"""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from ..objectives import path_rows
from .dual import DualDrive,DualPlan
from .governor import Governor
from .isometric import shape_rows
from .levelset import GROUPS


TARGETS={**GROUPS,
    # Control the independent motion rows. The fourth follows from the
    # geometry on consecutive steps and remains in the independent audit.
    "energy_turn":(24,27,28,35,36,41,42,45,47),
    "energy_jerk":(24,27,28,30,35,36,41,42,45),
    "opening":(16,27,28,45),
    "past_moments":(27,28,35,41,42,45),
    "past_spectrum":(28,35,41,42,45),
    "drive_moments":(27,28,35,36,42,45),
    "past_rolling":(27,28,35,41,42,45,48),
    "past_velocity":(10,27,28,35,41,42,45),
    "past_motion":(10,27,28,35,41,42,45,48),
    "size_hill":(16,17,27,28,35,42,45),
    "size_speed":(10,16,27,28,35,42,45),
    "size_roll":(16,27,28,35,42,45,48),
    "size_memory":(10,16,27,28,35,42,45,48),
    "size_energy":(16,24,27,28,35,42,45),
    "shape_energy":(16,24,27,28,35,36,41,42,45),
    "shape_speed":(10,16,27,28,35,36,41,42,45),
    "shape_roll":(16,27,28,35,36,41,42,45,48),
    "shape_memory":(10,16,27,28,35,36,41,42,45,48),
    "shape_turn":(16,24,27,28,35,36,41,42,45,47),
    "speed":(10,35,42,45),
    "vital":(16,27,28,35,41,42,45,48),
    "outgoing":(16,27,28,35,36,42,45,48),
    "hill_roll":(16,17,27,28,35,36,41,42,45,48),
    "hill_energy":(16,17,24,27,28,35,36,41,42,45),
    "hill_speed":(10,16,17,27,28,35,36,41,42,45),
    "hill_turn":(16,17,24,27,28,35,36,41,42,45,47),
    "hill_memory":(10,16,17,27,28,35,36,41,42,45,48),
}
for key,extra in {
    "velocity":(10,), "rolling":(48,), "energy":(24,), "branch":(25,), "decay":(26,),
    "shell":(29,), "jerk":(30,), "storage":(31,), "turn":(47,), "hill":(17,),
    "speed_roll":(10,48), "slope":(25,31), "orbit":(25,26,29,31),
    "energy_roll":(24,48), "energy_motion":(10,24,48), "turn_roll":(24,47,48),
    "speed_energy":(10,24), "spread_roll":(29,48), "ratio_roll":(25,48),
    "lag_roll":(26,48), "storage_roll":(31,48), "jerk_roll":(30,48),
    "bend_roll":(47,48), "lag_ratio_roll":(25,26,48), "slope_roll":(25,31,48),
    "lag_spread_roll":(26,29,48), "ratio_spread_roll":(25,29,48),
    "lag_ratio_spread":(25,26,29), "lag_ratio_spread_roll":(25,26,29,48),
    "ratio_speed_roll":(10,25,48), "lag_speed_roll":(10,26,48),
    "spread_speed_roll":(10,29,48), "full_speed_roll":(10,25,26,29,48),
    "track":(24,25,26,29,31,47), "steady":(10,24,25,26,29,31,47,48),
}.items():
    for base in ("moments","past_moments","shape_past","shape"):
        TARGETS.setdefault(base+"_"+key,tuple(sorted(TARGETS[base]+extra)))


@dataclass(frozen=True)
class ServoPlan(DualPlan):
    steps: int = 24
    independent: bool = True
    damping: float = 2.e-8
    leverage: float = .5
    limit: float = 1.


def direction(x,y):
    """Cosine and the derivatives with respect to the two arguments."""
    norm=lambda t:t.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
    nx,ny=norm(x),norm(y)
    a,b=x/nx,y/ny
    c=(a*b).sum(-1,keepdim=True)
    return c,(b-c*a)/nx,(a-c*b)/ny


def statistics(h,history,rows,gradient,eps=1.e-5):
    """Return the full Euclidean derivatives, including radial components."""
    d=h.size(-1)
    moments=tuple(j for j in rows if j in (16,17,27,28,10,48))
    c=h-h.mean(-1,keepdim=True)
    v=h.var(-1,unbiased=False,keepdim=True)+eps
    dv=c*(2./d)
    goal=d/(2.*math.pi*math.e)
    # Follow the calibrated lower-variance branch. Replaying the actual
    # absolute-value diagnostic independently catches a missed projection.
    y={45:1.-v/goal}
    g={45:-dv/goal}
    if moments:
        z=shape_rows(h,history,moments,gradient=gradient)
        if gradient:
            z,m=z
            # Only per-channel distribution terms use a centered input.
        for i,k in enumerate(moments):
            y[k]=z[...,i:i+1]
            if not gradient:
                continue
            a=m[...,i,:]
            if k not in (10,48):
                a=a-a.mean(-1,keepdim=True)
            if k==16:
                q=c.square()/(v+eps)
                a=a-dv*y[k]*(q/(q+.001)).mean(-1,keepdim=True)/(v+eps)*(
                     (y[k]>math.exp(-3.))&(y[k]<math.exp(3.)))
            if k==27:
                a=a-dv*(y[k]+3.)*2.*v/(v.square()+eps)*(y[k]<20.)
            if k==10:
                p=history[...,-1,:].var(-1,unbiased=False,keepdim=True)+eps
                a=a+.5*dv*(v-p)*(p+eps)/(y[k]*(v+eps).pow(3))
            g[k]=a
    if 24 in rows or 47 in rows:
        prev=history[...,-1,:]
        delta=h-prev
        sq=delta.square().sum(-1,keepdim=True)
        den=2.*d*v+eps
        y[24]=sq/den
        g[24]=(2.*delta-2.*d*dv*y[24])/den
        if 47 in rows:
            before=prev-history[...,-2,:]
            b2=before.square().sum(-1,keepdim=True)
            denom=(sq*b2+eps**2).sqrt()
            a=(delta*before).sum(-1,keepdim=True)/denom
            z=a.clamp(-.999,.999)
            y[47]=z.acos()/math.pi
            g[47]=-(before/denom-a*b2*delta/denom.square())*(a.abs()<=.999)/(
                    math.pi*(1.-z.square()).sqrt())
    if 30 in rows:
        a=h-history[...,-1,:]
        b=h-2*history[...,-1,:]+history[...,-2,:]
        s=(a.square().sum(-1,keepdim=True)+eps).sqrt()
        n=(b.square().sum(-1,keepdim=True)+eps).sqrt()
        y[30]=n/(s+.001)
        if gradient:
            g[30]=(b/n-y[30]*a/s)/(s+.001)
    if any(k in rows for k in (25,26,29,31)):
        recent=torch.cat([history[...,-7:,:],h.unsqueeze(-2)],dim=-2)
        if recent.size(-2)!=8:
            raise ValueError("Need a full window for centered trajectory statistics")
        rel=recent-recent.mean(-2,keepdim=True)
        r=(rel.square().sum(-1)+eps).sqrt()
        # When the new state changes, the center of every old state moves.
        if gradient:
            weight=h.new_full((8,1),-.125)
            weight[-1]=.875
            dr=weight*rel/r.unsqueeze(-1)
        last=r[...,-1:]
        past=r[...,-2:-1]
        if 25 in rows:
            y[25]=last/(past+eps)
            if gradient:
                g[25]=(dr[...,-1,:]-y[25]*dr[...,-2,:])/(past+eps)
        if 26 in rows:
            def lag(i):
                a=rel[...,i:,:]
                b=rel[...,:-i,:]
                if not gradient:
                    return F.cosine_similarity(a,b,dim=-1).mean(-1,keepdim=True),None
                c,da,db=direction(a,b)
                return c.mean(-2),(weight[i:]*da+weight[:-i]*db).mean(-2)
            a,da=lag(4)
            b,db=lag(1)
            y[26]=a/(b.abs()+.1)
            if gradient:
                g[26]=(da-y[26]*b.sign()*db)/(b.abs()+.1)
        if 29 in rows:
            std=r.std(-1,unbiased=False,keepdim=True)
            m=r.mean(-1,keepdim=True)
            y[29]=std/(m+eps)
            if gradient:
                part=(r-m)/std.clamp_min(1.e-10)-y[29]
                g[29]=(part.unsqueeze(-1)*dr).mean(-2)/(m+eps)
        if 31 in rows:
            a,b=rel[...,-1,:],rel[...,-2,:]
            den=last*past+eps
            c=(a*b).sum(-1,keepdim=True)/den
            y[31]=c.square()
            if gradient:
                dot=weight[-1]*b+weight[-2]*a
                change=last*dr[...,-2,:]+past*dr[...,-1,:]
                g[31]=2*c*(dot-c*change)/den
    return y,g


class Servo(DualDrive):
    """Solve for two drive increments with the previous memory held fixed."""
    def __init__(self,model,point,scale,settings=ServoPlan()):
        if not settings.independent or not 0.<settings.leverage<=1. or settings.safeguard<0:
            raise ValueError("Require independent finite visual and mixed coordinates")
        Governor.__init__(self,model,point,scale,settings)
        self.leverage=settings.leverage
        self.active=path_rows(TARGETS[settings.group],getattr(model,"objective_set","all50"))
        if not self.active:
            raise ValueError("No controller targets remain for this objective set")
        self.depth=self.w2.double()@self.w1.double()
        self.first=self.w1.double()
        self.width=model.d_model
        idx=[i-1 for i in self.active]
        self.goal=self.depth.new_tensor(point)[idx]
        self.units=self.depth.new_tensor(scale)[idx]
        self.size=len(idx)+(12 if settings.keep_pose else 0)
        self.eye=torch.eye(self.size,dtype=torch.float64,device=self.depth.device)
        self.rates=self.depth.new_tensor([1.,.5,.25,.125,.03125,0.])
        # This metric prices changes in the eventual hidden vector as well
        # as the gate drive. It does not modify any diagnostic definitions.
        w=self.depth
        metric=torch.eye(self.width,dtype=w.dtype,device=w.device)+settings.safeguard*(w.T@w)
        self.recolor=torch.linalg.inv(torch.linalg.cholesky(metric))*settings.leverage
        if settings.keep_pose:
            self.covectors=(model.unembed.weight[:12].detach().double()*model.ln_f.weight.detach().double())
            self.pose_scale=self.pose_weight.double()*settings.keep_pose
            self.eps=model.ln_f.eps

    def pose(self,h):
        z=h-h.mean(-1,keepdim=True)
        r=(z.square().mean(-1,keepdim=True)+self.eps).rsqrt()
        return (z*r)@self.covectors.T,r

    def evaluate(self,change,b0,m0,f0,h0,hist,gradient=False):
        db,dz=change.chunk(2,-1)
        b=b0+db
        dm=dz@self.recolor
        m=m0+dm
        first=f0+dm@self.first.T
        h=h0+dm@self.depth.T
        active=self.active
        y,dh=statistics(h,hist,active,gradient)
        df,db,dm={},{},{}
        if 35 in active:
            diff=h-first
            norm=lambda x:(x.square().sum(-1,keepdim=True)+1.e-5).sqrt()
            n,t=norm(diff),norm(first)
            y[35]=n/t
            dh[35]=diff/(n*t)
            df[35]=-dh[35]-y[35]*first/t.square()
        if 36 in active:
            y[36],db[36],dh[36]=direction(b,h)
        if 41 in active:
            a,g,_=direction(b,hist[...,-1,:])
            y[41]=a.abs()
            db[41]=a.sign()*g
        if 42 in active:
            diff=m-b
            n=diff.norm(dim=-1,keepdim=True)
            t=(b.square().sum(-1,keepdim=True)+1.e-5).sqrt()
            y[42]=n/t
            dm[42]=diff/(n*t).clamp_min(1.e-12)
            db[42]=-dm[42]-y[42]*b/t.square()
        error=(torch.cat([y[k] for k in active],-1)-self.goal)/self.units
        if gradient:
            zeros=torch.zeros_like(b)
            stack=lambda rows:torch.stack([rows.get(k,zeros) for k in active],1)
            bgrad=stack(db)/self.units[:,None]
            mgrad=(stack(dh)@self.depth+stack(df)@self.first+stack(dm))/self.units[:,None]
        if self.settings.keep_pose:
            values,r=self.pose(h)
            delta=values-self.pose(h0)[0]
            error=torch.cat((error,delta*self.pose_scale),-1)
            if gradient:
                z=(h-h.mean(-1,keepdim=True))*r
                proj=self.covectors-self.covectors.mean(-1,keepdim=True)
                g=(proj-values[...,None]*z[:,None]/self.width)*r[:,None]*self.pose_scale[:,None]
                bgrad=torch.cat((bgrad,torch.zeros_like(g)),1)
                mgrad=torch.cat((mgrad,g@self.depth),1)
        if gradient:
            return error,torch.cat((bgrad,mgrad@self.recolor.T),-1)
        return error

    @torch.no_grad()
    def correction(self,original,hist,mix,first,src):
        params=tuple(t.double() for t in (original[:,:self.width],mix,first,src,hist))
        radius=params[0].norm(dim=-1,keepdim=True)*self.settings.limit
        x=torch.zeros_like(original,dtype=torch.float64)
        expanded=tuple(t[:,None].expand(-1,len(self.rates),*t.shape[1:]) for t in params)
        for _ in range(self.settings.steps):
            e,J=self.evaluate(x,*params,gradient=True)
            if x.device.type=="cpu" and e.abs().max()<2.e-8:
                break
            A=J@J.transpose(1,2)+self.settings.damping*self.eye
            v=torch.linalg.solve_ex(A,e[...,None])[0]
            update=(J.transpose(1,2)@v).squeeze(-1)
            proposal=x-update
            proposal=proposal*(radius/proposal.norm(dim=-1,keepdim=True).clamp_min(1.e-12)).clamp_max(1.)
            candidates=torch.lerp(x[:,None],proposal[:,None],self.rates[:,None])
            cost=self.evaluate(candidates,*expanded).square().sum(-1)
            winner=cost.argmin(-1)
            x=candidates.gather(1,winner[:,None,None].expand(-1,1,x.size(1))).squeeze(1)
        # DualDrive.step performs the real gate and forward evaluation with
        # float32 activations. The residual will be measured on that result.
        db,dz=x.chunk(2,-1)
        return torch.cat((params[0]+db,(dz@self.recolor)/self.leverage),-1).to(original)


class FlowServo(Servo):
    """Follow a continuous, normalized correction toward the fixed reference.

    A discrete line search can switch between two distinct feasible responses
    for nearby inputs. Limit movement smoothly in both the mixed drive and
    the resulting hidden vector. Retain the same bound on the total drive
    command as Servo. All response measurements use the real float32 step.
    """
    rates_by_name={"wide":.075, "short":.025, "fine":.010}

    def __init__(self,model,point,scale,settings,*,pace):
        super().__init__(model,point,scale,settings)
        self.pace=self.rates_by_name[pace]

    def linearize(self,iteration,x,*params):
        return self.evaluate(x,*params,gradient=True)

    @torch.no_grad()
    def correction(self,original,hist,mix,first,src):
        params=tuple(t.double() for t in (original[:,:self.width],mix,first,src,hist))
        size=params[0].norm(dim=-1,keepdim=True).clamp_min(1.e-9)
        radius=size*self.settings.limit
        hidden=params[3].norm(dim=-1,keepdim=True).clamp_min(1.e-9)
        x=torch.zeros_like(original,dtype=torch.float64)
        for iteration in range(self.settings.steps):
            e,J=self.linearize(iteration,x,*params)
            live=e.abs().amax(-1,keepdim=True)>1.e-8
            if iteration<getattr(self,"force_until",0):
                live=torch.ones_like(live)
            if x.device.type=="cpu" and not live.any():
                break
            gram=J@J.transpose(1,2)+self.settings.damping*self.eye
            sol=torch.linalg.solve_ex(gram,e[...,None])[0]
            step=(J.transpose(1,2)@sol).squeeze(-1)
            dh=step[:,self.width:]@self.recolor@self.depth.T
            # Near convergence the unit Newton rate is recovered. For a
            # long update, the step approaches a fixed fraction of the
            # current hidden and drive norms with no discrete line search.
            d2=(dh/hidden).square().sum(-1,keepdim=True)
            d2=d2+.16*(step/size).square().sum(-1,keepdim=True)
            rate=(1.+d2/self.pace**2).rsqrt()
            y=x-step*rate
            factor=(radius/y.norm(dim=-1,keepdim=True).clamp_min(1.e-12)).clamp_max(1.)
            x=torch.where(live,y*factor,x)
        db,dz=x.chunk(2,-1)
        return torch.cat((params[0]+db,(dz@self.recolor)/self.leverage),-1).to(original)
