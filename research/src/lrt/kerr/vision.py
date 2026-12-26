"""A spatial ViT and a causal, frame-recurrent Liquid State Transformer."""

import torch
from torch import nn
from torch.nn import functional as F

from ..config import (CriticalityConfig, GeneRecConfig, LRTConfig, RecirculationConfig,
                      TransformerConfig)
from ..layers import CalibratedEncoder
from ..model import LiquidRecirculatingTransformer
from .vit5 import MiddleViT
from .motion import FeatureLift, Transport
from .sensors import (HEIGHT, INPUT, KEY, OUTPUT, PATCH, PIXELS, POSE, SMALL, STARS,
                      WIDTH, thumbnail)

ARMS=("full","patch_mlp","no_feedback","no_settling","no_criticality","no_catalog",
      "long_attention","one_frame","no_inhibition","no_history","no_recurrence_plain",
      "no_transport","no_lift","no_fourier","no_quadratics","no_burn","no_anchor",
      "pre_ln","no_rope","no_student","no_event","original_targets","bands_burn","point_targets","strong_anchor",
      "fixed_core","fixed_warm","fixed_center","fixed_balanced","fixed_regulated","lagged","fixed_lagged",
      "closed_warm","closed_center","closed_balanced","closed_regulated","closed_lagged",
      "fixed_marginal","closed_marginal","fixed_path","closed_path",
      "tangent","fixed_tangent","closed_tangent")


class PatchBlock(nn.Module):
    """Within-frame attention only. No temporal or batch axes are merged into keys."""
    def __init__(self, width=48, heads=3, spatial=True):
        super().__init__()
        self.heads=heads
        self.spatial=spatial
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.proj=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                              nn.GELU(),nn.Linear(2*width,width))

    def forward(self, x):
        n,t,d=x.shape
        qkv=self.qkv(self.norm(x))
        if self.spatial:
            q,k,v=qkv.reshape(n,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
            h=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,d)
        else:
            # Parameter-matched interaction inside each patch, no token mixing.
            q,k,v=qkv.chunk(3,-1)
            h=F.gelu(q)*k+v
        x=x+self.proj(h)
        return x+self.ff(x)


class SurveyAttention(nn.Module):
    """Content address a pre-flight catalogue using a noisy star-tracker packet."""
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(KEY,KEY,bias=False)
        nn.init.eye_(self.key.weight)
        self.sharpness=nn.Parameter(torch.tensor(10.))

    def forward(self, aux):
        query=F.normalize(self.key(aux[...,5:5+KEY]),dim=-1,eps=1e-5)
        catalogue=aux[...,5+KEY:].reshape(*aux.shape[:-1],STARS,KEY+2)
        keys=F.normalize(self.key(catalogue[...,:KEY]),dim=-1,eps=1e-5)
        attention=(self.sharpness*(query[...,None,:]*keys).sum(-1)).softmax(-1)
        unit=(attention[...,None]*catalogue[...,KEY:]).sum(-2)
        # Rotate the catalogue longitude by the instrument's measured offset.
        x,y=unit.unbind(-1)
        d=aux[...,4]
        bearing=torch.stack((x*d.cos()-y*d.sin(), y*d.cos()+x*d.sin()),-1)
        return bearing*aux[...,3:4]


class VisionEncoder(CalibratedEncoder):
    """32 patch tokens per 64x32 exposure. One frame token enters the LST."""
    def __init__(self, d_model, variant, passes, expanded=False):
        super().__init__(INPUT)
        self.catalogue=variant!="no_catalog"
        self.patch=nn.Linear(PATCH*PATCH*3,48)
        n=(HEIGHT//PATCH)*(WIDTH//PATCH)
        self.position=nn.Parameter(.14*torch.randn(1,n,48))
        if passes:
            self.blocks=MiddleViT(HEIGHT//PATCH,WIDTH//PATCH,passes=passes,
                                  spatial=variant!="patch_mlp")
        else:
            self.blocks=nn.Sequential(PatchBlock(spatial=variant!="patch_mlp"),
                                      PatchBlock(spatial=variant!="patch_mlp"))
        self.pool=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,8),nn.GELU(),
                                nn.Flatten(1),nn.Linear(n*8,d_model),nn.LayerNorm(d_model))
        self.survey=SurveyAttention()
        self.instruments=nn.Sequential(nn.Linear(6,d_model),nn.GELU(),nn.Linear(d_model,d_model))
        self.blind=nn.Parameter(torch.randn(d_model)*.65)
        self.norm=nn.LayerNorm(d_model)
        self.lift=FeatureLift() if expanded and variant!="no_lift" else None
        self.quadratic=variant!="no_quadratics"
        self.fourier=variant!="no_fourier"

    def forward(self,x):
        b,t=x.shape[:2]
        p=x[...,:PIXELS].reshape(b*t,HEIGHT//PATCH,PATCH,WIDTH//PATCH,PATCH,3)
        p=p.transpose(2,3).reshape(b*t,-1,PATCH*PATCH*3)
        raw=(p-.15)*4.
        p=self.patch(raw)+self.position
        if self.lift is not None:
            p=p+self.lift(raw,self.quadratic,self.fourier)
        image=self.pool(self.blocks(p)).reshape(b,t,-1)
        aux=x[...,PIXELS:]
        seen=aux[...,:1]
        bearing=self.survey(aux)
        telemetry=torch.cat((aux[...,:4],bearing*3.),-1)
        if not self.catalogue:
            telemetry=torch.cat((telemetry[...,:3],torch.zeros_like(telemetry[...,3:])), -1)
        signal=self.instruments(telemetry)
        return self.norm(seen*image+(1-seen)*self.blind+signal)


class VideoLRT(LiquidRecirculatingTransformer):
    """Forecast one exposure ahead. Inference never runs the plus phase."""
    def __init__(self,variant="full",width=96,passes=3,expanded=True,matched=False,event=False):
        if variant not in ARMS:
            raise ValueError(variant)
        rec=variant not in ("no_feedback","long_attention","one_frame","no_recurrence_plain")
        crit=variant not in ("no_criticality","one_frame","no_recurrence_plain")
        window={"one_frame":1,"no_history":1,"long_attention":64}.get(variant,4)
        config=LRTConfig(
            TransformerConfig(d_model=width,n_layers=2,n_heads=4,d_mlp=2*width,
                              input_dim=INPUT,output_dim=SMALL,max_cache_len=window,
                              norm_type="pre_ln" if variant=="pre_ln" else "peri_ln",
                              use_rope=True,
                              n_fourier_features=0,use_euler_skip=False),
            RecirculationConfig(enabled=rec,source_layer=1,dest_layer=0,init_alpha=.29,
                                init_beta=.81,max_alpha=.35,ramp_steps=0),
            GeneRecConfig(settling_enabled=variant!="no_settling",
                          inhibition_strength=0. if variant=="no_inhibition" else .25),
            CriticalityConfig(enabled=crit,task_crit_weight=.02))
        super().__init__(config)
        self.variant=variant
        if variant=="no_rope":
            config.transformer.use_rope=False
            for block in self.layers:
                block.attn.use_rope=False
                block.attn.rope=None
        self.passes=passes
        self.expanded=expanded
        self.matched_probes=matched
        self.event=event and variant!="no_event"
        if variant=="strong_anchor":
            self.cfg.criticality.task_crit_weight=.12
        # Identical initial vision and RGB weights across retrained controls.
        with torch.random.fork_rng(devices=[]):
            gen=torch.Generator().manual_seed((torch.initial_seed()+31)%(2**63))
            torch.set_rng_state(gen.get_state())
            self.cont_encoder=VisionEncoder(width,variant,passes,expanded)
            gen.manual_seed((torch.initial_seed()+111)%(2**63))
            torch.set_rng_state(gen.get_state())
            self.rgb=nn.Sequential(nn.Linear(width,160),nn.GELU(),nn.Linear(160,PIXELS))
            self.transport=Transport(width) if expanded and variant!="no_transport" else None
        # The preservation controls keep all matrices that enter the 50
        # measurements fixed after burn-in. A nonlinear pose readout takes
        # the same hidden state as the motion and RGB heads. It cannot write
        # to the recurrence, the input encoder, or the GeneRec coupler.
        self.extra_pose=None
        self.sealed=variant.startswith("closed_")
        equivalent=variant.replace("closed_","fixed_")
        if equivalent in ("lagged","fixed_lagged","fixed_marginal","fixed_path","tangent","fixed_tangent"):
            from .lagged import LaggedBlock,AffineFeedback
            with torch.random.fork_rng(devices=[]):
                gen=torch.Generator().manual_seed((torch.initial_seed()+5709)%(2**63))
                torch.set_rng_state(gen.get_state())
                self.recirc_gate=AffineFeedback(width,config.recirculation.max_alpha)
                self.layers=nn.ModuleList([LaggedBlock(block,width) for block in self.layers])
        if equivalent in ("fixed_marginal","fixed_path","tangent","fixed_tangent"):
            from .marginal import MarginalAttention
            for block in self.layers:
                block.marginal=MarginalAttention()
        if equivalent in ("tangent","fixed_tangent"):
            from .marginal import freeze_tangent
            freeze_tangent(self)
        if equivalent=="fixed_regulated":
            from .regulation import FeedbackControl, RelativeUpdate
            self.recirc_gate.regulator=FeedbackControl(config.recirculation.max_alpha)
            self.layers[-1].regulator=RelativeUpdate()
        if equivalent.startswith("fixed_"):
            with torch.random.fork_rng(devices=[]):
                gen=torch.Generator().manual_seed((torch.initial_seed()+40413)%(2**63))
                torch.set_rng_state(gen.get_state())
                self.extra_pose=nn.Sequential(nn.Linear(width,192),nn.SiLU(),
                        nn.Linear(192,128),nn.SiLU(),nn.Linear(128,POSE))
                nn.init.zeros_(self.extra_pose[-1].weight)
                nn.init.zeros_(self.extra_pose[-1].bias)
        self.register_buffer("pose_weight", torch.tensor(
            [3.,1.6,2.6,2.6,.35,.35,.55,.52,1.,2.,.95,.23]))

    def decode_outputs(self, h_final, raw_x=None):
        h=self.ln_f(h_final)
        # A direct neural RGB head. No lens shader or true geometry is called.
        exposure=torch.sigmoid(self.rgb(h)-1.6)
        if self.transport is not None:
            exposure=self.transport(h,raw_x,exposure)
        summary=self.unembed(h)
        if self.extra_pose is not None:
            summary=torch.cat((summary[...,:POSE]+self.extra_pose(h),summary[...,POSE:]),-1)
        return torch.cat((summary,exposure),-1)

    def lock_dynamics(self):
        if self.extra_pose is None:
            raise ValueError("The locked-core control requires a separate pose readout")
        for name,parameter in self.named_parameters():
            mutable=("extra_pose.",) if self.sealed else ("rgb.","transport.","extra_pose.")
            parameter.requires_grad_(name.startswith(mutable))
        return [name for name,p in self.named_parameters() if p.requires_grad]

    def outcome_error(self,targets,preds):
        # PCGrad probes use observed exposures only. Do not fabricate pose
        # labels for these probes. GeneRec training sees the supervised target.
        if targets.size(-1)==INPUT:
            mask=targets[...,PIXELS:PIXELS+1]
            delta=(thumbnail(targets[...,:PIXELS])-preds[...,POSE:SMALL].detach())*mask
            return F.pad(delta,(POSE,0))
        if targets.size(-1)!=OUTPUT:
            raise ValueError("Unexpected outcome shape")
        return targets[...,:SMALL]-preds[...,:SMALL].detach()

    def losses(self,batch,free=0,path_penalty=None):
        x,y=batch[...,:INPUT],batch[...,INPUT:]
        settling=self.generec_coupler is not None
        if path_penalty is not None and (free or not settling):
            raise ValueError("Use path supervision on the observed GeneRec trajectory only")
        if free:
            # Warm up on actual inputs. All tail frames and all navigation
            # packets for the tail are withheld, including during training.
            pred,traces,cache=self(x[:,:-free],return_traces=settling,return_state=True)
        else:
            pred,traces=self(x,return_traces=settling,record_path=path_penalty is not None)
        extra=pred.new_zeros(())
        if settling:
            extra,_=self.compute_generec_settling_loss(
                traces,pred,y[:,:pred.size(1)],diagnostics=False)
        if path_penalty is not None:
            extra=extra+path_penalty(traces,self,pred,y)
        if free:
            outputs=[pred]
            for i in range(free):
                rgb=outputs[-1][:,-1:,SMALL:]
                token=F.pad(torch.cat((rgb,torch.ones_like(rgb[...,:1])),-1),(0,INPUT-PIXELS-1))
                nxt,cache,_=self.step(token,cache)
                outputs.append(nxt)
            pred=torch.cat(outputs,1)
        state=F.smooth_l1_loss(pred[...,:POSE],y[...,:POSE],reduction="none",beta=.25)
        pose=(state*self.pose_weight).mean(-1)
        low=F.smooth_l1_loss(pred[...,POSE:SMALL],y[...,POSE:SMALL],
                             beta=.25,reduction="none").mean(-1)
        pixel=pred[...,SMALL:]-y[...,SMALL:]
        rgb=(pixel.abs()+1.3*pixel.square()).mean(-1)
        # Match finite differences as well as values. The target can be
        # strongly nonstationary, particularly during a horizon crossing.
        frame=pixel.reshape(*pixel.shape[:-1],HEIGHT,WIDTH,3)
        edges=frame.diff(dim=2).abs().mean((2,3,4))+frame.diff(dim=3).abs().mean((2,3,4))
        delta=pred[...,:SMALL]-y[...,:SMALL]
        flow=delta.diff(dim=1).abs().mean()+.33*delta.diff(n=2,dim=1).abs().mean()
        moments=(pred[...,SMALL:].square().mean(-1)-y[...,SMALL:].square().mean(-1)).abs()
        per_frame=pose+.18*low+1.6*rgb+.16*edges+.16*moments
        task=per_frame.mean()+.055*flow
        if self.event:
            # Signed distance in log-radius to the outer horizon. Use the
            # network's predicted spin in the predicted distance. Ground
            # truth enters the objective, never a forecast or its renderer.
            def margin(v):
                spin=(.5+v[...,7]*.25).clamp(0,.94)
                return v[...,0]-((1+(1-spin.square()).sqrt())/12).log()
            d,truth=margin(pred),margin(y)
            inside=F.binary_cross_entropy_with_logits(-12*d,(-32*truth).sigmoid())
            close=torch.exp(-truth.abs()*2.)
            radial=F.smooth_l1_loss(d,truth,reduction="none",beta=.12)
            spin_change=pred[...,7].diff(dim=1).abs().mean()
            local=(radial*(.18+close)).mean()
            temporal=F.smooth_l1_loss(d.diff(dim=1),truth.diff(dim=1),beta=.045)
            task=task+.09*inside+.65*local+.16*temporal+.015*spin_change
        if free:
            task=.55*task+.45*per_frame[:,-free:].mean()
        return task, extra


VideoLST = VideoLRT
