"""A CUDA realization of the 96-channel mathematical example.

This module is independent of the trained flight model. The input consists
of an initial cue and an arbitrary stream of bits. No stored diagnostic or
pilot value enters the update. The one-step prediction of the next sign
is zero, and that sign is revealed only when evaluating GeneRec surprise.
"""
from dataclasses import dataclass

import torch
from torch import nn

from .. import clocked as spec
from ..config import GeneRecConfig
from ..criticality import SymmetricCriticalityMetrics
from ..generec import GeneRecCoupler


@dataclass(frozen=True)
class Register:
    hidden: torch.Tensor           # batch by 96
    cache: torch.Tensor            # three prior cue readings, most recent first


@dataclass(frozen=True)
class Observation:
    register: Register
    prediction: torch.Tensor
    command: torch.Tensor
    mixed: torch.Tensor
    first: torch.Tensor


class ShallowMemory(nn.Module):
    """Three layers including input and output, with 264 ReLU units.

    The folded path feeds those units back to the same units using W_h D.
    The loop contains no external clock, bit register or trajectory index.
    """
    def __init__(self,device,dtype):
        super().__init__()
        if torch.device(device).type!="cuda":
            raise ValueError("The shallow memory experiment requires CUDA")
        for turns in (False,True):
            op=spec.shallow(turns)
            buf=lambda a: torch.as_tensor(a,device=device,dtype=dtype)
            if not turns:
                self.register_buffer("layer",buf(op.first/96))
                self.register_buffer("bias",buf(op.bias/(96*spec.UNIT)))
            label="turn" if turns else "copy"
            self.register_buffer(label+"_output",buf(op.last/128))
            self.register_buffer(label+"_return",buf(op.recurrence()/(96*128)))

    def observation(self,bit):
        return (2*bit.to(self.layer.dtype)-1)[:,None]*spec.INPUT_SCALE

    def activate(self,x,error):
        if error is not None:
            if error.device!=x.device or error.dtype!=x.dtype:
                raise ValueError("Provide real-valued score noise on the model device")
            if error.shape==(len(x),):
                error=error[:,None].expand(-1,spec.SELECTORS//2)
            if error.shape!=(len(x),spec.SELECTORS//2):
                raise ValueError("Use 1 or 128 comparison errors per stream")
            noisy=x[:,:spec.SELECTORS]+2*error.repeat_interleave(2,dim=1)
            x=torch.cat((noisy,x[:,spec.SELECTORS:]),dim=1)
        return torch.relu(x)

    def features(self,bit,state,error=None):
        x=torch.cat((state.hidden,state.cache,self.observation(bit)),dim=1)
        return self.activate(torch.nn.functional.linear(x,self.layer,self.bias),error)

    def folded(self,bit,previous,*,turns=False,error=None):
        w=self.turn_return if turns else self.copy_return
        h=torch.nn.functional.linear(previous,w,self.bias)
        return self.activate(h+self.observation(bit)*self.layer[:,-1],error)

    def carrier(self,bit,state,*,turns=False,error=None):
        z=self.features(bit,state,error)
        table=self.turn_output if turns else self.copy_output
        # Difference the two hinge responses before applying the table.
        # This avoids subtracting two large, nearly equal matrix products.
        gates=z[:,0:spec.SELECTORS:2]-z[:,1:spec.SELECTORS:2]
        return gates@table[:spec.WIDTH,:spec.SELECTORS:2].T

    def decode(self,z,*,turns=False):
        return z@(self.turn_output if turns else self.copy_output).T

    def forward(self,bit,state,*,turns=False,error=None):
        return self.decode(self.features(bit,state,error),turns=turns)


class ClockedMemory(nn.Module):
    def __init__(self,device="cuda",dtype=torch.float64):
        super().__init__()
        if torch.device(device).type!="cuda":
            raise ValueError("Use a CUDA device for the memory experiment")
        if dtype not in (torch.float64,torch.float32):
            raise ValueError("Use float64 for the certificate or float32 for a separate precision test")
        op=spec.matrices()
        for key,values in (("initial",spec.codebook()[-1]),("rotate",op.rotation),
             ("depth",op.depth),("first",op.direct),("feedback",op.gate),
             ("effective",op.recurrent),("head",spec.READOUT),
             ("attention",spec.HEADS),("alpha",spec.ALPHA)):
            self.register_buffer(key,torch.as_tensor(values,device=device,dtype=dtype))
        self.shallow=ShallowMemory(device,dtype)
        self.coupler=GeneRecCoupler(3,spec.WIDTH,GeneRecConfig()).to(device=device,dtype=dtype)
        self.coupler.init_symmetric_to(self.head)
        self.eval().requires_grad_(False)

    def _bits(self,b):
        if b.ndim!=1 or b.device!=self.initial.device or b.dtype!=torch.bool or not len(b):
            raise ValueError("Use one Boolean on the model device per sequence")

    def prime(self,cue,*,turns=False):
        self._bits(cue)
        value=torch.where(cue,self.initial.new_tensor(spec.CUE/spec.UNIT),
                          self.initial.new_tensor(-spec.CUE/spec.UNIT))
        prior=self.initial[cue.long()] if turns else self.initial[0]
        return Register(prior+value[:,None],value[:,None].expand(-1,3).clone())

    def encode(self,b,register,*,turns=False,error=None):
        self._bits(b)
        x=register.hidden
        if len(x)!=len(b) or x.shape!=(len(b),spec.WIDTH) or register.cache.shape!=(len(b),3):
            raise ValueError("Incorrect register or stream count")
        carrier=self.shallow.carrier(b,register,turns=turns,error=error)
        centered=x-x.mean(-1,keepdim=True)
        return ((carrier-self.alpha*(centered@self.effective.T))@self.rotate.T)/spec.BETA

    def mix(self,command,old,cache):
        mixed=spec.BETA*command+self.alpha*(old@self.feedback.T)
        first=mixed@self.first.T
        # Three fixed, distinct heads attend to the three previous scalar
        # means and an empty slot. Their equal mixture is a uniform lag.
        slots=torch.cat((cache,torch.zeros_like(cache[:,:1])),1)
        values=slots@self.attention.T
        h=first@self.depth.T+spec.VALUE_SCALE*values.mean(-1,keepdim=True)
        return h,mixed,first

    def forward(self,bit,state,*,turns=False,error=None):
        """Run the current packet using the previous hidden output and cache."""
        d=self.encode(bit,state,turns=turns,error=error)
        h,z,y=self.mix(d,state.hidden,state.cache)
        cache=torch.cat((state.hidden.mean(-1,keepdim=True),state.cache[:,:2]),1)
        register=Register(h,cache)
        return Observation(register,h@self.head.T,d,z,y)

    def turn(self,change,state,*,error=None):
        """Advance by the indicated half turn, using the previous hidden output."""
        return self(change,state,turns=True,error=error)

    def diagnostics(self,observation,history,next_sign,*,cue,bit,check_jacobians=False):
        """Observe one complete window. The outcome cannot affect a command."""
        if history.shape!=(spec.LENGTH,spec.WIDTH) or observation.register.hidden.shape!=(1,spec.WIDTH):
            raise ValueError("Use one complete trajectory window")
        self._bits(next_sign)
        if next_sign.shape!=(1,) or not torch.equal(observation.register.hidden[0],history[-1]):
            raise ValueError("One sign is required for the actual newest state")
        h=history[-1]
        original=observation.prediction[0]
        # Evaluate all three outputs against their actual labels. In
        # exact arithmetic only the as yet unrevealed sign has an error.
        self._bits(cue)
        self._bits(bit)
        if cue.shape!=next_sign.shape or bit.shape!=next_sign.shape:
            raise ValueError("Labels and outcome must refer to one stream")
        signs=2*torch.cat((cue,bit,next_sign)).to(h.dtype)-1
        scale=h.new_tensor([4*spec.CUE/spec.UNIT,6*spec.AMP/(32*spec.UNIT),1.])
        delta=signs*scale-original
        plus=self.coupler.clamp_plus_source(h,delta)
        eps=1.e-5
        surprise=(plus-h).norm()/torch.sqrt(h.square().sum()+eps)
        tied=self.coupler.topdown_proj.weight.flatten()
        symmetry=torch.nn.functional.cosine_similarity(tied,self.head.T.flatten(),dim=0)
        depth=self.depth
        temporal=((depth@self.first)*self.alpha)@self.feedback
        if check_jacobians:
            with torch.enable_grad():
                # Cache values are fixed in the local probe. The end-to-end
                # derivative is tested independently in the CUDA test.
                fixed=observation.command.detach()
                blank=torch.zeros_like(observation.register.cache)
                partial=torch.func.jacrev(lambda old:self.mix(fixed,old[None],blank)[0][0])(history[-2])
                direct=torch.func.jacrev(lambda y:y@self.depth.T)(observation.first[0])
                tol=1.e-12 if h.dtype==torch.float64 else 3.e-6
                torch.testing.assert_close(partial,temporal,rtol=tol,atol=tol)
                torch.testing.assert_close(direct,depth,rtol=tol,atol=tol)
        calc=SymmetricCriticalityMetrics(spec.WIDTH)
        return calc.compute(depth,temporal,self.attention,h,history[-2],history.var(0,unbiased=False)+eps,
            a_heads=self.attention,h_seq=history,h_bu_d=observation.command[0],
            h_dest_mixed=observation.mixed[0],z_prev_s=history[-2],
            h_in_layer_t=observation.first[0],h_out_layer_t=h,alpha_eff=self.alpha,
            generec_surprise=surprise,generec_sym=symmetry)
