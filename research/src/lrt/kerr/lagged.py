"""A structural control with an affine instantaneous response and lagged content.

Current exposures take a learned linear path through the temporal blocks.
Nonlinear attention reads the cache before writing the current key and value.
Consequently instantaneous partial derivatives are constant at fixed weights.
Derivatives through the updated *cache* are emphatically not constant. The
ordinary LRT remains the matched baseline. These layers are an alternative.
"""
import math

import torch
from torch import nn


class AffineFeedback(nn.Module):
    """Adaptive bottom-up signal plus a learned delayed linear transformation."""
    def __init__(self,width,cap):
        super().__init__()
        self.cap=cap
        self.gain=nn.Parameter(torch.tensor(math.log(.31/(cap-.31))))
        self.bottom=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),
                                  nn.Linear(width,width))
        nn.init.zeros_(self.bottom[-1].weight)
        nn.init.constant_(self.bottom[-1].bias,math.log(.81/.19))
        self.feedback=nn.Linear(width,width,bias=False)
        with torch.no_grad():
            self.feedback.weight.mul_(.25).diagonal().add_(.50)

    def forward(self,dest,source_prev,step_idx=0):
        alpha=self.cap*self.gain.sigmoid()
        beta=self.bottom(dest).sigmoid()
        return beta*dest+alpha*self.feedback(source_prev),alpha


class LaggedBlock(nn.Module):
    """Direct linear update plus content-dependent delayed attention.

    A zero key/value is the option to retrieve no history. The remaining
    slots are the three most recent keys and values of the same layer. The
    query depends on the previous value. Current tokens are never revisited
    after a future input becomes available.
    """
    def __init__(self,block,width):
        super().__init__()
        for name,module in block.named_children():
            setattr(self,name,module)
        self.direct=nn.Linear(width,width,bias=False)
        with torch.no_grad():
            self.direct.weight.mul_(.30).diagonal().add_(.912)
        self.strength=nn.Parameter(torch.full((width,),.28))

    def forward(self,x,past_kv=None,pos_offset=0,max_cache_len=4,return_attn=False):
        if x.size(1)!=1 or max_cache_len<2:
            raise ValueError("Lagged content needs token-by-token evaluation with a history")
        b,_,d=x.shape
        att=self.attn
        heads,dim=att.n_heads,att.d_head
        def split(m):
            return m.view(b,1,heads,dim).transpose(1,2)
        if past_kv is None:
            empty=split(torch.zeros_like(x))[:,:,:0]
            past_kv=(empty,empty)
        keys,values=past_kv
        last=values[:,:,-1:].transpose(1,2).reshape(b,1,d) if values.size(2) else torch.zeros_like(x)
        normalized=self.ln1(x)
        q=split(att.W_Q(last))
        k=split(att.W_K(normalized))
        v=split(att.W_V(normalized))
        position=torch.arange(1,device=x.device)+pos_offset
        q,k=att.rope.apply(q,k,position)
        # During measurement the cache is held fixed. The two products below
        # therefore do not contribute to the instantaneous input derivative.
        ka=torch.cat((keys[:,:,-(max_cache_len-1):],torch.zeros_like(k)),dim=2)
        va=torch.cat((values[:,:,-(max_cache_len-1):],torch.zeros_like(v)),dim=2)
        weights=(q@ka.transpose(-2,-1)/math.sqrt(dim)).softmax(-1)
        if hasattr(self,"marginal"):
            weights=self.marginal(weights)
        retrieved=att.W_O((weights@va).transpose(1,2).reshape(b,1,d))
        nonlinear=last+self.post_attn_ln(retrieved)
        nonlinear=nonlinear+self.post_mlp_ln(self.mlp(self.ln2(nonlinear)))
        if self.inhibition is not None:
            nonlinear=self.inhibition(nonlinear)
        y=self.direct(x)+self.strength*nonlinear
        cache=(torch.cat((keys,k),2)[:,:,-max_cache_len:],
               torch.cat((values,v),2)[:,:,-max_cache_len:])
        return y,cache,weights[:,:,0] if return_attn else None
