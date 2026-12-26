"""Use an actual observation surprise to update the *following* query.

The reference model's GeneRec plus phase is diagnostic at inference. This
experimental coupler moves by a fixed angle toward the received innovation
and feeds the displacement into the next visual drive. It cannot know the
innovation in advance. No supplied observation means no correction.
"""
import math
import torch
from torch import nn


class AngularSettling(nn.Module):
    """Norm-preserving rotation toward the projected observation error.

    A different coupler changes what the displacement measures. Publish the
    untouched coupler measurement and the raw thumbnail error alongside it.
    """
    def __init__(self,original,chord):
        super().__init__()
        if not 0.<chord<1. or isinstance(original,AngularSettling):
            raise ValueError("Require one ordinary coupler and a chord in (0,1)")
        self.original=original
        self.chord=float(chord)
        self.cosine=1.-.5*self.chord**2
        self.sine=self.chord*math.sqrt(1.-.25*self.chord**2)

    @property
    def topdown_proj(self):
        return self.original.topdown_proj

    def clamp_plus_source(self,h_s_minus,outcome_delta):
        h=h_s_minus
        error=self.original.td_norm(self.original.topdown_proj(outcome_delta))
        norm=h.norm(dim=-1,keepdim=True)
        direction=h/norm.clamp_min(1.e-8)
        tangent=error-direction*(error*direction).sum(-1,keepdim=True)
        length=tangent.norm(dim=-1,keepdim=True)
        # A bias in the trained LayerNorm cannot invent a residual when
        # there is no incoming observation, or a forecast is perfect.
        act=(outcome_delta.norm(dim=-1,keepdim=True)>1.e-7)&(length>1.e-6)&(norm>1.e-7)
        proposal=h*self.cosine+(tangent/length.clamp_min(1.e-6))*(norm*self.sine)
        return torch.where(act,proposal,h)


@torch.no_grad()
def settlement(model,packet,prior,previous,step_weight,*,observed=True):
    """Return an additive innovation using only the packet just received."""
    if not 0.<step_weight<=1. or model.training:
        raise ValueError("Use a fixed positive update in evaluation mode")
    if not observed or prior is None:
        return None
    if packet.size(1)!=1 or previous is None:
        raise ValueError("A single observed packet and its stored prediction are required")
    delta=model.outcome_error(packet,previous)
    plus=model.generec_coupler.clamp_plus_source(prior,delta)
    return step_weight*(plus-prior)


def with_arrival(model,reference):
    if model.training or model.generec_coupler is None or not model.sealed:
        raise ValueError("Arrival experiment requires a frozen closed RGB loop")
    model.generec_coupler=AngularSettling(model.generec_coupler,reference[42]).eval()
    return model
