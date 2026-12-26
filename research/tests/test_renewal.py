import math
import pytest
import torch
from lrt.kerr.radiance import _renew,_filaments


def scene():
    table=torch.randn((1,1,512,512),generator=torch.Generator().manual_seed(614))
    table=torch.nn.functional.pad(table,(0,1,0,1),mode="circular")
    l,a=torch.meshgrid(torch.linspace(.02,.95,48),torch.linspace(-math.pi,math.pi,64),indexing="ij")
    # This is the source plane. Supply the physical neighbor beyond +pi
    # so both copies of the same angle use the same detector footprint.
    a=torch.cat((a,a[:,1:2]),-1)
    l=torch.cat((l,l[:,1:2]),-1)
    return a[None],1./((5*l.exp()[None])**1.5+.45),l[None],table


def test_renewal_across_age_seams():
    a,omega,l,table=scene()
    def sample(t):
        return _renew(a,omega,torch.full_like(l,t),l,table,70.)
    torch.testing.assert_close(sample(0),_filaments(a,l,table))
    with pytest.raises(ValueError):
        _renew(a,omega,l,l,table,0.)
    for epoch in (-1,0,1,2,15):
        p,q=sample(epoch*70.-.001),sample(epoch*70.+.001)
        assert (p-q).abs().mean()<.003
        assert (q[...,-2]-q[...,0]).abs().max()<.003
    assert (sample(0.)-sample(1.)).abs().mean()>.005
