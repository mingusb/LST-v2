import pytest
import torch
import lrt.kerr.radiance as rt


@pytest.mark.parametrize("outer,channels,renewal",[(0.,8,None),(16.,8,70.),(16.,16,None),(16.,16,70.)])
def test_full_radiance_matches_small_overlapping_bands(monkeypatch,outer,channels,renewal):
    rng=torch.Generator().manual_seed(513)
    noise=torch.randn(1,1,513,513,generator=rng)
    maps=[torch.rand(1,3,128>>i,256>>i,generator=rng) for i in range(5)]
    monkeypatch.setattr(rt,"_plates",lambda device:(noise,maps))
    h,w=33,64
    paths=torch.rand(2,h,w,channels,generator=rng)
    for offset in range(0,channels,8):
        p=paths[...,offset:offset+8]
        p[...,0]=(p[...,0]*3).floor()
        p[...,1]=6.+10*p[...,1]
        p[...,2]*=-100.
        p[...,3:6]=torch.nn.functional.normalize(p[...,3:6]-.5,dim=-1)
        p[...,6]+=.7
        p[...,7]-=.25
    spin=torch.tensor([0.,.82])
    time=torch.tensor([102.,50.])
    phase=spin*.5
    ref=rt.emission(spin,time,paths,outer,phase,renewal)
    assert ref.isfinite().all()
    for rows in (8,11,35):
        tiled=rt.emission_bands(spin,time,paths,outer,phase,renewal,rows=rows)
        torch.testing.assert_close(tiled,ref,atol=1.e-6,rtol=3.e-6)
    with pytest.raises(ValueError):
        rt.emission_bands(spin,time,paths,outer,rows=-2)
