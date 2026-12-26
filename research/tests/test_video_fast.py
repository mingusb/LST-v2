"""Inference speedups must preserve predictions and respect flight boundaries."""
import pytest
import torch

from lrt.kerr.vision import VideoLRT
from lrt.kerr.fast import Scorer
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.kerr.assessment import predict,stream


@torch.no_grad()
@pytest.mark.parametrize("device",["cpu","cuda"])
def test_graph_reset_and_same_forecasts(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not found")
    torch.manual_seed(853)
    model=VideoLRT("fixed_warm",width=32,passes=1,matched=True).to(device).eval()
    scorer=Scorer(model,limit=57)
    cache={}
    for n in (5,2):
        frames=torch.rand(n,21,HEIGHT,WIDTH,3,device=device)
        x=video_only(frames)
        a=predict(model,x,limit=57)
        b=scorer(x)
        torch.testing.assert_close(a,b,atol=1.e-5,rtol=1.e-5)
        ordinary,_=stream(model,x[:1],interval=6,capture=False)
        fast,_=stream(model,x[:1],interval=6,capture=True,replay_cache=cache)
        torch.testing.assert_close(ordinary,fast,atol=1.e-5,rtol=1.e-5)
    if device=="cuda":
        assert set(scorer.graphs)=={1,2}
        assert "step" in cache
