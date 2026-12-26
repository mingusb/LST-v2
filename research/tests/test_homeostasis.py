import pytest
import torch
from lrt.criticality import CriticalityEngine
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only,supervision,POSE
from lrt.kerr.assessment import stream
from lrt.monitor import score_snapshot
from lrt.kerr.homeostasis import ROWS,PathPenalty,summaries
from lrt.accelerate import TrainingStep
from types import SimpleNamespace


def example(device="cpu"):
    torch.manual_seed(1773)
    model=VideoLRT("fixed_path",width=32,passes=1,matched=True,event=True).to(device).eval()
    for layer in model.layers:
        layer.marginal.calibrate([.35,.25,.2,.2])
    frames=torch.rand(3,13,HEIGHT,WIDTH,3,device=device)
    x=video_only(frames)
    y=supervision(frames[:,1:],torch.randn(3,12,POSE,device=device))
    return model,x,y


def test_each_training_quantity_matches_flight_measurements():
    model,x,y=example()
    out,t=model(x[:,:-1],return_traces=True,record_path=True)
    plain,_=model(x[:,:-1])
    assert torch.equal(plain,out)
    rows=summaries(t,model,out,y)
    assert rows.shape==(3,5,len(ROWS))
    engine=CriticalityEngine(32,aligned=True,carry_history=True)
    for j in range(len(x)):
        _,samples=stream(model,x[j:j+1,:-1],interval=1,capture=False)
        for i,s in enumerate(samples):
            values,_,err=score_snapshot(model,engine,s,x[j:j+1,s.step:s.step+1])
            assert s.step==8+i and err<2.e-5
            torch.testing.assert_close(rows[j,i],values[[k-1 for k in ROWS]],rtol=6.e-5,atol=2.e-5,
                 msg=lambda e:f"Failure in rows {ROWS}: {e}")
    modified=y.clone()
    modified[:,-1,POSE:POSE+30]+=1.
    changed=summaries(t,model,out,modified)
    different=(rows!=changed).any(0).nonzero().tolist()
    assert different==[[4,ROWS.index(43)]]


@pytest.mark.parametrize("device",["cpu"]+(["cuda"] if torch.cuda.is_available() else []))
def test_path_loss_graph(device):
    model,x,y=example(device)
    model.train()
    profile=SimpleNamespace(center=[0.]*50,scale=[1.]*50)
    penalty=PathPenalty(profile,device)
    batch=torch.cat((x[:,:-1],y),-1)
    def objective(samples):
        return model.losses(samples,path_penalty=penalty)
    graph=TrainingStep(model,objective,batch,capture=device=="cuda")
    loss,aux=graph(batch)
    assert 0<loss<10 and 0<aux<10
    for layer in model.layers:
        for parameter in (layer.direct.weight,layer.attn.W_Q.weight,model.recirc_gate.feedback.weight):
            assert torch.isfinite(parameter.grad).all() and parameter.grad.norm()>0
    target=aux.clone()
    new=batch.roll(1,1).contiguous()
    second=graph(new)[1]
    assert second!=target
    torch.testing.assert_close(second,objective(new)[1])


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA only")
@pytest.mark.parametrize("policy",["fixed38","zone29"])
def test_reduced_path_cuda(policy):
    """Compare both values and gradients to a slice of the 20-row loss."""
    model,x,y=example("cuda")
    model.train()
    out,t=model(x[:,:-1],return_traces=True,record_path=True)
    profile=SimpleNamespace(center=[0.]*50,scale=[1.]*50)
    penalty=PathPenalty(profile,"cuda",objective_set=policy)
    ref=summaries(t,model,out,y)[...,[ROWS.index(r) for r in penalty.rows]]
    part=summaries(t,model,out,y,objective_set=policy)
    assert part.is_cuda and part.shape==ref.shape
    torch.testing.assert_close(part,ref,rtol=0,atol=0)
    loss=penalty(t,model,out,y)
    target=penalty.strength*((ref.square()+.04).sqrt()-.2).sum(-1).mean()/len(ROWS)
    torch.testing.assert_close(loss,target)
    params=(model.layers[-1].direct.weight,model.recirc_gate.feedback.weight)
    grad=torch.autograd.grad(loss,params,retain_graph=True)
    compare=torch.autograd.grad(target,params)
    for actual,want in zip(grad,compare):
        assert actual.is_cuda and torch.isfinite(actual).all() and actual.norm()>0
        torch.testing.assert_close(actual,want,rtol=2e-4,atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA only")
def test_camera_law_stays_on_cuda():
    from lrt.kerr.live import CameraLaw
    from lrt.kerr.deployment import Law
    net=torch.nn.Linear(1,1,device="cuda")
    packet=torch.randn(2,1,1,device="cuda")
    def step(t,state,record):
        assert t is packet and t.is_cuda and not record
        return net(t),state,dict(h_src=t)
    live=CameraLaw(SimpleNamespace(model=net,step=step),Law(),{})
    original=SimpleNamespace(trunk=SimpleNamespace(step_idx=0))
    result,after,source=live.step(packet,original)
    assert result.is_cuda and after is original and source is packet
    with pytest.raises(ValueError,match="share one device"):
        live.step(torch.empty(2,1,1,device="cpu"),original)
