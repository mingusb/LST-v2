import torch
from lrt.criticality import CriticalityEngine
from lrt.kerr.assessment import stream
from lrt.kerr.marginal import tangent_matrices
from lrt.kerr.vision import VideoLRT
from lrt.kerr.sensors import HEIGHT,WIDTH,video_only
from lrt.monitor import snapshot_bottlenecks,score_snapshot


def test_fixed_local_operators_and_adaptive_cache():
    torch.manual_seed(4164)
    m=VideoLRT("tangent",width=32,passes=1,matched=True).eval()
    pilot=VideoLRT("full",width=32,passes=1,matched=True).eval()
    e=CriticalityEngine(32,aligned=True,carry_history=True)
    x=video_only(torch.rand(2,15,HEIGHT,WIDTH,3))
    _,s=stream(pilot,x[:1,:8],interval=1,capture=False)
    p=s[-1]
    goal,err=snapshot_bottlenecks(pilot,e,p)
    assert err<1.e-5
    a1,a2,b,alpha,res=tangent_matrices(pilot,p)
    assert res<1.e-6
    with torch.no_grad():
        for layer,a in zip(m.layers,(a1,a2)):
            layer.direct.weight.copy_(a)
            layer.marginal.calibrate(p.attention.mean((0,1)))
        m.recirc_gate.feedback.weight.copy_(b)
        m.recirc_gate.gain.copy_(torch.logit(alpha/m.recirc_gate.cap))
    frozen={k:v.clone() for k,v in m.named_parameters() if not v.requires_grad}
    assert len(frozen)==4
    def measure():
        _,samples=stream(m,x[1:,:-1],interval=1,capture=False)
        readings=[]
        for sample in samples:
            actual,error=snapshot_bottlenecks(m,e,sample)
            assert error<1.e-5
            torch.testing.assert_close(actual["J_temp"],goal["J_temp"],rtol=1.e-4,atol=1.e-6)
            torch.testing.assert_close(actual["J_depth"],goal["J_depth"],rtol=1.e-5,atol=1.e-6)
            readings.append(score_snapshot(m,e,sample,x[1:,sample.step:sample.step+1])[0])
        return torch.stack(readings)
    before=measure()
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    e.backward_pcgrad_criticality(m,x[1:,:9])
    opt.step()
    m.eval()
    for k,v in m.named_parameters():
        if k in frozen:
            assert v.grad is None and torch.equal(v,frozen[k])
    after=measure()
    assert not torch.equal(before,after)
    assert (before==after).all(0).sum()>=25
