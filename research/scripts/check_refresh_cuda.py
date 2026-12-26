"""CUDA-only perturbation experiment on the constructed memory.

The primary run carries its own prior outputs. A second network consumes
its own separately stored outputs through the 304-unit one-step map.
The clean run supplies comparison values only. All scores use the outputs
of the ordinary three-head transition after recovering its inputs.
"""
import argparse
import json
from pathlib import Path

import torch

from lrt import clocked,refresh
from lrt.kerr.clocked import ClockedMemory,Register
from lrt.kerr.refresh import Refresh

ROOT=Path(__file__).resolve().parents[1]


def packet(net,state,bit):
    return torch.cat((state.hidden,state.cache,net.shallow.observation(bit)),1)


def pack(state):
    return torch.cat((state.hidden,state.cache),1)


def channel(x,noise):
    # Only the stored register and the incoming sign are quantized. Neither
    # predictions nor quantities supplied to the metrics are rounded.
    return (torch.round(x*clocked.UNIT)+noise)/clocked.UNIT


def derivative(repair,x,turns):
    def update(inputs):
        return repair(inputs[None],turns=turns)[0]
    with torch.enable_grad():
        matrix=torch.func.jacrev(update)(x[0])
    expected=torch.zeros_like(matrix)
    expected[:96,:96]=clocked.GAIN/96
    expected[:96,96:99]=clocked.CACHE
    expected[96,:96]=1/96
    expected[97,96]=expected[98,97]=1.
    tol=2.e-12 if x.dtype==torch.float64 else 3.e-6
    torch.testing.assert_close(matrix,expected,atol=tol,rtol=tol)
    return float((matrix-expected).abs().max())


@torch.no_grad()
def check(net,repair,turns,steps,seed):
    if steps<32:
        raise ValueError("Cover at least one cycle")
    board=ROOT/"viewer/data/controllers"
    zones=json.loads((board/"zones.json").read_bytes())
    saved=json.loads((board/"coded.json").read_bytes())
    if saved["pilot"]!=zones["profile"]:
        raise ValueError("Different pilot")
    device=net.initial.device
    tensor=net.initial.new_tensor
    low,high,scale,target=map(tensor,(zones["lower"],zones["upper"],zones["scale"],saved["reference"]))
    ref=None
    change=torch.zeros_like(scale)
    outside=torch.zeros_like(scale,dtype=torch.bool)
    drift=torch.zeros_like(scale)
    worst=tensor(0.)
    grid_error=tensor(0.)
    passes=tensor(0.)
    readings=0
    g=torch.Generator(device=device).manual_seed(seed)
    make=lambda x:torch.full((1,),x,device=device,dtype=torch.bool)
    jac_error=0.
    for run in range(3):
        cue=make(run!=1)
        n=8 if run==0 else steps
        u=torch.randint(2,(n+1,),device=device,generator=g).bool() if run else make(False).expand(n+1)
        labels=(cue^((u.long().cumsum(0)%2).bool())) if turns else u
        clean=reg=direct=net.prime(cue,turns=turns)
        jac_error=max(jac_error,derivative(repair,packet(net,reg,u[:1]),turns))
        history=[]
        for t in range(n):
            incoming=u[t:t+1]
            noise=torch.randint(-5,6,(1,100),generator=g,device=device)
            if run==0:
                noise.zero_()
            elif t%4==0:
                # Equal offsets are maximally persistent in the unprotected
                # common mode. Include both signs and all three old taps.
                noise.fill_(5 if t%8 else -5)
            elif t%4==1:
                # Lower the marker relative to every competing A entry.
                noise[:,clocked.SITES[:,0].tolist()]=5
                noise[:,int(clocked.SITES[t%32,0])]=-5
            a=channel(packet(net,reg,incoming),noise)
            b=channel(packet(net,direct,incoming),noise)
            observed=repair.step(net,a,turns=turns)
            reg=observed.register
            z=repair(b,turns=turns)
            direct=Register(z[:,:96],z[:,96:])
            expected=net(incoming,clean,turns=turns)
            clean=expected.register
            reference=pack(clean)
            gaps=torch.stack(((z-reference).abs().amax(),
                              (pack(reg)-reference).abs().amax(),
                              (observed.command-expected.command).abs().amax(),
                              (observed.prediction-expected.prediction).abs().amax()))
            worst=torch.maximum(worst,gaps.amax())
            raw=pack(reg)*clocked.UNIT
            grid_error=torch.maximum(grid_error,(raw-torch.round(raw)).abs().amax())
            truth=torch.cat((cue,labels[t:t+1]))
            passes+=((observed.prediction[0,:2]>0)==truth).all()
            history=history[-7:]+[reg.hidden[0]]
            if t>=7:
                values=net.diagnostics(observed,torch.stack(history),u[t+1:t+2],
                     cue=cue,bit=labels[t:t+1],check_jacobians=t==7)
                if ref is None:
                    ref=values.clone()
                else:
                    readings+=1
                outside|=(values<low)|(values>high)
                change=torch.maximum(change,((values-ref)/scale).abs())
                drift=torch.maximum(drift,((values-target)/scale).abs())

    finite=torch.cat((change,drift,torch.stack((grid_error,worst)))).isfinite().all()
    if not finite:
        raise ArithmeticError("Nonfinite protected trace")
    return dict(task="turn" if turns else "copy",precision=str(net.initial.dtype),
        torch=str(torch.__version__),device=str(device),seed=seed,steps=steps,radius=refresh.RADIUS,
        units=refresh.UNITS,reference=ref.tolist(),held=((change<=1.e-5)&~outside).sum().item(),
        deviation=change.tolist(),versus_design=drift.tolist(),outside=outside.tolist(),
        scored_windows=readings,correct=int(passes),decisions=8+2*steps,
        max_grid_error=float(grid_error),max_clean_gap=float(worst),max_jacobian_error=jac_error)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=128)
    p.add_argument("--seed",type=int,default=484)
    p.add_argument("--precision",choices=["float64","float32"],default="float64")
    p.add_argument("--out",type=Path,default=Path("results/clocked"))
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    dtype=getattr(torch,a.precision)
    repair=Refresh("cuda",dtype)
    net=ClockedMemory("cuda",dtype)
    a.out.mkdir(exist_ok=True,parents=True)
    ok=True
    for turns in (False,True):
        r=check(net,repair,turns,a.steps,a.seed)
        path=a.out/f"refresh_{r['task']}_{a.precision}_n{a.steps}_s{a.seed}.json"
        path.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print(path,r["correct"],"correct",r["held"],"at reference and in pilot")
        ok=ok and (r["correct"]==r["decisions"] and r["held"]==50 and r["max_grid_error"]<.5
                   and max(r["versus_design"])<=1.e-5 and r["max_clean_gap"]<=1.e-5)
    if not ok:
        raise ArithmeticError("The precision test failed. See the measured deviations.")


if __name__=="__main__":
    main()
