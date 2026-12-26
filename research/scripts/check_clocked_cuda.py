"""Run a dedicated CUDA test of the constructed memory, separate from flight fits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from lrt import clocked
from lrt.kerr.clocked import ClockedMemory
from lrt.kerr.clocked import Register

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"viewer/data/controllers"


def check_gain(net,cue,*,turns=False):
    """Differentiate through the command, recurrence and all cache writes."""
    s=net.prime(cue,turns=turns)
    bit=~cue
    x=torch.cat((s.hidden[0],s.cache[0]))
    def transition(v):
        item=Register(v[:96][None],v[96:][None])
        new=(net.turn(bit,item) if turns else net(bit,item)).register
        return torch.cat((new.hidden[0],new.cache[0]))
    with torch.enable_grad():
        jac=torch.func.jacrev(transition)(x)
    expected=torch.zeros_like(jac)
    expected[:96,:96]=clocked.GAIN/96
    expected[:96,96:]=clocked.CACHE
    expected[96,:96]=1/96
    expected[97,96]=1.
    expected[98,97]=1.
    tol=2.e-12 if x.dtype==torch.float64 else 3.e-6
    torch.testing.assert_close(jac,expected,atol=tol,rtol=tol)
    torch.testing.assert_close(jac.sum(1),torch.ones_like(x),atol=tol,rtol=tol)
    return float((jac-expected).abs().max())


def verify_shallow(net,stream,turns):
    """Compare equivalent dynamics on a dedicated input, on the same CUDA device.

    The second and third paths always consume their own previous outputs.
    The folded network retains only its 264 hidden activations.
    """
    compare=net.initial.new_zeros((2,))
    probe=net.initial.new_zeros((1,128))
    probe[:,1::2]=clocked.BOUND/clocked.UNIT
    probe[:,::2]=-clocked.BOUND/clocked.UNIT
    for start in (False,True):
        cue=torch.full((1,),start,device=stream.device,dtype=torch.bool)
        state=net.prime(cue,turns=turns)
        direct=state
        folded=None
        for k in range(len(stream)):
            bit=stream[k:k+1]
            noise=probe if k%2 else -probe
            y=net(bit,state,turns=turns,error=noise)
            if folded is None:
                folded=net.shallow.features(bit,state,noise)
            else:
                folded=net.shallow.folded(bit,folded,turns=turns,error=noise)
            out=net.shallow.decode(folded,turns=turns)
            direct_out=net.shallow(bit,direct,turns=turns,error=noise)
            direct=Register(direct_out[:,:96],direct_out[:,96:])
            state=y.register
            reference=torch.cat((state.hidden,state.cache),dim=1)
            gap=torch.stack(((reference-direct_out).abs().amax(),(reference-out).abs().amax()))
            compare=torch.maximum(compare,gap)
    if not compare.isfinite().all():
        raise ArithmeticError("Nonfinite trajectory in the shallow comparison")
    return compare.tolist()


def verify(net,steps,seed,*,turns=False):
    if steps<8:
        raise ValueError("At least eight steps are required")
    model=json.loads((DATA/"coded.json").read_bytes())
    zones=json.loads((DATA/"zones.json").read_bytes())
    if model["pilot"]!=zones["profile"]:
        raise ValueError("The example and pilot use different measurement scales")
    for filename,recorded in model["sources"].items():
        src=(ROOT/filename).read_text(encoding="utf8").encode()
        if sha256(src).hexdigest()!=recorded:
            raise ValueError("Different instrument or example "+filename)
    f=net.initial.new_tensor
    target=f(model["reference"])
    scale=f(zones["scale"])
    low,high=f(zones["lower"]),f(zones["upper"])
    gen=torch.Generator(device=target.device).manual_seed(seed)
    stream=torch.randint(2,(steps+1,),generator=gen,device=target.device,dtype=torch.long).bool()
    # Calibration is the first complete window for a positive cue and
    # eight negative inputs (eight holds for the turn task). Every later window runs from its own previous state.
    zero=torch.zeros(1,dtype=torch.bool,device=target.device)
    jac_error=check_gain(net,~zero,turns=turns)
    shallow_errors=verify_shallow(net,stream[:-1],turns)
    ref=None
    matches=0
    worst=torch.zeros_like(target)
    outside=torch.zeros_like(target,dtype=torch.bool)
    peak=target.new_zeros(())
    for cue,data in ((~zero,zero.expand(9)),(zero,stream),(~zero,stream)):
        # For turns, reference labels come from an independent prefix sum.
        # Only the increment is passed to the recurrent update.
        labels=cue^(data.long().cumsum(0)%2).bool() if turns else data
        reg=net.prime(cue,turns=turns)
        recent=[]
        for t in range(len(data)-1):
            bit=labels[t:t+1]
            if turns:
                # Exercise alternating errors at the largest symmetric safe
                # integer radius for the difference of the two channels.
                sign=1 if t%2 else -1
                noise=target.new_full((1,),sign*(2*clocked.AMP-1)/clocked.UNIT)
                obs=net.turn(data[t:t+1],reg,error=noise)
            else:
                obs=net(data[t:t+1],reg)
            reg=obs.register
            result=obs.prediction[0]
            signs=2*torch.cat((cue,bit)).to(target.dtype)-1
            correct=f([4*clocked.CUE/clocked.UNIT,6*clocked.AMP/(32*clocked.UNIT)])*signs
            peak=torch.maximum(peak,(result[:2]-correct).abs().max())
            if not torch.equal(result[:2]>0,torch.cat((cue,bit))):
                raise ArithmeticError("Lost an answer")
            recent=recent[-7:]+[reg.hidden[0]]
            if t<7:
                continue
            values=net.diagnostics(obs,torch.stack(recent),data[t+1:t+2],
                        cue=cue,bit=bit,check_jacobians=t==7)
            if not values.is_cuda or not values.isfinite().all():
                raise ArithmeticError("Invalid CUDA measurement")
            if ref is None:
                ref=values.clone()
            else:
                matches+=1
            worst=torch.maximum(worst,((values-ref)/scale).abs())
            outside|=(values<low)|(values>high)
    expected=(target-ref).abs()/scale
    return dict(device=str(target.device),precision=str(target.dtype),steps=steps,seed=seed,
          windows=matches,network="clocked memory",task="turn" if turns else "copy",
          max_comparison_error=(2*clocked.AMP-1)/clocked.UNIT if turns else 0.,
          max_jacobian_error=jac_error,shallow_error=shallow_errors[0],folded_error=shallow_errors[1],
          torch=str(torch.__version__),reference=ref.tolist(),expected_error=expected.tolist(),
          diagnostic_delta=worst.tolist(),peak_readout_error=float(peak),
          retained=(worst<=1.e-5).sum().item(),inside=(~outside).sum().item(),
          joint=((worst<=1.e-5)&~outside).sum().item())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps",type=int,default=128)
    ap.add_argument("--task",choices=("copy","turn","both"),default="both")
    ap.add_argument("--seed",type=int,default=1739)
    ap.add_argument("--precision",choices=("float64","float32"),default="float64")
    ap.add_argument("--out",type=Path,default=Path("results/clocked"))
    args=ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. No host-side inference fallback.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    net=ClockedMemory("cuda",getattr(torch,args.precision))
    args.out.mkdir(parents=True,exist_ok=True)
    ok=True
    for task in (("copy","turn") if args.task=="both" else (args.task,)):
        result=verify(net,args.steps,args.seed,turns=task=="turn")
        path=args.out/f"cuda_{task}_{args.precision}_n{args.steps}_s{args.seed}.json"
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print(path,"steady",result["retained"],"in range",result["inside"],"both",result["joint"])
        print("Maximum errors for shallow and folded returns",result["shallow_error"],result["folded_error"])
        ok=ok and result["joint"]==50 and max(result["expected_error"])<=1.e-5
        ok=ok and max(result["shallow_error"],result["folded_error"])<=1.e-5
    if not ok:
        raise ArithmeticError("Incomplete transfer to CUDA. The recorded result is retained.")


if __name__=="__main__":
    main()
