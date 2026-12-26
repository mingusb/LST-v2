"""Post-hoc localization of residual spikes in a frozen deployment run.

This diagnostic uses the already inspected inputs. It does not revise the
original confirmation or count as a new independent evaluation.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from audit_controller import measure
from control_path import deviations,packets
from report_confirmation import load,signature,verify_head
from lrt.kerr.corpus import load_bank
from lrt.kerr.live import activate
from lrt.kerr.recovery import with_recovery
from lrt.kerr.training import dump


def diagnose(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    root=Path("results/controlled_confirm")/a.name
    lock=load(root/"frozen.json")
    model=lock["variant"]
    key=lock["setup"]["case"]
    head=lock.get("readout","history")
    seed=str(a.seed)
    source=Path("results/video/p1")/seed/model
    audit=load(source/"retention_dev/report.json")
    verify_head(seed,model,key,lock,audit["signature"])
    path=Path("results/calibrated_readout")/seed/model/key/head/"readout.pt"
    spec,=filter(lambda item:item.startswith(a.split+":") and item.endswith(":clean"),lock["cohorts"])
    size=int(spec.split(":")[1])
    label=spec.replace(":","_")
    old=root/head/seed/model/key/"cpu"/label
    before=load(old/"full.json")
    bank=Path("data/kerr")/(a.split+".npz")
    if (before["archive"]!=signature(old/"all.npz") or lock["bank_hashes"][a.split]!=signature(bank)
            or before["experiment"]["weights"]["readout"]!=signature(path)):
        raise ValueError("Mismatch with prior observations")
    x,flights,truth=packets(load_bank(bank,a.device),"clean",size)
    live=activate(source,path,device=a.device)
    live._check_device(x)
    # Recompute the unmodified baseline on the same execution device,
    # with the same batch shape and audit kernel as the second solve.
    # Prior host-side scores provide provenance only for a new GPU series.
    base_hash,baseline,base=measure(live.policy,live.rule,x,truth,flights,"clean",True)
    prior=base["values"]
    if a.device=="cpu":
        with np.load(old/"all.npz",allow_pickle=False) as z:
            if not np.array_equal(z["pose"],base["pose"]) or not np.array_equal(z["values"],prior):
                raise ArithmeticError("Failed to reproduce the original forecasts")
    policy=with_recovery(live.policy,ceiling=a.ceiling)
    log=[]
    def capture(rows,initial,corrected,v0,v1,r):
        tick=policy.recovery.calls//len(x)+7
        for j,i in enumerate(rows.tolist()):
            record=dict(flight_index=i,target=tick,first=float(v0[j]),last=float(v1[j]),
                    start=float(initial[j].norm()/r[j,0])*a.ceiling,end=float(corrected[j].norm()/r[j,0])*a.ceiling)
            log.append(record)
            if len(log)<8:
                print(record,flush=True)
    policy.recovery.on_event=capture
    _,scores,data=measure(policy,live.rule,x,truth,flights,"clean",True)
    new=data["values"]
    point=np.asarray(audit["burn_point"])
    scale=np.asarray(lock["scale"])
    peak=lambda values:deviations(values,point,scale)
    active=np.subtract(policy.active,1)
    def mistakes(values):
        abs_error=np.abs((values-point)/scale)[:,:,active]
        return int((abs_error.max(-1)>1.e-5).sum())
    first,last=peak(prior),peak(new)
    out=dict(name=a.name,seed=a.seed,old=signature(old/"all.npz"),frozen=signature(root/"frozen.json"),
       cap=policy.settings.limit*a.ceiling,events=log,before=first,after=last,score=scores,
       original=baseline,baseline_hashes=base_hash,device=a.device,miss_before=mistakes(prior),miss_after=mistakes(new),
       identical_positions=int((new==prior).all(-1).sum()))
    folder=Path("results/recovery/replications")/a.device/a.name/seed/("cap_"+str(a.ceiling))
    if a.split!="test":
        folder=folder/label
    out.update(cohort=spec,bank=signature(bank),reference_hash=signature(source/"retention_dev/report.json"))
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/(label+".npz"),original=prior,revised=new,reference=point,
                        scale=scale,pose=data["pose"],baseline_pose=base["pose"])
    dump(folder/"diagnostic.json",out)
    print("Same-input diagnosis",a.name,a.seed,first["tight"],"to",last["tight"],
          "misses",mistakes(prior),"to",mistakes(new),"of",first["n"],"forecasts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="path_moments")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--seed",type=int,default=202)
    p.add_argument("--ceiling",type=float,default=1.)
    p.add_argument("--split",choices=["test","whirl_test","dense_test","polar_test"],default="test")
    diagnose(p.parse_args())
