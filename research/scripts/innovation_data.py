"""Generate paired training and evaluation states for the motion readout."""
import argparse
from pathlib import Path
import time
import torch
from control_drive import digest,decode
from lrt.kerr.assessment import inputs
from lrt.kerr.corpus import load_bank
from lrt.kerr.training import load_net
from lrt.kerr.innovation import paired_states
from lrt.kerr.governor import GramMotion
from lrt.kerr.sensors import encode_pose,video_only


@torch.no_grad()
def collect(c,model,params,law,split,n,mode):
    path=c.data/(split+".npz")
    signature=dict(source=digest(path),model=digest(c.folder/"model.pt"),split=split,
              motion=digest(c.motion),order=law.order,n=n,mode=mode,
              device=c.device,chunk=c.batch,variant=params.variant,seed=params.seed)
    dest=c.output/str(params.seed)/params.variant/("lag"+str(c.order))
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/f"{split}_{mode}_{n}.pt"
    if file.exists():
        old=torch.load(file,weights_only=True,map_location="cpu")
        if old["signature"]!=signature:
            raise ValueError("Different data at "+str(file))
        print("Verified existing",file,flush=True)
        return
    origin=time.perf_counter()
    bank=load_bank(path)
    if n>len(bank["frames"]):
        raise ValueError(f"{n} flights requested, have {len(bank['frames'])}")
    states=[]
    labels=[]
    references=[]
    worst=0.
    for k in range(0,n,c.batch):
        z={key:value[k:k+c.batch].to(c.device) for key,value in bank.items()}
        # Observe the same first shard for the comparison with mission scores.
        x=video_only(z["frames"][:,:-1]) if mode=="clean" else inputs(z,"nav")[0]
        stop=min(len(x),n-k)
        actual,teacher,err=paired_states(law,x[:stop])
        states.append(actual.cpu())
        references.append(teacher.cpu())
        labels.append(encode_pose(z)[:stop,1:].cpu())
        worst=max(worst,err)
        if k==0 or (k+stop)%128==0 or k+stop==n:
            print(split,mode,k+stop,n,"%.1fs"% (time.perf_counter()-origin),"max",worst,flush=True)
    data=dict(signature=signature,observed=torch.cat(states),teacher=torch.cat(references),
              pose=torch.cat(labels),worst=worst)
    tmp=file.with_suffix(".partial.pt")
    torch.save(data,tmp)
    tmp.replace(file)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    a.add_argument("--data",type=Path,default=Path("data/kerr"))
    a.add_argument("--motion",type=Path,default=Path("results/motion_point.json"))
    a.add_argument("--output",type=Path,default=Path("results/innovation"))
    a.add_argument("--batch",type=int,default=32)
    a.add_argument("--order",type=int,default=7)
    a.add_argument("--device",default="cpu")
    a.add_argument("--cases",nargs="+",default=["train:512:clean","dev:32:clean",
              "whirl_train:64:clean","whirl_dev:12:clean"])
    c=a.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model,params=load_net(c.folder,c.device)
    model.requires_grad_(False)
    frozen=decode(c.motion)
    if not model.sealed or params.profile_hash!=frozen["profile"]:
        raise ValueError("Require the matching closed-loop reference model")
    law=GramMotion(model,frozen["candidate"],c.order)
    for spec in c.cases:
        split,n,mode=spec.split(":")
        if mode not in ("clean","nav"):
            raise ValueError(mode)
        collect(c,model,params,law,split,int(n),mode)
