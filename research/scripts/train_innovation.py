"""Fit readouts of controlled states only. All pilot and LRT weights stay fixed."""
import argparse
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from torch.nn import functional as F
from control_drive import digest,decode
from lrt.kerr.innovation import Decoder,features,pose_prediction
from lrt.kerr.sensors import angle_delta
from lrt.kerr.training import load_net,dump


def load_features(root,model,path,order,reference,signature,labels,train):
    if not path.startswith("train_") and "_train_" not in path and train:
        raise ValueError("Use only training states for training")
    f=torch.load(root/(path+".pt"),weights_only=True,map_location="cpu")
    sig=f["signature"]
    if (sig["model"]!=signature["model"] or sig["motion"]!=signature["motion"]
            or sig["order"]!=order or sig["variant"]!=model.variant):
        raise ValueError("Training features do not belong to this deployment")
    if train and sig["split"] not in ("train","whirl_train","dense_train","polar_train"):
        raise ValueError("Invalid fit split")
    if train:
        labels[path]=digest(root/(path+".pt"))
    h=f["observed"]
    return features(h,reference,order),f["teacher"],f["pose"],h


def angular_error(y,label):
    a=lambda t:torch.atan2(t[...,3],t[...,2])
    return torch.rad2deg(angle_delta(a(y),a(label))).abs()


@torch.no_grad()
def evaluate(model,dec,data,device):
    x,teacher,y,controlled=data
    x,teacher,y,controlled=(t.to(device) for t in data)
    fake=y.new_zeros(y.shape)
    recovered,offset=dec(x)
    t=pose_prediction(model,teacher,fake)
    p=pose_prediction(model,controlled,fake)
    r=pose_prediction(model,recovered,offset)
    def metrics(pred,label):
        return dict(radius=float((pred[...,0]-label[...,0]).clamp(-8.,8.).expm1().abs().mean()*100),
                    bearing=float(angular_error(pred,label).mean()))
    scores={}
    for name,pred in (("original",t),("naive",p),("readout",r)):
        scores[name]={"all_steps":metrics(pred,y),"after_eight":metrics(pred[:,7:],y[:,7:])}
    scores["cosine"]=float(F.cosine_similarity(model.ln_f(teacher),model.ln_f(recovered),dim=-1).mean())
    return scores


def fit(model,view,training,c):
    torch.manual_seed(c.seed)
    gen=torch.Generator(device=c.device).manual_seed(c.seed+32)
    decoder=Decoder(view=view).to(c.device)
    opt=torch.optim.AdamW(decoder.parameters(),lr=c.lr)
    data=[t.to(c.device) for t in training]
    w=model.pose_weight
    history=[]
    start=perf_counter()
    for j in range(1,c.steps+1):
        idx=torch.randint(len(data[0]),(c.batch,),device=c.device,generator=gen)
        x,t,y=[a[idx] for a in data]
        code,delta=decoder(x)
        pred=pose_prediction(model,code,delta)
        task=(w*F.smooth_l1_loss(pred,y,beta=.22,reduction="none")).mean()
        latent=(model.ln_f(code)-model.ln_f(t)).square().mean()
        loss=task+.32*latent+.02*delta.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.)
        lr=c.lr*min(1.,j/70.)*(.10+.90*(1.+math.cos(math.pi*j/c.steps))/2.)
        opt.param_groups[0]["lr"]=lr
        opt.step()
        if j%400==0 or j in (1,c.steps):
            value=float(loss.detach())
            if not math.isfinite(value):
                raise ArithmeticError("Nonfinite readout objective")
            history.append(dict(step=j,total=value,task=float(task.detach()),latent=float(latent.detach()),lr=lr))
            print(view,j,"%.2fs loss %.5f"%(perf_counter()-start,value),flush=True)
    return decoder.eval(),history


def run(c):
    model,params=load_net(c.folder,c.device)
    model.requires_grad_(False)
    reference=decode(c.motion)["candidate"]
    root=c.features/str(params.seed)/params.variant/("lag"+str(c.order))
    provenance=dict(model=digest(c.folder/"model.pt"),motion=digest(c.motion),order=c.order,
                    batch=c.batch,seed=c.seed,lr=c.lr,steps=c.steps,training={})
    load=lambda path,is_train:load_features(root,model,path,c.order,reference,provenance,provenance["training"],is_train)
    training=None
    if not c.evaluate:
        examples=[load(name,True) for name in c.train]
        training=tuple(torch.cat([e[k].flatten(0,1) for e in examples]) for k in range(3))
        print("Training observations",len(training[0]),flush=True)
    dev={name:load(name,False) for name in c.splits}
    for name in c.views:
        dest=root/c.tag/name
        dest.mkdir(parents=True,exist_ok=True)
        path=dest/"decoder.pt"
        if path.exists():
            old=torch.load(path,map_location=c.device,weights_only=True)
            if c.evaluate:
                provenance["training"]=old["provenance"]["training"]
            if old["provenance"]!=provenance or old["view"]!=name:
                raise ValueError("Mismatched fit or checkpoint")
            decoder=Decoder(view=name).to(c.device).eval()
            decoder.load_state_dict(old["weights"])
        elif c.evaluate:
            raise FileNotFoundError(path)
        else:
            decoder,history=fit(model,name,training,c)
            torch.save(dict(view=name,weights=decoder.state_dict(),provenance=provenance),path)
            dump(dest/"fit.json",dict(history=history,provenance=provenance,
                      n=sum(q.numel() for q in decoder.parameters()),view=name))
        for kind,data in dev.items():
            result=evaluate(model,decoder,data,c.device)
            result.update(decoder=digest(path),data=digest(root/(kind+".pt")))
            dump(dest/(kind+".json"),result)
            brief=[round(result[view]["after_eight"]["bearing"],2) for view in ("original","naive","readout")]
            print(name,kind,"bearing original / naive / readout",brief,
                  "radius",round(result["readout"]["after_eight"]["radius"],2),"cosine",round(result["cosine"],4),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folder",type=Path,default=Path("results/video/p1/101/closed_tangent"))
    a.add_argument("--motion",type=Path,default=Path("results/motion_point.json"))
    a.add_argument("--features",type=Path,default=Path("results/innovation"))
    a.add_argument("--device",default="cpu")
    a.add_argument("--tag",default="first")
    a.add_argument("--order",type=int,default=7)
    a.add_argument("--seed",type=int,default=7801)
    a.add_argument("--lr",type=float,default=.001)
    a.add_argument("--batch",type=int,default=192)
    a.add_argument("--steps",type=int,default=1800)
    a.add_argument("--train",nargs="+",default=["train_clean_512","whirl_train_clean_64"])
    a.add_argument("--splits",nargs="+",default=["dev_clean_32","whirl_dev_clean_12"])
    a.add_argument("--views",nargs="+",default=["motion","state","innovation"],
                   choices=["state","innovation","motion"])
    a.add_argument("--evaluate",action="store_true")
    args=a.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(args)
