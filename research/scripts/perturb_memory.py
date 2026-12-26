"""Replay an identical suffix after perturbing a single camera frame."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from lrt.kerr.perturb import FIELDS,MODES,response
from lrt.kerr.sensors import video_only
from lrt.kerr.training import load_net,dump


def summarize(out):
    report={}
    for i,mode in enumerate(MODES):
        ratio=out["ratio"][i]
        report[mode]=dict(median_ratio=np.median(ratio,axis=0).tolist(),
              max_ratio=ratio.max(axis=0).tolist(),peak_per_flight=ratio.max(1).tolist(),
              median_gain=np.median(out["gain"][i],axis=0).tolist(),
              max_gain=out["gain"][i].max(axis=0).tolist(),
              amplification=int((ratio[:,-1]>1.).sum()))
    return report


def run(x,model,step=7,horizon=30):
    return {k:v.cpu().numpy() for k,v in response(model,x,step,horizon).items()}


def worst_case(root,folder,stage,model):
    # Select over every measured clean sample, with no exclusion for suffix
    # length. When the last input was sampled only the next frame is available.
    candidates=[]
    audit=folder/("retention_dev" if stage=="dev" else "retention")
    if not (audit/"report.json").exists():
        return None
    report=json.loads((audit/"report.json").read_text(encoding="utf-8"))
    if report["signature"]["final"]!=sha256((folder/"model.pt").read_bytes()).hexdigest():
        raise ValueError("Stale audit")
    for name in ("","whirl_","dense_","polar_"):
        split=name+stage
        with np.load(audit/("final_clean_"+split+".npz")) as f:
            k=f["values"][:,5]
            j=int(k.argmax())
            candidates.append((float(k[j]),split,*map(int,f["keys"][j])))
    value,split,idx,s,n=max(candidates)
    with np.load(root/(split+".npz")) as data:
        frames=data["frames"]
        x=video_only(torch.as_tensor(frames[[idx,(idx+1)%len(frames)]]))
    t=s-1
    horizon=min(30,n-s)
    result=run(x,model,t,horizon)
    return dict(value=value,flight=idx,step=s,split=split,horizon=horizon,
         comparison_flight=(idx+1)%len(frames),
         modes={k:dict(gain=result["gain"][i,0].tolist(),ratio=result["ratio"][i,0].tolist())
               for i,k in enumerate(MODES)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--data",type=Path,default=Path("data/kerr"))
    p.add_argument("--stage",choices=["dev","test"],default="dev")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    path=a.data/(a.stage+".npz")
    identity=sha256(path.read_bytes()).hexdigest()
    with np.load(path) as sample:
        x=video_only(torch.as_tensor(sample["frames"][:16]))
    for folder in a.folders:
        model,cfg=load_net(folder,"cpu")
        measurements=run(x,model)
        report=summarize(measurements)
        spike=worst_case(a.data,folder,a.stage,model)
        report.update(split=a.stage,seed=cfg.seed,variant=cfg.variant,exposure=8,n=len(x),
                      horizon=30,fields=FIELDS,peak_metric_6=spike,flights_sha256=identity,
                      duplicate_max=float(measurements["duplicate_max"]),
                      checkpoint_sha256=sha256((folder/"model.pt").read_bytes()).hexdigest())
        root=folder/("impulse_"+a.stage)
        root.mkdir(exist_ok=True)
        dump(root/"summary.json",report)
        np.savez_compressed(root/"traces.npz",fields=FIELDS,modes=MODES,**measurements)
        print(folder,"median memory at 1,4,12,30 vs injection")
        for k in MODES:
            print(k,np.array(report[k]["median_ratio"])[[1,4,12,30]],"worst final",report[k]["max_ratio"][-1])
        if spike:
            print("peak",spike["value"],spike["split"],spike["flight"],spike["step"],
                  "small-impulse ratios",spike["modes"]["one_level"]["ratio"][:6],flush=True)


if __name__=="__main__":
    main()
