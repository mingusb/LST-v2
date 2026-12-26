"""Check long memory when two histories have identical recent packets.

Generate all tracker and gyro draws together as in the main GPU benchmark.
Use the requested device for the entire controlled experiment. Save a new
version alongside the archived series that used host-side inference.
The post-burn check uses the original head, before fitting pose history.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_controller import sha
from control_path import deviations
from report_confirmation import load,signature,verify_head
from lrt.kerr.affine_replay import inspect_stream
from lrt.kerr.assessment import inputs
from lrt.kerr.corpus import load_bank
from lrt.kerr.deployment import rollout
from lrt.kerr.live import activate,PROFILE
from lrt.kerr.sensors import POSE,video_only
from lrt.kerr.training import dump
from lrt.kerr.twin_checks import OFFSETS,twin_indices,paired_angles

ARMS=("after_burn","original","history","burn_command","command","control")


def startup(lock,seed,arm,kind,case,device):
    folder=Path("results/video/p1")/seed/arm
    audit=load(folder/"retention_dev/report.json")
    base=audit["signature"]
    point=np.asarray(audit["burn_point"])
    unit=np.asarray(load(PROFILE)["scale"])
    heads={}
    specs={}
    for name in ("plain",case):
        heads[name]=verify_head(seed,arm,name,lock,base)
        path=Path("results/calibrated_readout")/seed/arm/name/kind/"readout.pt"
        for burn in (True,False):
            run=activate(folder,path,burn=burn,device=device)
            specs[name,burn]=run
    return specs,heads,base,point,unit


@torch.no_grad()
def observe(models,case,x,frames,times,target):
    """Compare three terminal heads with and without the same intervention."""
    data={}
    pairs={}
    for key,name,burn in (("after_burn","plain",True),("history","plain",False),
                          ("burn_command",case,True),("control",case,False)):
        camera=models[name,burn]
        capture=name==case
        traj,probes=rollout(camera.policy,x,camera.rule,every=int(capture),all_members=capture)
        y=traj["output"]
        hidden=traj["hidden"]
        hist=paired_angles(y,hidden,times,target)
        data.update({key+"_"+k:v for k,v in hist.items()})
        if not burn:
            # The terminal history adapter lives on the policy, leaving the
            # final model's own trained residual intact. Run that residual on
            # the identical state sequence, retaining the exact step shapes.
            net=camera.model
            trained=[]
            for z in hidden.split(1,dim=1):
                h=net.ln_f(z.contiguous())
                trained.append(net.unembed(h)[...,:POSE]+net.extra_pose(h))
            deployed=torch.cat(trained,1)
            torch.testing.assert_close(deployed[:,:7],y[:,:7,:POSE],atol=2.e-6,rtol=1.e-6)
            label="command" if capture else "original"
            actual=paired_angles(deployed,hidden,times,target)
            data.update({label+"_"+k:v for k,v in actual.items()})
        # Only the pose head can differ within either pair of networks.
        hashes={k:sha(v) for k,v in traj.items() if k!="output"}
        hashes["nonpose"]=sha(y[...,POSE:])
        if burn:
            pairs[name]=(hashes,sha(y[...,:POSE]))
        elif pairs[name][0]!=hashes or pairs[name][1]==sha(y[...,:POSE]):
            raise AssertionError("Mismatch outside pose readout, or missing readout")
        if capture:
            proof=inspect_stream(camera.policy,traj,probes,video_only(frames))
            if not np.array_equal(proof["frames"],np.broadcast_to(
                    np.arange(8,x.size(1)+1),proof["values"].shape[:2])):
                raise ArithmeticError("Skipped a valid eight-state window")
            data[key+"_replay"]=proof["replay"]
            data[key+"_values"]=proof["values"]
        del traj,probes,y,hidden
    if not np.array_equal(data["burn_command_values"],data["control_values"]):
        raise AssertionError("Criticality changed across the two checkpoints")
    return data


def run(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    trial=Path("results/controlled_confirm")/a.name
    lock=load(trial/"frozen.json")
    arm=lock["variant"]
    case=lock["setup"]["case"]
    split=a.split
    source=Path("data/kerr")/(split+".npz")
    kind=lock.get("readout","history")
    bank=load_bank(source,a.sensors)
    x,closures=inputs(bank,"twins")
    x=x.to(a.device)
    az=bank["pose"][:,:,2].to(a.device)
    when,target=twin_indices(x,closures.to(a.device),az)
    images=bank["frames"].to(a.device)
    del bank,closures
    if a.sensors=="cuda":
        torch.cuda.empty_cache()
    n=len(x)//2
    if split=="twins" and n!=64:
        raise ValueError("Expected all 64 independent pairs")
    shared=dict(sensors=a.sensors,sha_inputs=sha(x),sha_flights=signature(source),
             sha_lock=signature(trial/"frozen.json"),pairs=n,split=split,case=case,variant=arm,
             offsets=list(OFFSETS),steps=x.size(1),readout=kind,chunk=a.chunk,device=a.device,
             torch=str(torch.__version__),version=3)
    for seed in a.seeds:
        if int(seed) not in lock["seeds"]:
            raise ValueError("Seed not in frozen experiment")
        models,heads,base,point,scale=startup(lock,seed,arm,kind,case,a.device)
        header=dict(**shared,heads=heads,base=base["final"],seed=seed,
                    after_burn=base["after_burn"],profile=base["profile"])
        for model in models.values():
            model._check_device(x)
        header.update(calibration_device=base["device"],
                      calibration_sha256=signature(Path("results/video/p1")/seed/arm/"retention_dev/report.json"))
        folder=trial/"memory_v3"/split/a.sensors/a.device/seed
        folder.mkdir(parents=True,exist_ok=True)
        chunks=[]
        start=perf_counter()
        for first in range(0,n,a.chunk):
            ids=torch.arange(first,min(first+a.chunk,n),device=x.device)
            rows=torch.cat((ids,ids+n))
            meta=folder/f"block_{first:03d}.json"
            archive=meta.with_suffix(".npz")
            provenance=dict(header,rows=rows.tolist())
            if meta.exists():
                record=load(meta)
                if record["spec"]!=provenance or signature(archive)!=record["archive"]:
                    raise ValueError("Different comparison under the same filename")
                with np.load(archive) as old:
                    result=dict(old)
            else:
                result=observe(models,case,x[rows],images[rows],when[rows],target[rows])
                result.update(pairs=ids.cpu().numpy(),frames=when[ids].cpu().numpy(),
                      truth=torch.stack((target[ids],target[ids+n]),-1).cpu().numpy())
                tmp=archive.with_suffix(".part.npz")
                np.savez_compressed(tmp,**result)
                tmp.replace(archive)
                dump(meta,dict(spec=provenance,archive=signature(archive)))
            chunks.append(result)
            print(seed,first+len(ids),"of",n,"pairs",round(perf_counter()-start,1),"s",flush=True)
        keys=("pairs","frames","truth")
        angles={k:np.concatenate([b[k] for b in chunks]) for k in chunks[0] if
                k in keys or k.endswith(("_error","_between_deg","_rms","_bearing","_axis"))}
        if not np.array_equal(angles["pairs"],np.arange(n)):
            raise AssertionError("Some pairs were skipped")
        tofile=folder/"angles.npz"
        np.savez_compressed(tofile,**angles)
        v=np.concatenate([b["control_values"] for b in chunks])
        if v.shape!=(2*n,x.size(1)-7,50):
            raise AssertionError("Incomplete metric audit")
        result=deviations(v,point,scale)
        if not all(np.array_equal(b["burn_command_values"],b["control_values"]) for b in chunks):
            raise AssertionError("Nonidentical post-burn probes")
        keys=ARMS
        score_path=Path("results/video/p1")/seed/arm/"scores"/(split+".npz")
        cross=None
        if a.sensors=="cuda" and score_path.is_file():
            with np.load(score_path) as ref:
                original=angles["original_error"]
                values=np.stack([ref[f"t{j:+d}"] for j in OFFSETS],1)
                on_gpu=np.stack((values[:n],values[n:]),-1)
                discrepancy=float(np.abs(on_gpu-original).max())
                print("Max difference from full trained GPU baseline",discrepancy,"deg")
                if discrepancy>.05:
                    raise ArithmeticError("Unmatched original twin benchmark")
                cross=dict(max_error_deg=discrepancy,sha256=signature(score_path))
        means={k:angles[k+"_error"].mean((0,2)).tolist() for k in keys}
        report=dict(spec=header,reference=point.tolist(),scale=scale.tolist(),retention=result,
            errors=means,gpu_comparison=cross,identical=int(v.size),archive=signature(tofile),
            shards=[signature(p) for p in sorted(folder.glob("block_*.json"))])
        dump(folder/"summary.json",report)
        print("Held",result["tight"],"of 50 across",result["n"],"windows",flush=True)
        for k,row in means.items():
            print(k,np.round(row,2),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--name",default="path_moments")
    arg.add_argument("--seeds",nargs="+",default=["101"])
    arg.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    arg.add_argument("--sensors",choices=("cuda","cpu"),default="cuda")
    arg.add_argument("--split",choices=("twins","twins_dev"),default="twins")
    arg.add_argument("--chunk",type=int,default=16,choices=(4,8,16,32))
    run(arg.parse_args())
