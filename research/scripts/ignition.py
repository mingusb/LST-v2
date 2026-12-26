"""Verify and film the first held-out test orbit with one feedback-controlled burn."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from lrt.kerr.assessment import inputs
from lrt.kerr.corpus import load_bank
from lrt.kerr.ignition import reconstruct
from lrt.kerr.mission import trigger
from lrt.kerr.movies import film
from lrt.kerr.native import movie_camera
from lrt.kerr.sensors import PIXELS,POSE
from lrt.kerr.training import load_net,dump


@torch.no_grad()
def replay(model_folder,b,trial):
    """Rebuild the first scorer shard. Read camera packets until the trigger."""
    i=int(torch.where(~b["plunge"])[0][0])
    if not i<32 or int(trial["flight"][0])!=i:
        raise ValueError("The first eligible trial changed")
    model,cfg=load_net(model_folder,"cuda")
    x,_=inputs({k:v[:32].cuda() for k,v in b.items()},"nav",seed=9361)
    x=x[i:i+1]
    state=model.init_state(1,x.device)
    poses=[]
    for t in range(x.size(1)):
        y,state,_=model.step(x[:,t:t+1],state)
        poses.append(y[0,0,:POSE].clone())
        if len(poses)>=5:
            out=torch.stack(poses)
            k,missing=trigger(torch.atan2(out[:,3],out[:,2])[None],out.new_zeros(1))
            if not bool(missing[0]):
                break
    k=int(k.item())
    if bool(missing[0])!=bool(trial["timeout"][0]) or k!=int(trial["when"][0]):
        raise ArithmeticError("The causal trigger changed at batch size one")
    with np.load(model_folder/"scores/test_nav.npz") as score:
        original=score["encoded_pose"][i,:k]
    pose=out.cpu().numpy()
    dev=float(np.abs(pose-original).max())
    if dev>2.e-4 or not np.isfinite(dev):
        raise ArithmeticError(f"Replay discrepancy {dev}")
    if not np.array_equal(trial["launch"][0],b["state"][i,k].numpy()):
        raise ValueError("Mismatched launch state")
    exposures=x[0,:k].cpu().numpy()
    readings=[]
    for j,(pred,packet) in enumerate(zip(pose,exposures)):
        readings.append(dict(frame=j,target=j+1,armed=j>=4,visible=bool(packet[PIXELS]),
                 tracker=bool(packet[PIXELS+3]),prediction_deg=float(np.degrees(np.arctan2(pred[3],pred[2]))),
                 actual_deg=float(b["pose"][i,j+1,2].rad2deg()),triggered=j+1==k))
    summary=dict(pilot=cfg.variant,pilot_seed=cfg.seed,mode="nav",pilot_hash=hashlib.sha256(
                 (model_folder/"model.pt").read_bytes()).hexdigest(),first_observation=0,
                 forecast_max_error=dev,command_deg=0.,actual_deg=float(np.degrees(trial["realized"][0])),
                 expected_deg=float(np.degrees(trial["expected"][0])),trace=readings)
    return i,k,exposures,pose,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=Path("results/video/p1/101/full"))
    p.add_argument("--source",type=Path,default=Path("data/kerr/test.npz"))
    p.add_argument("--results",type=Path,default=Path("results/mission/test"))
    p.add_argument("--out",type=Path,default=Path("movies/ignition.mp4"))
    p.add_argument("--bank",type=Path,default=Path("data/kerr/burn.npz"))
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--ss",type=int,default=2)
    p.add_argument("--step",type=float,default=.062)
    a=p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    b=load_bank(a.source)
    with np.load(a.results.joinpath(*a.model.parts[-3:],"nav.npz")) as trial:
        i,k,exposures,pose,details=replay(a.model,b,trial)
        trajectory,report,event=reconstruct(b,i,k)
        difference=event.numpy()-np.append(trial["final"][0],trial["proper_time"][0])
    if np.max(np.abs(difference))>5.e-6:
        raise ArithmeticError("Propagation disagrees with the measured intervention")
    report.update(trajectory.check())
    report.update(origin="instrumented flight, re-exposed with an independent camera",
            time="dense samples in a nonuniform proper-time coordinate",navigation=details,
            max_event_difference=float(np.max(np.abs(difference))),fps=24,fov=72.,
            width=a.width,height=a.width//2,ss=a.ss,step=a.step,
            frames=int(trajectory.state.shape[1]),kind="ignition")
    root=a.results.joinpath(*a.model.parts[-3:],"first")
    root.mkdir(exist_ok=True,parents=True)
    dump(root/"events.json",report)
    with (root/"observations.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(details["trace"][0]))
        writer.writeheader()
        writer.writerows(details["trace"])
    camera=exposures[:,:PIXELS].reshape(-1,32,64,3)
    np.savez_compressed(root/"controller.npz",x=exposures,encoded_pose=pose,detector=camera,
                         trigger=k,flight=i)
    pitch=torch.zeros_like(trajectory.yaw)
    arrays={k:v.numpy() for k,v in vars(trajectory).items()}
    arrays.update(pose=trajectory.pose.numpy(),pitch=pitch.numpy())
    np.savez_compressed(root/"trajectory.npz",**arrays)
    print("Trigger",k,"from",len(exposures),"sparse inputs, predicted",details["expected_deg"],
          "realized",details["actual_deg"],"max replay difference",details["forecast_max_error"],
          "first dense frame inside",report["first_frame_inside"],"event error",report["max_event_difference"],
          flush=True)
    if a.prepare:
        return
    failures=film(a.out,trajectory,(a.width,a.width//2),24,ss=a.ss,fov=72.,fac=a.step,pitch=pitch[0])
    report.update(failed_rays=sum(failures),total_rays=a.width*(a.width//2)*a.ss**2*len(failures))
    dump(a.out.with_suffix(".json"),report)
    np.savez_compressed(a.out.with_suffix(".npz"),**arrays,unresolved=failures)
    if sum(failures):
        raise ArithmeticError("Unresolved rays in reconstructed film")
    # Label bank is separate from the original controller's observations.
    detector=movie_camera(a.out,"cuda").cpu().numpy()
    if detector.shape[1]!=report["frames"]:
        raise ArithmeticError("Inconsistent re-exposure")
    np.savez_compressed(a.bank,**arrays,frames=detector,config=json.dumps(report))
    dump(a.bank.with_suffix(".json"),report)


if __name__=="__main__":
    main()
