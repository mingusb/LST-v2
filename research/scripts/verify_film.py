"""Recompute every eligible movie query from two independently loaded checkpoints.

The two passes see the exact same floating-point detector values. Predictions
are completed before scoring the withheld next exposure. A camera-only film
can never contribute labels to a recurrent update.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lrt.criticality import CriticalityEngine,METRIC_NAMES
from lrt.kerr.assessment import stream
from lrt.kerr.native import movie_camera
from lrt.kerr.live import activate
from lrt.kerr.device_plan import check_reference,reference_path
from lrt.kerr.retention import compare_observations,reference_stats
from lrt.kerr.sensors import video_only,PIXELS,SMALL
from lrt.kerr.training import dump
from lrt.monitor import score_snapshot
from lrt.operating import OperatingProfile
from verify_retention import paired_models,digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local(value):
    return Path(value.replace("\\","/"))


def as_list(x):
    return np.asarray(x).tolist()


def camera_packets(folder,record,device,decode_device):
    """Verify timestamps, detector and channels against a fresh MP4 decode."""
    if record["blind"] or record["mode"]!="clean" or not record["source"]:
        raise ValueError("Expected an uninterrupted camera-only NV12/RGB flight")
    src=local(record["source"])
    with np.load(folder/"prediction.npz") as bank:
        detector=bank["detector"]
        indices=bank["target_frame"]
        if not np.array_equal(indices,np.arange(1,record["targets"]+1)):
            raise ValueError("Exposure indices out of order")
        if not bank["seen"].all() or len(detector)!=record["inputs"]:
            raise ValueError("Missing input")
        predicted=bank["output"]
        actual=bank["actual"]
        aux=bank["aux"]
        last=bank["final_detector"] if "final_detector" in bank.files else None
        inside=bank["error_actual"]
    decoded=movie_camera(src,decode_device)[0].cpu()
    if len(decoded)!=len(detector)+1:
        raise ValueError("Source video and estimator frame counts differ")
    compare=(decoded[:-1]-torch.from_numpy(detector)).abs()
    if not torch.isfinite(compare).all() or compare.max()>3.e-6:
        raise ValueError(f"Source detector mismatch {compare.max()}")
    last=decoded[-1].numpy() if last is None else last
    if not np.allclose(last,decoded[-1].numpy(),rtol=0.,atol=3.e-6):
        raise ValueError("Final exposure mismatch")
    if decode_device.startswith("cuda") and not torch.equal(decoded[:-1],torch.from_numpy(detector)):
        raise ValueError("Source detector changed on the original device")
    original=torch.from_numpy(np.concatenate([detector,last[None]],0))
    obs=video_only(original.unsqueeze(0).to(device))
    if not np.array_equal(obs[0,:-1,PIXELS:].cpu().numpy(),aux):
        raise ValueError("Camera auxiliary fields mismatch")
    rounded=(original[1:]*255.).round().clamp(0,255).byte().numpy()
    if not np.array_equal(rounded,actual):
        raise ValueError("Next target mismatch")
    return obs,predicted,inside,dict(movie=digest(src),archive=digest(folder/"prediction.npz"),
               detector_device=decode_device,detector_max=float(compare.max()))


@torch.no_grad()
def trace(model,observations,active=None,archive=None):
    if not model.matched_probes or model.training:
        raise ValueError("Need an aligned evaluation network")
    if active is None:
        forecast,snapshots=stream(model,observations[:,:-1],interval=1,capture=False)
    else:
        state,snapshots=active.sequence(observations[:,:-1],every=1)
        model=active.model
        forecast=state["output"]
        with np.load(archive) as saved:
            for key,item in (("hidden","hidden"),("correction","action"),("gate","gate")):
                if not np.array_equal(state[key][0].cpu().numpy(),saved["control_"+item]):
                    raise ArithmeticError("Controlled film replay mismatch for "+key)
    if [s.step for s in snapshots]!=list(range(8,observations.size(1))):
        raise ValueError("Incomplete measurement interval")
    engine=CriticalityEngine(model.d_model,aligned=True)
    values,errors=[],[]
    for s in snapshots:
        row,_,err=score_snapshot(model,engine,s,observations[:,s.step:s.step+1])
        values.append(row)
        errors.append(err)
    metrics=torch.stack(values)
    replay=torch.stack(errors)
    if not (metrics.isfinite().all() and forecast.isfinite().all() and
            replay.isfinite().all() and replay.max()<=.002):
        raise ArithmeticError("Nonfinite data or hidden-state playback failed")
    return forecast[0].cpu().numpy(),metrics.cpu().numpy(),float(replay.max())


def evaluate(args,name):
    t0=perf_counter()
    def say(*items):
        print(name,"%.1fs"%(perf_counter()-t0),*items,flush=True)
    folder=args.movies/name
    record=read(folder/"inference.json")
    weights=local(record["model"])
    meta=read(weights/"training.json")
    if record.get("device",args.device)!=args.device:
        raise ValueError("Use the recorded inference device")
    controller=record.get("controller")
    if controller is not None:
        source,calibration=reference_path(weights,args.device,
            pinned=controller.get("calibration_device",controller["device"]))
        check_reference(controller,args.device,calibration,digest(source))
    else:
        calibration=args.device
        prefix="retention_cuda" if args.device.startswith("cuda") else "retention"
        source=weights/(prefix+"_dev")/"report.json"
        if not source.is_file():
            source=weights/prefix/"report.json"
    burn,final,cfg,burn_file,recovered=paired_models(weights,args.device,meta,say)
    report=read(source)
    sig=report["signature"]
    if (record["weights_sha256"]!=sig["final"] or sig["final"]!=digest(weights/"model.pt")
        or sig["after_burn"]!=digest(burn_file) or sig["profile"]!=digest(args.profile)
        or sig["device"]!=calibration or sig["log"]!=digest(weights/"training.json")
        or sig["precision"]!=torch.get_float32_matmul_precision()):
        raise ValueError("Incompatible checkpoint, device, precision or reference")
    profile=OperatingProfile.read(args.profile)
    ref=np.asarray(report["burn_point"])
    # Freeze the calibration point before inspecting the first frame.
    obs,published,inside,origin=camera_packets(folder,record,args.device,args.decode)
    say("Decoded and verified",len(published),"forecasts",origin["detector_max"])
    early=live=None
    if controller is not None:
        file=local(controller["path"])
        live=activate(weights,file,profile=args.profile,device=args.device)
        early=activate(weights,file,burn=True,profile=args.profile,device=args.device)
        if json.loads(json.dumps(live.provenance))!=controller:
            raise ValueError("The controller, pose readout or reference has changed")
    before,a,e1=trace(burn,obs,early,folder/"prediction.npz")
    say("Scored post-burn")
    deployed,b,e2=trace(final,obs,live,folder/"prediction.npz")
    replay=np.max(np.abs(deployed-published),axis=0)
    if not np.isfinite(replay).all() or replay.max()>.002:
        raise ArithmeticError(f"Forecast replay mismatch {replay.max()}")
    old=reference_stats(a,ref,profile)
    current=reference_stats(b,ref,profile)
    same=compare_observations(a,b)
    if report["locked"] and same["equal_metrics"]!=50:
        raise AssertionError("Paired movie changed after burn")
    equal_rgb=np.array_equal(before[:,SMALL:],deployed[:,SMALL:])
    if final.sealed and not equal_rgb:
        raise AssertionError("Locked RGB stream has changed")
    if np.array_equal(before[:,:SMALL],deployed[:,:SMALL]):
        raise AssertionError("Pose training is missing from this replay")
    frames=np.arange(8,len(obs[0]))
    cut=inside[frames-1].astype(bool)
    regions={k:reference_stats(b[ix],ref,profile) for k,ix in
        (("outside",~cut),("inside",cut)) if ix.any()}
    evidence=dict(variant=cfg.variant,seed=cfg.seed,signature=sig,origin=origin,reference=ref.tolist(),
        controller=controller,device=args.device,calibration_device=calibration,
        metrics=METRIC_NAMES,scale=as_list(profile.scale),start=8,stop=int(frames[-1]),
        after_burn=old,final=current,regions=regions,paired=same,
        rgb_equal=equal_rgb,locked=report["locked"],sealed=final.sealed,reproduced=recovered,
        max_hidden_replay=max(e1,e2),output_max=float(replay.max()),
        rgb_max=float(replay[SMALL:].max()),pose_max=float(replay[:SMALL].max()))
    dump(folder/("maintenance"+args.suffix+".json"),evidence)
    np.savez_compressed(folder/("maintenance"+args.suffix+".npz"),
             frames=frames,after_burn=a,final=b,reference=ref,scale=profile.scale,inside=cut)
    with (folder/("maintenance"+args.suffix+".csv")).open("w",encoding="utf-8",newline="") as f:
        rows=csv.writer(f)
        rows.writerow(["target","inside","checkpoint",*METRIC_NAMES])
        for tag,line in (("fixed reference",ref),("pilot scale",profile.scale),("pilot point",profile.center)):
            rows.writerow(["","",tag,*line])
        for t,left,right,flag in zip(frames,a,b,cut):
            rows.writerow([t,int(flag),"after burn",*left])
            rows.writerow([t,int(flag),"deployed",*right])
    if not args.suffix:
        args.site.mkdir(parents=True,exist_ok=True)
        payload={k:evidence[k] for k in ("variant","seed","metrics","reference","scale",
                 "start","stop","locked","sealed","output_max","max_hidden_replay","rgb_equal")}
        if controller:
            payload["controller"]={k:controller[k] for k in ("case","sha256","history_lags","law")}
        payload.update(weights=sig["final"],device=args.device,calibration_device=calibration,exact=current["all_exact"],
              tight=int(np.sum(np.asarray(current["per_metric_worst"])<=1.e-5)),
              near=current["always_within"]["0.1"],paired=same["equal_metrics"],
              burn=a.tolist(),deploy=None if np.array_equal(a,b) else b.tolist())
        compact=json.dumps(payload,separators=(",",":"),allow_nan=False)
        target=args.site/(name+".maintenance.js")
        target.write_text('window.filmAudit['+json.dumps(name)+']='+compact+";\n",encoding="utf-8")
    say(f'{len(b)} windows | {same["equal_metrics"]} rows match burn replay | '
        f'{current["all_exact"]} exact, {current["always_within"]["0.1"]} within 0.1 of point | '
        f'prediction replay max {replay.max()}')


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("films",nargs="+")
    ap.add_argument("--movies",type=Path,default=Path("movies"))
    ap.add_argument("--site",type=Path,default=Path("viewer/data/films"))
    ap.add_argument("--profile",type=Path,default=Path("results/video_calibration/p1/profile.json"))
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--decode",default="cuda")
    ap.add_argument("--suffix",default="",help="Alternate measurement, preserve the primary site record")
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for name in args.films:
        evaluate(args,name)
