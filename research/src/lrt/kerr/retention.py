"""Pointwise retention of all 50 raw measurements.

Keep three questions separate. Does optimizing the readouts move the internal
measurements on the same inputs? How much do they vary with the input? How
close are they to the original empirical target? No statistics are fed back
into predictions. Every network snapshot is scored independently.
"""
from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from ..criticality import CriticalityEngine, METRIC_NAMES
from ..monitor import score_snapshot
from .assessment import inputs,stream
from .sensors import video_only,SMALL,POSE

READOUT=("rgb.","transport.","extra_pose.")
LEVELS=(.01,.05,.1,.25,1.)


@dataclass(frozen=True)
class ProbePlan:
    split: str
    n: int
    mode: str="clean"
    stride: int=0


# Same clean cohort as audit_video. Additional stress tests have their own
# denominator and never contribute to the primary clean average.
LIVE=(ProbePlan("test",16),ProbePlan("whirl_test",8),ProbePlan("dense_test",4),
      ProbePlan("polar_test",2))
DEV=(ProbePlan("dev",16),ProbePlan("whirl_dev",8),ProbePlan("dense_dev",4),
     ProbePlan("polar_dev",2))
CAL=(ProbePlan("calibration",32,stride=8),ProbePlan("whirl_calibration",8,stride=8))


def compare_weights(burn,final):
    a,b=burn.state_dict(),final.state_dict()
    if a.keys()!=b.keys():
        raise ValueError("Different checkpoint structures")
    counts={}
    for group in ("core","readouts"):
        keys=[k for k in a if k.startswith(READOUT)==(group=="readouts")]
        changes=[k for k in keys if not torch.equal(a[k],b[k])]
        counts[group]=dict(tensors=len(keys),changed=len(changes),
                           entries=sum(a[k].numel() for k in keys),
                           changed_entries=sum(int((a[k]!=b[k]).sum()) for k in changes))
    return counts


def assert_lock(evidence):
    if evidence["core"]["changed"] or not evidence["readouts"]["changed"]:
        raise AssertionError("Unchanged readouts or changed dynamical weights after burn-in")


@torch.no_grad()
def run_plan(model,bank,plan,replay_cache=None,*,capture=True):
    """Post-hoc surprise always uses the next observed RGB for both models.

    A self-fed run consumes ten observations then generates its own inputs.
    Each withheld exposure is read only when scoring an already stored sample.
    """
    if model.training or plan.n>len(bank["frames"]) or not model.matched_probes:
        raise ValueError("Need an aligned eval model and enough flights")
    engine=CriticalityEngine(model.d_model,aligned=True)
    length=bank["frames"].size(1)
    stride=plan.stride or max(8,length//12)
    nav=None
    if plan.mode=="nav":
        if plan.n>32:
            raise ValueError("Use the first test shard to reproduce its instrument noise")
        nav,_=inputs({k:v[:32] for k,v in bank.items()},"nav",seed=9361)
    elif plan.mode not in ("clean","free"):
        raise ValueError(plan.mode)
    rows=[]
    errors=[]
    keys=[]
    forecasts=[]
    for i in range(plan.n):
        obs=video_only(bank["frames"][i:i+1])
        prefix=10 if plan.mode=="free" else None
        if prefix:
            if length<22:
                raise ValueError("Require 10 observed frames and 12 forecast targets")
            # Blank the entire withheld suffix. stream() only sees its shape.
            x=torch.cat((obs[:,:prefix],torch.zeros_like(obs[:,prefix:21])),1)
        else:
            x=nav[i:i+1] if nav is not None else obs[:,:-1]
        out,samples=stream(model,x,interval=stride,capture=capture,
                           feedback_after=prefix,replay_cache=replay_cache)
        for sample in samples:
            s=sample.step
            if prefix and s<prefix:
                continue
            values,_,err=score_snapshot(model,engine,sample,obs[:,s:s+1])
            keys.append((i,s,length))
            rows.append(values)
            errors.append(err)
            forecasts.append(out[0,s-1])
    values=torch.stack(rows).cpu().numpy()
    replay=torch.stack(errors).cpu().numpy()
    predicted=torch.stack(forecasts)
    if not np.isfinite(values).all() or not np.isfinite(replay).all() or np.max(replay)>.002:
        raise ArithmeticError("Nonfinite values or a mismatch replaying the cached hidden state")
    if not torch.isfinite(predicted).all():
        raise ArithmeticError("Nonfinite forecasts")
    # Hash the actual RGB predictions as an independent check that the
    # two scoring passes did not simply reuse the same readout.
    digest=hashlib.sha256(predicted[:,SMALL:].contiguous().cpu().numpy().tobytes()).hexdigest()
    pose_hash=hashlib.sha256(predicted[:,:POSE].contiguous().cpu().numpy().tobytes()).hexdigest()
    return dict(keys=np.array(keys,dtype=np.int32),values=values,errors=replay,
                forecast_sha256=digest,pose_sha256=pose_hash)


def checked(rows):
    x=np.asarray(rows,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=50 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite matrix of 50 metrics")
    return x


def medoid(calibration,profile):
    """Single observed vector nearest the median with *pre-existing* scales.

    It is a reference, never an input to training or an evaluation interval.
    """
    x=checked(calibration)
    d=(np.abs((x-np.median(x,axis=0))/profile.scale)*profile.weights).mean(1)
    i=int(np.argmin(d))
    return i,x[i].copy()


def compare_observations(burn,final):
    a,b=checked(burn),checked(final)
    if a.shape!=b.shape:
        raise ValueError("Mismatched paired observation counts")
    delta=np.abs(a-b)
    return dict(observations=len(a),equal_values=int((delta==0).sum()),values=a.size,
                equal_metrics=int((delta==0).all(0).sum()),max_abs=float(delta.max()),
                per_metric_max=delta.max(0).tolist())


def reference_stats(values,reference,profile):
    x=checked(values)
    center=np.asarray(reference,dtype=float)
    if center.shape!=(50,) or not np.isfinite(center).all():
        raise ValueError("Expected one finite frozen value per metric")
    s=np.asarray(profile.scale)
    error=np.abs((x-center)/s)
    pilot=np.abs((x-profile.center)/s)
    inside=(x>=profile.lower)&(x<=profile.upper)
    return dict(samples=len(x),exact_values=int((error==0).sum()),all_exact=int((error==0).all(0).sum()),
                all_constant=int((np.ptp(x,axis=0)==0).sum()),mean_abs_scaled=float(error.mean()),
                median_abs_scaled=float(np.median(error)),p95_abs_scaled=float(np.quantile(error,.95)),
                pilot_mean_abs_scaled=float(pilot.mean()),pilot_band_fraction=float(inside.mean()),
                within={str(e):float((error<=e).mean()) for e in LEVELS},
                always_within={str(e):int((error<=e).all(0).sum()) for e in LEVELS},
                mean=x.mean(0).tolist(),median=np.median(x,axis=0).tolist(),
                spread=(np.std(x,axis=0)/s).tolist(),minimum=x.min(0).tolist(),
                maximum=x.max(0).tolist(),per_metric_mae=error.mean(0).tolist(),
                per_metric_p95=np.quantile(error,.95,axis=0).tolist(),
                per_metric_worst=error.max(0).tolist(),
                per_metric_band=inside.mean(0).tolist(),
                per_metric_within_10=(error<=.1).mean(0).tolist())


def split_drift(values,keys,profile,seed=930117):
    """Equal-flight-weight late-minus-early shift. Resample whole flights.

    keys = split, flight id, frame number, movie length. A flight contributes
    one difference regardless of the number of recorded samples.
    """
    x=checked(values)
    if keys.shape!=(len(x),4):
        raise ValueError("Need one split, flight, frame and length for each sample")
    rows=[]
    labels,groups=np.unique(keys[:,:2],axis=0,return_inverse=True)
    for i in range(len(labels)):
        mask=(groups==i)
        early=mask&(keys[:,2]<=keys[:,3]//2)
        late=mask&~early
        if not early.any() or not late.any():
            raise ValueError("Each flight must have an early and late measurement")
        rows.append(x[late].mean(0)-x[early].mean(0))
    a=np.array(rows)/profile.scale
    rng=np.random.default_rng(seed)
    # Retain the design's flight mix within every bootstrap replicate.
    draw=np.concatenate([rng.choice(ids,size=(2000,len(ids))) for split in np.unique(labels[:,0])
                         for ids in [np.where(labels[:,0]==split)[0]]],axis=1)
    lo,hi=np.quantile(a[draw].mean(1),[.025,.975],axis=0)
    return dict(flights=len(a),signed=a.mean(0).tolist(),low=lo.tolist(),high=hi.tolist(),
                average_absolute_shift=float(np.abs(a.mean(0)).mean()),
                average_flight_absolute_shift=float(np.abs(a).mean()))


def tabulate(summary,profile):
    p=summary["point"]["clean"]
    d=summary["shift"]
    pairs=summary["paired"]
    return [dict(name=name,scale=profile.scale[i],goal=profile.center[i],
                 burn_point=summary["burn_point"][i],burn_mean=summary["burn_mean"][i],
                 clean_mean=p["mean"][i],clean_min=p["minimum"][i],clean_max=p["maximum"][i],
                 clean_mae_scales=p["per_metric_mae"][i],clean_p95_scales=p["per_metric_p95"][i],
                 clean_max_scales=p["per_metric_worst"][i],inside_pilot=p["per_metric_band"][i],
                 within_tenth_scale=p["per_metric_within_10"][i],
                 paired_teacher=pairs["teacher"]["per_metric_max"][i],
                 paired_student=pairs["student"]["per_metric_max"][i],
                 paired_clean=pairs["clean"]["per_metric_max"][i],
                 paired_nav=pairs["nav"]["per_metric_max"][i],
                 paired_free=pairs["free"]["per_metric_max"][i],
                 drift=d["signed"][i],lo=d["low"][i],hi=d["high"][i])
            for i,name in enumerate(METRIC_NAMES)]
