"""Publish only complete paired development audits and verified camera responses."""
import argparse
import base64
import csv
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

NAMES={
    "plain":"Unmodified",
    "heads":"Attention balancing",
    "two_size":"Drive magnitudes",
    "two_size_shape":"Magnitudes and channel shape",
    "fast_heads_past_cos":"Attention, magnitude and feedback angle",
    "fast_heads_shape_past":"Attention, shape and feedback angle",
    "fast_heads_shape":"Attention, shape and both angles",
    "fast_heads_moments":"Attention, moments and both angles",
    "fast_heads_past_moments":"Attention, moments and feedback angle",
    "fast_size_power":"Magnitude and spectral entropy",
    "fast_heads_past_spectrum":"Attention, spectral entropy and feedback angle",
    "fast_heads_size_power":"Attention, magnitude and spectral entropy",
    "fast_heads_size_moments":"Attention, magnitude and moments",
    "fast_shape_past":"Shape and feedback angle",
    "fast_moments":"Moments and both angles",
    "fast_past_moments":"Moments and feedback angle",
    "room_past_rolling":"Channel usage with feedback angle",
    "damped_shape_past":"Damped channel shape with feedback angle",
    "fast_heads_past_rolling":"Channel usage with feedback angle, 24 steps",
    "fast_heads_shape_past_rolling":"Shape and channel usage, 24 steps",
    "room_shape_past_rolling":"Shape and channel usage, 48 steps",
    "patient_shape_past_rolling":"Shape and channel usage, 144 steps",
    "quiet_shape_past_rolling":"Regularized shape and channel usage",
    "firm_shape_past":"Damped channel shape, 144 steps",
    "flow_short_shape_past":"Smooth shape and feedback angle",
    "flow_wide_shape_past":"Larger smooth steps with channel shape",
    "soft_short_shape_past":"Regularized smooth steps with channel shape",
    "smooth_short_shape_past":"Damped smooth steps with channel shape",
    "flow_short_moments":"Smooth steps with moments and both angles",
    "soft_wide_moments":"Regularized moments and both angles",
    "sheltered_narrow_shape":"Oriented attention and smooth channel shape",
    "sheltered_broad_shape":"Strong attention prior and smooth channel shape",
    "sheltered_reverse_shape":"Reversed attention prior and smooth channel shape",
    "flow_short_shape":"Smooth steps with shape and both angles",
    "soft_short_shape":"Regularized smooth shape with both angles",
    "soft_short_moments_rolling":"Smooth steps with channel usage",
    "sheltered_broad_moments_rolling":"Oriented attention with channel usage",
    "soft_short_shape_past_rolling":"Regularized shape and channel usage",
    "patient_shape_roll":"Channel usage with both angles",
    "quiet_shape_roll":"Regularized channel usage with both angles",
    "local_off_shape_hill":"Tail spread and shape, local correction",
    "early_off_shape_hill":"Tail spread and shape",
    "early_energy_shape_roll":"Energy during start-up and channel usage",
    "fill_full_hill_roll":"Tail spread and channel usage from start-up",
    "fill_power_hill_roll":"Energy during start-up, tails and channel usage",
    "fill_energy_hill_roll":"Tail spread and usage after energy calibration",
    "fill_full_shape_hill":"Tail spread and channel shape from start-up",
    "fill_energy_shape_roll":"Channel usage after energy calibration",
    "fill_full_shape_roll":"Channel shape and usage from start-up",
    "fill_power_shape_roll":"Energy and channel usage from start-up",
    "fill_paced_shape_roll":"Energy and shape from the first exposure",
    "fill_energy_hill_energy":"Tail spread and lag energy after calibration",
    "kernel24x100_off_shape_hill":"Tail spread with a continuous update",
    "kernel24x140_off_shape_hill":"Tail spread with a shorter continuous update",
    "anneal24x100t28_off_shape_hill":"Tail spread with 28 smooth steps",
    "anneal24x100t14_off_shape_hill":"Tail spread with 14 smooth steps",
    "anneal24x100t28_energy_hill_roll":"Tail spread and channel usage with 28 smooth steps",
    "anneal24x100t14_energy_hill_roll":"Tail spread and channel usage with 14 smooth steps",
    "anneal24x100t28_power_hill_roll":"Tail spread with early channel balancing",
    "log4x24t32_energy_shape_roll":"Channel usage with smoother product steps",
    "log4x24t32_power_shape_roll":"Channel usage with a balanced start",
    "margin_log4x24t32_energy_shape_roll":"Channel usage with a bounded second solve",
    "margin_log4x24t32_power_shape_roll":"Channel usage with a balanced start and second solve",
    "repair_log4x24t32_energy_shape_roll":"Channel usage with a fixed-radius retry",
    "margin_sheltered_narrow_shape":"Oriented attention with extra correction capacity",
    "margin_fast_heads_moments":"Moments with extra correction capacity",
    "repair_fast_heads_moments":"Moments with a fixed-radius retry",
}
ROOTS={"base":"controlled","refit":"controlled_refit","navigation":"controlled_nav",
       "extended":"controlled_extended","history":"controlled_history","nav_history":"controlled_nav_history"}
LABELS={"base":"Original pose head","refit":"Refitted pose head","navigation":"Navigation emphasis",
        "extended":"More training flights","history":"Causal pose history",
        "nav_history":"Pose history with more navigation flights"}
SCENES=["calibration:8:clean","dev:16:clean","dev:16:nav","dev:16:free"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def script(path,lhs,data):
    b=lhs+"="+json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":"))+";\n"
    tmp=path.with_suffix(".part")
    tmp.write_text(b,encoding="utf8")
    tmp.replace(path)


def impulses(root,seed,arm,case,experiment):
    trials={}
    for split in ("dev","whirl_dev"):
        parent=root/"controlled_response"/seed/arm/case/"cpu"/"base"/split/"8"
        if not (parent/"summary.json").exists():
            continue
        audit=read(parent/"summary.json")
        signature=experiment["weights"]
        # The first non-independent controller predates the optional
        # choice of coordinates. Its original setting is false.
        spec={"independent":False,**experiment["spec"]}
        if (audit["signature"]["final"]!=signature["final"] or
            audit["signature"]["profile"]!=signature["profile"] or audit["law"]!=spec):
            raise ValueError("Inconsistent intervention in impulse audit")
        with np.load(parent/"traces.npz") as raw:
            ratios=raw["ratio"]
        if (not np.isfinite(ratios).all() or not 2<=audit["n"]<=16 or ratios.shape!=(2,audit["n"],31)
            or audit["duplicate_max"]>1.e-6):
            raise ValueError("Invalid perturbation audit")
        trials[split]=[dict(n=len(r),median=np.median(r,axis=0).tolist(),worst=r.max(0).tolist(),
                            survivors=int((r[:,-1]>1).sum()),peak=float(r.max())) for r in ratios]
    return trials


def recovery(test):
    """Qualify on both shocks and both development sets, 16 ordinary approaches and 12 orbits."""
    reports=[row for split in ("dev","whirl_dev") for row in test.get(split,())]
    if not reports:
        return {"completed":False,"worst":None,"pass":False}
    sizes={"dev":16,"whirl_dev":12}
    complete=all(len(test.get(split,()))==2 and all(r["n"]==n for r in test[split])
                 for split,n in sizes.items())
    result=max(r["worst"][30] for r in reports)
    return {"completed":complete,"worst":result,"pass":complete and result<1.}


def check(report,file):
    if report["scenes"]!=SCENES:
        raise ValueError(f"Incompatible use of development cohorts in {file}")
    summary=report["summary"]
    data={}
    all_max=[]
    values=0
    stats=[]
    for spec in SCENES:
        entry=summary[spec]
        archive=file.parent/spec.replace(":","_")/"all.npz"
        if digest(archive)!=entry["archive"]:
            raise ArithmeticError("Record digest mismatch")
        with np.load(archive,allow_pickle=False) as arrays:
            z=arrays["values"]
            times=arrays["frames"]
            anchor=arrays["actual_reference"]
            scale=arrays["scale"]
            if not np.array_equal(arrays["burn"],z) or entry["paired"]["equal_values"]!=z.size:
                raise ArithmeticError("Checkpoint replays disagree")
            if np.array_equal(arrays["pose"],arrays["burn_pose"]):
                raise ArithmeticError("Expected a changed pose readout")
            if (not np.isfinite(z).all() or z.shape!=(entry["experiment"]["count"],
                        12 if spec.endswith(":free") else 40,50) or (scale<=0.).any()):
                raise ArithmeticError("Invalid development record")
            if any(entry["experiment"]["spec"].get(k) for k in ("angular","order")):
                raise ValueError("This board compares the original outcome law and reference only")
            if not (np.array_equal(anchor,entry["reference"]) and np.array_equal(scale,entry["scale"])
                    and np.array_equal(arrays["requested"],anchor)):
                raise ValueError("Setpoint or scale changed")
            if not np.array_equal(times,np.broadcast_to(np.arange(10,22) if spec.endswith(":free")
                   else np.arange(8,48),times.shape)):
                raise ValueError("Missing a required time point")
            departure=np.abs((z.astype(np.float64)-anchor)/scale)
            worst=departure.max(axis=(0,1))
            np.testing.assert_array_equal(worst,entry["operating"]["worst"])
            all_max.append(worst)
            values+=z.size
            compact={k:entry["forecast"][k] for k in ("angle_deg","radius_pct","rgb_mae","hold_mae")}
            stats.append(dict(forecast=compact,maximum=worst.tolist(),action=entry["average_drive"],
                         start=int(times[0,0]),length=z.shape[1],n=len(z),max_action=entry["largest_drive"],
                         mean_error=float(departure.mean())))
            data[spec]=base64.b64encode(np.ascontiguousarray(z,dtype="<f4").tobytes()).decode()
    peak=np.max(all_max,axis=0)
    if not np.array_equal(peak,report["worst"]) or values!=report["paired"] or values!=89600:
        raise AssertionError("Combined worst case or paired total differs")
    return stats,data,peak


def export(a):
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    package=dict(labels=LABELS,scenes=SCENES,groups=[],tolerance=1.e-5)
    for seed in a.seeds:
        for arm in a.variants:
            found=[]
            for kind,subdir in ROOTS.items():
                for case in NAMES:
                    file=a.root/subdir/seed/arm/case/"cpu/development.json"
                    if file.exists():
                        found.append((kind,case,file))
            if not found:
                continue
            if found[0][:2]!=("base","plain"):
                raise ValueError("Missing the unmodified model for "+arm)
            site=dict(seed=seed,variant=arm,trials=[])
            for kind,case,file in found:
                r=read(file)
                first=r["summary"][SCENES[0]]
                if not site["trials"]:
                    site.update(names=first["metrics"],reference=first["reference"],scale=first["scale"],
                                paired=r["paired"],points=r["vectors"],base=first["experiment"]["weights"]["final"])
                for entry in r["summary"].values():
                    if (entry["experiment"]["weights"]["final"]!=site["base"]
                        or entry["reference"]!=site["reference"] or entry["scale"]!=site["scale"]
                        or entry["metrics"]!=site["names"]):
                        raise ValueError("Comparison does not have a common base model")
                stats,data,worst=check(r,file)
                key=f"{arm}_{seed}_{kind}_{case}"
                trial=dict(name=NAMES[case],key=key,kind=kind,case=case,stats=stats,maximum=worst.tolist(),
                        exact=int((worst==0.).sum()),tight=int((worst<=1.e-5).sum()),loose=int((worst<=.1).sum()),
                        test=impulses(a.root,seed,arm,case,first["experiment"]),
                        referenceHash=site["base"],method=first["experiment"].get("method","automatic differentiation"))
                reference=site["trials"][0]["stats"] if site["trials"] else stats
                ratios=[s["forecast"][metric]/reference[i]["forecast"][metric]
                        for i,s in enumerate(stats) if i>0 for metric in ("angle_deg","rgb_mae")]
                trial["recovery"]=recovery(trial["test"])
                trial["passes"]=max(ratios)<=1.10
                trial["largest_ratio"]=max(ratios)
                trial["error"]=float(np.mean([s["mean_error"] for s in stats[1:]]))
                site["trials"].append(trial)
                script(out/(key+".js"),'window.controllerTrace["'+key+'"]',data)
                shutil_target=out/(key+".csv")
                shutil_target.write_bytes(file.with_suffix(".csv").read_bytes())
                print(key,trial["tight"],"accuracy",trial["passes"],"max ratio %.3f"%trial["largest_ratio"],flush=True)
            package["groups"].append(site)
    if not package["groups"]:
        raise ValueError("No complete controller audit")
    with (out/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["Model","Seed","Intervention","Readout","Exact","Within 1e-5","Within 0.1",
                   "Passed accuracy screen","Scenario","Mean bearing (deg)","Mean radius (%)","RGB MAE",
                   "Mean drive change","Largest drive change","Largest scaled deviation",
                   "Complete perturbation suite","Largest distance ratio at step 30","Passed recovery screen"])
        for group in package["groups"]:
            for t in group["trials"]:
                for k,s in zip(SCENES,t["stats"]):
                    y=s["forecast"]
                    writer.writerow([group["variant"],group["seed"],t["case"],t["kind"],t["exact"],
                                    t["tight"],t["loose"],t["passes"],k,y["angle_deg"],y["radius_pct"],
                                    y["rgb_mae"],s["action"],s["max_action"],max(s["maximum"]),
                                    t["recovery"]["completed"],t["recovery"]["worst"],t["recovery"]["pass"]])
    script(out/"index.js","window.controllerBoard",package)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("viewer/data/controllers"))
    p.add_argument("--seeds",nargs="+",default=["101"])
    p.add_argument("--variants",nargs="+",default=["closed_tangent","closed_path"])
    export(p.parse_args())
