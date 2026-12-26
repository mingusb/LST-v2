"""Multi-stage fixed-point audit, distinct from matching two replays."""
import numpy as np


STAGES=("calibration","after_burn","after_teacher","after_student","clean","nav","free")
FLIGHT=("calibration","clean","nav","free")


def inspect(report):
    """All inputs recorded with the same frozen reference, in pilot units.

    'on_device' uses the deployed evaluator only. 'throughout' additionally
    counts the three sets of twelve originally logged training clips. On CPU
    the latter comparison deliberately crosses hardware and library kernels.
    """
    data=report["point"]
    point=np.asarray(report["burn_point"])
    if point.shape!=(50,) or not np.isfinite(point).all():
        raise ValueError("Missing fixed reference")
    stages={}
    for key in STAGES:
        v=data[key]
        errors=np.asarray(v["per_metric_worst"])
        if (errors.shape!=(50,) or not np.isfinite(errors).all() or
                errors.min()<0 or v["samples"]<=0 or (errors==0).sum()!=v["all_exact"]):
            raise ValueError("Bad point evidence for "+key)
        stages[key]=dict(observations=int(v["samples"]),worst=errors.tolist())
    def combine(keys):
        x=np.max([stages[k]["worst"] for k in keys],axis=0)
        n=sum(stages[k]["observations"] for k in keys)
        return dict(observations=n,exact=int((x==0).sum()),tight=int((x<=1.e-5).sum()),
                    near=int((x<=.1).sum()),worst=x.tolist())
    return dict(device=report["signature"]["device"],stages=stages,
                on_device=combine(FLIGHT),throughout=combine(STAGES))


def related(report,comparison):
    """Ensure that second-device evidence came from the same experiment."""
    if any(report[k]!=comparison[k] for k in ("variant","seed","sealed","locked")):
        raise ValueError("Comparison is from a different experiment")
    if any(report["signature"][k]!=comparison["signature"][k] for k in
            ("after_burn","final","profile","log","version","precision")):
        raise ValueError("Different weights, logs or measurement procedure")
    for k,v in report["records"].items():
        other=comparison["records"][k]
        if (v["flight_sha"]!=other["flight_sha"] or v["samples"]!=other["samples"]
                or v["split"]!=other["split"]):
            raise ValueError("Different data or sampling plan")
    if comparison["signature"]["device"]==report["signature"]["device"]:
        raise ValueError("Duplicate device")
    return inspect(comparison)
