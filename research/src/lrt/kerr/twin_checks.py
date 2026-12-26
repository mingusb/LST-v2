"""Independently verify the information available at paired return times."""
import math
import torch

from .sensors import PIXELS,angle_delta,decode_pose

OFFSETS=(-1,0,1,3,6,9)


def twin_indices(x,closure,azimuth):
    """Return paired times for all scored forecasts. Packet t predicts frame t+1."""
    n,steps=x.shape[:2]
    half=n//2
    if (not n or n%2 or closure.shape!=(n,steps) or azimuth.shape!=(n,steps+1)
            or not torch.isfinite(x).all() or not torch.isfinite(azimuth).all()):
        raise ValueError("Expected complete, finite antipodal pairs")
    t=closure.int().argmax(1)
    if (t<17).any() or (t+9>=steps).any() or not torch.equal(t[:half],t[half:]):
        raise ValueError("Insufficient or unpaired return interval")
    if x[:,8:,:PIXELS+1].count_nonzero():
        raise AssertionError("RGB or validity signal present in an interval without images")
    rows=torch.arange(n,device=x.device)
    for offset in (-1,9):
        recent=x[rows[:,None],t[:,None]+offset-torch.arange(8,device=x.device)]
        if not torch.equal(recent[:half],recent[half:]):
            raise AssertionError("Two histories must be identical over eight packets")
    if (x[rows,t,PIXELS+3]!=1).any():
        raise AssertionError("A tracker fix is required at lap return")
    when=t[:,None]+torch.tensor(OFFSETS,device=x.device)[None]
    target=azimuth[rows[:,None],when+1]
    separation=angle_delta(target[:half],target[half:]).abs()
    if (separation-math.pi).abs().max()>1.e-6:
        raise AssertionError("Targets must be antipodal at every score time")
    return when,target


def paired_angles(y,hidden,when,truth):
    """Per pair, preserve both errors and the angle between the forecasts."""
    n=len(y)//2
    rows=torch.arange(len(y),device=y.device)[:,None]
    selected=y[rows,when]
    predicted=decode_pose(selected)["pose"][...,2]
    # Keep the raw east vectors. atan2 on its own loses their distance
    # from the decision boundary through the origin.
    axis=torch.stack((selected[:n,...,2:4],selected[n:,...,2:4]),-2)
    error=torch.rad2deg(angle_delta(predicted,truth.to(predicted)).abs())
    distance=torch.rad2deg(angle_delta(predicted[:n],predicted[n:]).abs())
    h=hidden[rows,when]
    rms=(h[:n]-h[n:]).square().mean(-1).sqrt()
    result=dict(error=torch.stack((error[:n],error[n:]),-1),between_deg=distance,
                rms=rms,axis=axis,bearing=torch.stack((predicted[:n],predicted[n:]),-1))
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("Nonfinite prediction")
    return {k:v.detach().cpu().numpy() for k,v in result.items()}
