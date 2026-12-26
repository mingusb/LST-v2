import math

import numpy as np
import pytest
import torch

from lrt.kerr.sensors import INPUT,POSE,PIXELS
from lrt.kerr.twin_checks import paired_angles,twin_indices


def trial():
    x=torch.zeros(4,36,INPUT)
    phase=torch.zeros(4,37,dtype=torch.float64)
    phase[2:]=math.pi
    x[:,:8,:PIXELS+1]=1.
    x[:,21,PIXELS+3]=1.
    x[:,21,PIXELS+4:]=torch.randn(4,INPUT-PIXELS-4)
    return x,x[:,:,PIXELS+3]==1,phase


def test_no_packet_memory_implies_right_angle_pair_average():
    x,fix,phase=trial()
    t,truth=twin_indices(x,fix,phase)
    y=torch.zeros(4,36,POSE)
    y[:,:,2]=1
    h=torch.zeros(4,36,5)
    stats=paired_angles(y,h,t,truth)
    np.testing.assert_allclose(stats["error"].mean(-1),90.)
    assert not stats["rms"].any() and not stats["between_deg"].any()
    y[2:,:,2]=-1
    stats=paired_angles(y,h,t,truth)
    np.testing.assert_allclose(stats["error"],0.,atol=1.e-5)
    np.testing.assert_allclose(stats["between_deg"],180.)


@pytest.mark.parametrize("issue",["early","late","camera","target","fix"])
def test_rejects_paired_information_leaks_and_incomplete_return(issue):
    x,fix,phase=trial()
    if issue=="early":
        x[0,13,PIXELS+2]=.13
    if issue=="late":
        x[0,30,PIXELS+2]=.13
    if issue=="target":
        phase[0,31]=1.
    if issue=="camera":
        x[:,8,3]=1.
    if issue=="fix":
        x[2,21,PIXELS+3]=0
    with pytest.raises(AssertionError):
        twin_indices(x,fix,phase)
