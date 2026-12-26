"""Protect the strict maximum and independence of the bounded re-solve comparison."""
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("report_fresh")


def sample(n=3):
    return dict(header="paired",hashes="original",values=np.ones((n,40,50)),
                pose=np.zeros((n,47,2)),thrust=np.ones((n,40)),
                angle_deg=np.zeros(n),rgb_mae=np.ones(n),hold_mae=np.ones(n),radius_pct=np.ones(n))


def test_separate_replay_from_steady_and_keep_single_excursions(report):
    values=np.zeros((3,40,50))
    point=np.zeros(50)
    scale=np.ones(50)
    scale[11]=.1
    values[:,:,18]=report.TOL
    values[1,35,11]=report.TOL*.101
    times=np.tile(np.arange(8,48),(3,1))
    dist=report.deviations(values,values.copy(),point,scale,times)
    score=report.scan(dist)
    assert score["equal"]==6000
    assert (score["steady"],score["exact"],score["median"])==(49,48,50)
    assert score["by_flight"]==[50,49,50]
    assert score["max_frame"][11]==43 and score["max_row"][11]==1
    assert score["counts"][49:]==[1,119]
    for corrupt,frames in ((values+1.e-14,times),(values,times[:,::-1])):
        with pytest.raises(ValueError):
            report.deviations(values,corrupt,point,scale,frames)


def test_unaffected_camera_flights_and_earlier_exposures_are_immutable(report):
    a,b=sample(),sample()
    event=dict(row=33,frame=24,start=1.,end=1.45,old=.007,new=1.e-7)
    report.cross_check(a,b,[],32)
    b["values"][1,16,19]=.6
    b["angle_deg"][1]=3.
    b["pose"][1,23]=1.
    b["hashes"]="changed"
    report.cross_check(a,b,[event],32)
    with pytest.raises(AssertionError):
        report.cross_check(a,b,[],32)
    with pytest.raises(AssertionError):
        report.cross_check(a,b,[dict(event,frame=25)],32)
    with pytest.raises(ValueError):
        report.cross_check(a,b,[dict(event,end=1.51)],32)
    with pytest.raises(ValueError):
        report.cross_check(a,b,[event,event],32)
    b["rgb_mae"][0]+=.001
    with pytest.raises(AssertionError):
        report.cross_check(a,b,[event],32)


def test_whole_flight_uncertainty_keeps_the_pairing(report):
    original=np.arange(96,dtype=float)
    d=report.paired(original,original+.25)
    assert (d["up"],d["down"])==(96,0)
    assert d["delta"]==d["low"]==d["high"]==.25
    assert report.paired(original,original)["worst"]==0.
