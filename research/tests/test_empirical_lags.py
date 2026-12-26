import numpy as np
import pytest
from lrt.kerr.stationarity import empirical_lags,from_lags,gram,motion


def test_estimate_weights_flights_equally_and_does_not_cross_boundaries():
    rng=np.random.default_rng(211)
    x=rng.normal(size=(4,24,96)).cumsum(1)
    y=x-x.mean(-1,keepdims=True)
    y=y/np.linalg.norm(y,axis=-1,keepdims=True)
    expected=np.mean([[np.diagonal(row@row.T,k).mean() for k in range(8)] for row in y],0)
    estimate=empirical_lags(x)
    np.testing.assert_allclose(estimate,expected,atol=2.e-15,rtol=2.e-15)
    np.testing.assert_allclose(empirical_lags(x[::-1]*4.-10.),estimate)
    with pytest.raises(ValueError):
        empirical_lags(np.zeros_like(x))


def test_required_covariance_repair_disclosed_and_reproducible():
    point=np.full(50,.4)
    scale=np.full(50,.2)
    raw=np.array([1.,.9,-.8,.4,.5,.5,.5,.5])
    fitted=from_lags(point,scale,raw,shrink=.02)
    assert fitted["required_shrinkage"]>0.
    assert fitted["additional_shrinkage"]==.02
    assert fitted["minimum_eigenvalue"]>.02
    lag=np.array(fitted["lags"])
    restored=gram(lag)
    h=np.linalg.cholesky(restored)
    np.testing.assert_allclose(h@h.T,restored,atol=1.e-13)
    np.testing.assert_allclose(motion(lag,96,fitted["variance"]),fitted["values"])
    assert fitted["measured_lags"]==raw.tolist()
    with pytest.raises(ValueError):
        from_lags(point,scale,np.ones(7))
