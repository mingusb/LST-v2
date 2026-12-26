"""Rational matrices for the error-correcting version of the 96-channel code.

The first 256 hinges use the same selectors as clocked.shallow. Twelve
hinges per scalar replace each old pair. All stored coefficients are
integer numerators, with the same divisors 96 and 128 as the clean map.
This file specifies linear maps only. Execution is in kerr/refresh.py.
"""
import numpy as np

RADIUS=5
CENTRE=29472
UNITS=304


def protected(spec,*,turns=False,restore=False):
    """Construct an update or a decoder of the previous state.

    Both have identical first layers. The decoder leaves the three tap
    positions where they are and reconstructs the previous sign at its
    previous site. Neither the site nor that sign is an external input.
    """
    if (spec.CUE*spec.WIDTH!=CENTRE or spec.SELECTORS!=256 or
            spec.UNIT!=256 or spec.WIDTH!=96 or spec.AMP!=172):
        raise ValueError("Different activity grid")
    base=spec.shallow(turns)
    f=np.zeros((UNITS,100),dtype=np.int64)
    b=np.zeros(UNITS,dtype=np.int64)
    y=np.zeros((99,UNITS),dtype=np.int64)
    f[:256]=base.first[:256]
    b[:256]=base.bias[:256]
    if restore:
        for j in range(32):
            for old in (0,1):
                pattern=spec.template(j,old)
                for bit in (0,1):
                    i=2*(4*j+2*old+bit)
                    y[:96,i]=64*pattern
                    y[:96,i+1]=-64*pattern
    else:
        y[:,:256]=base.last[:,:256]

    # For input x (sum of hidden channels or 96 times a tap), construct
    # clip(2x,-T,T) plus one triangular correction about each of ±T.
    # g(d)=[R(2d-2)-2R(2d-1)+2R(2d+1)-R(2d+2)]/2 is zero on integers.
    # On |d|<=1/2 it is d, retaining the local unit slope.
    sign=np.array([2,2,-2,-2]+[2]*8)
    bias=np.array([0,-CENTRE,0,-CENTRE]+[
        k-2*target for target in (CENTRE,-CENTRE) for k in (-2,-1,1,2)])
    twice=np.array([2,-2,-2,2]+[1,-2,2,-1]*2)
    for j in range(4):
        out=base.last[:,256+2*j].copy()
        if restore:
            out[:96]=128 if j==0 else 0
            out[96:]=0
            if j:
                out[95+j]=128
        if np.any(out%2):
            raise ValueError("Nonintegral decoder weights")
        group=slice(256+12*j,268+12*j)
        f[group]=sign[:,None]*base.first[256+2*j]
        b[group]=bias
        y[:,group]=(out[:,None]//2)*twice[None,:]
    return spec.ShallowWeights(f,b,y)
