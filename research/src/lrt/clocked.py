"""A clocked 96-channel memory. Geometry and operator specification only.

The two integer profiles were selected using the published pilot intervals.
Their sums vanish exactly. Scaling uses 256 grid units per real unit.
The model implementing these operators lives in kerr/clocked.py.
"""
from dataclasses import dataclass

import numpy as np

WIDTH=96
SLOTS=32
LENGTH=8
UNIT=256
CUE=307
AMP=172
A=np.array([1042,1061,1043,990,903,780,619,423,201,-32,-256,-452,-604,-704,-757,-773,-769,-762,-762,-771,-778,-769,-723,-627,-473,-267,-24,233,479,693,860,976],dtype=np.int64)
B=np.array([293,240,158,57,-52,-154,-235,-282,-288,-248,-169,-63,52,156,229,257,236,167,65,-52,-163,-247,-292,-289,-242,-159,-53,59,163,245,297,314],dtype=np.int64)
ALPHA=5./16.
BETA=9./16.
RHO=7./20.
GAIN=ALPHA*RHO             # 7/64 of the current cue
CACHE=(1.-GAIN)/3.         # 19/64 of each of three older cues
DEPTH=.944
# Three lagged values and one null value. Rows are attention heads.
HEADS=np.array([[3,2,1,4],[1,3,2,4],[2,1,3,4]],dtype=float)/10.
VALUE_SCALE=95./64.


def make_sites():
    # 13j+3 mod 96 has three disjoint cycles. Multiplication by 65 exchanges
    # the second and third cycles and fixes the first, without moving time.
    j=np.array([0,1,65])
    positions=[]
    for _ in range(SLOTS):
        positions.append(j)
        j=(13*j+3)%WIDTH
    return np.stack(positions)


SITES=make_sites()
SLOT=np.argsort(SITES.ravel())//3
BANK=np.argsort(SITES.ravel())%3
SIDE=np.array([0,1,-1])[BANK]
# The cue, the fresh bit and one still-unrevealed sign. A unit Frobenius
# norm and a power-of-two scale keep the tied projection exactly symmetric.
READOUT=np.stack((2*(BANK!=0),3*SIDE,np.where(BANK==0,2,-1)))/32.


def template(times,bits):
    """A closed-form expression for the centered component. Integer units."""
    index=(SLOT-np.asarray(times)[...,None])%SLOTS
    payload=np.where(np.asarray(bits)[...,None],AMP,-AMP)
    return np.where(BANK==0,A[index],B[index])+(index==0)*SIDE*payload


def codebook():
    t=np.arange(SLOTS)[:,None]
    return template(t,np.array([False,True])[None])/UNIT


def window(phase,letters,cue):
    """All eight states of a window, in integer units, without executing a net."""
    return cue+template(np.asarray(phase)[...,None]+np.arange(LENGTH),letters)


def orthogonal():
    # A rational rotation in the span of A and (B+C), fixing B-C.
    # Its defining 2 x 2 block has cos 7/11 and sin -6 sqrt(2)/11.
    block=np.array([[7,6,6],[-6,9,-2],[-6,-2,9]],dtype=float)/11.
    out=np.zeros((WIDTH,WIDTH))
    out[SITES[:,:,None],SITES[:,None,:]]=block
    return out


@dataclass(frozen=True)
class Operators:
    basis: np.ndarray
    rotation: np.ndarray
    depth: np.ndarray
    direct: np.ndarray
    recurrent: np.ndarray
    gate: np.ndarray


def matrices():
    """Exhibit the two actual linear layers, feedback and readout subspaces.

    Mean, 32 disjoint pair contrasts, and at most 31 independent carrier
    shifts span a subspace of dimension at most 64. Use the other 32
    directions for the remaining singular values and the shear blocks.
    """
    signed=codebook()
    columns=np.column_stack((np.ones(WIDTH),(signed[:,1]-signed[:,0]).T,
                                 signed.mean(axis=1)[:31].T))
    q,r=np.linalg.qr(columns,mode="complete")
    if np.min(np.abs(np.diag(r)))<1.e-9:
        raise ArithmeticError("The chosen 64 columns must be independent")
    diag=np.repeat([DEPTH,1.565,1.444,1.213,.528],[64,1,1,14,16])
    d=(q*diag)@q.T
    u=orthogonal()
    first=(q/diag)@q.T@u.T
    # The closed loop and the partial derivative with the command held
    # fixed differ. A perturbation in any inactive coordinate is cancelled
    # by the next control. It still enters the conditional Jacobian.
    shear=RHO*np.eye(WIDTH)
    shear[np.arange(64,96,2),np.arange(65,96,2)]=[1.121]+[.528]*15
    m=q@shear@q.T
    return Operators(q,u,d,first,m,u@m)


# A direct 100 → 264 → 99 ReLU map. The inputs are the previous 96
# channels, three old means, and the current signed observation ±344/256.
# The output is the updated 96 channels and the shifted three means.
UNITS=264
SELECTORS=256
PEAK=1061
BOUND=343
INPUT_SCALE=2*AMP/UNIT


@dataclass(frozen=True)
class ShallowWeights:
    # Rational weights. Divide first and bias by 96, last by 128.
    # The bias is in grid units, so it also needs division by UNIT.
    first: np.ndarray
    bias: np.ndarray
    last: np.ndarray

    def recurrence(self):
        """Numerator of W_h D for an actual hidden-to-same-hidden return."""
        return self.first[:,:99]@self.last


def shallow(turns):
    """Two basis hinges for each conjunction, and four signed passthrough pairs.

    Neither layer takes a clock value, a previous prediction, or a label.
    Both tasks have the same input weights. A different output table changes
    the operation from immediate writing to integrating half turns.
    """
    f=np.zeros((UNITS,100),dtype=np.int64)
    b=np.zeros(UNITS,dtype=np.int64)
    y=np.zeros((99,UNITS),dtype=np.int64)
    for j in range(SLOTS):
        next_site=(j+1)%SLOTS
        for old in (0,1):
            for bit in (0,1):
                entry=4*j+2*old+bit
                answer=old^bit if turns else bit
                carrier=template(next_site,answer)
                for branch,sgn in enumerate((1,-1)):
                    r=2*entry+branch
                    # Score = 32*(A_next - mean(A) - peak)
                    #         + old_sign*(B-C) + input_sign*u - 344.
                    # The two pre-activations are 2*score ± 1.
                    f[r,SITES[:,0]]=-2
                    f[r,SITES[next_site,0]]+=64
                    f[r,SITES[j,1]]=2*(2*old-1)
                    f[r,SITES[j,2]]=-2*(2*old-1)
                    f[r,-1]=2*(2*bit-1)
                    b[r]=sgn-2*(32*PEAK+2*AMP)
                    y[:WIDTH,r]=sgn*64*carrier
    f[:SELECTORS]*=96
    b[:SELECTORS]*=96
    for j in range(4):
        for branch,sgn in enumerate((1,-1)):
            r=SELECTORS+2*j+branch
            if j==0:
                f[r,:WIDTH]=sgn
            else:
                f[r,WIDTH+j-1]=96*sgn
            y[:WIDTH,r]=sgn*(14 if j==0 else 38)
            if j<3:
                y[WIDTH+j,r]=sgn*128
    return ShallowWeights(f,b,y)
