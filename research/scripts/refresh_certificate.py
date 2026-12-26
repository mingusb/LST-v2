"""Integer coefficient and grid checks for CodedMemory.Refresh.

No neural execution. The universal argument is the induction in Lean.
Here we verify that the rational weights, dimensional conventions and
specific radius used in the CUDA module agree with the proof.
"""
import importlib.util
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def load(name):
    p=ROOT/"src/lrt"/(name+".py")
    spec=importlib.util.spec_from_file_location(name,p)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(test,name):
    if not test:
        raise ValueError("Refresh mismatch in "+name)


def check():
    op=load("refresh")
    c=load("clocked")
    require((op.CENTRE,op.RADIUS,op.UNITS,c.CUE,c.UNIT)==(29472,5,304,307,256),
            "normalization or radius")
    total=96*c.CUE
    units=op.UNITS
    delta=np.arange(-480,481,dtype=np.int64)
    # Sample all integral sums and the exact endpoints of the identity
    # interval on a second grid with denominator four.
    offsets=np.r_[4*delta,-2,-1,1,2]
    sums=(np.array([-total,total])[:,None]*4+offsets).reshape(-1)
    expected=4*total*np.sign(sums)+np.where(np.abs(sums-np.sign(sums)*4*total)<=2,
                                           sums-np.sign(sums)*4*total,0)
    grid_count=2*len(delta)
    templates=0
    for turns,restore in ((False,False),(True,False),(False,True)):
        base=c.shallow(turns)
        protected=op.protected(c,turns=turns,restore=restore)
        a,b,y=protected.first,protected.bias,protected.last
        require((a.shape,b.shape,y.shape)==((units,100),(units,),(99,units)),
                "matrix shapes")
        require(all(t.dtype==np.int64 for t in (a,b,y)),"integer coefficients")
        require(np.array_equal(a[:256],base.first[:256]) and np.array_equal(b[:256],base.bias[:256]),
                "original selector scores")
        # Each doubled detector score has absolute input coefficient sum
        # 2(31+31+1+1+1). Additional factors are denominators of the weights.
        require(np.all(np.abs(a[:256]).sum(1)==2*96*65),"selector margin")
        require(65*op.RADIUS<2*c.AMP and 62*(op.RADIUS+1)>2*c.AMP,"sharp integer interval")
        for j in range(4):
            k=slice(256+12*j,268+12*j)
            v=np.zeros(100,dtype=np.int64)
            if j==0:
                v[:96]=1
            else:
                v[95+j]=96
            # Independently check every input weight and breakpoint.
            slopes=a[k,0 if j==0 else 95+j]//(1 if j==0 else 96)
            require(np.array_equal(a[k],slopes[:,None]*v),"sum or delayed copy")
            require(np.array_equal(slopes,[2,2,-2,-2,2,2,2,2,2,2,2,2]),"slopes")
            require(np.array_equal(b[k],[0,-29472,0,-29472,-58946,-58945,-58943,-58942,
                                       58942,58943,58945,58946]),"breakpoints")
            scalar=np.maximum(0,sums[:,None]*slopes+4*b[k])
            target=np.zeros(99,dtype=np.int64)
            if restore:
                if j:
                    target[95+j]=128
                else:
                    target[:96]=128
            else:
                target[:96]=14 if j==0 else 38
                if j<3:
                    target[96+j]=128
            want=np.array([2,-2,-2,2,1,-2,2,-1,1,-2,2,-1])
            require(np.array_equal(2*y[:,k],target[:,None]*want),"clip and correction weights")
            require(np.array_equal(scalar@want,2*expected),"grid reset and identity")
        pairs=y[:,:256:2]
        require(np.array_equal(pairs,-y[:,1:256:2]) and not pairs[96:].any(),"paired hinges")
        for i in range(128):
            slot,word=divmod(i,4)
            old,bit=divmod(word,2)
            sign=old if restore else (old^bit if turns else bit)
            where=slot if restore else (slot+1)%32
            require(np.array_equal(pairs[:96,i],64*c.template(where,sign)),"template")
            templates+=1
        require(np.abs(a).max()<8192 and np.abs(y).max()<131072,"integer product range")
        require(np.array_equal(protected.recurrence().T,y.T@a[:,:99].T),"hidden return")
    return dict(radius=op.RADIUS,unit=c.UNIT,gridSums=grid_count,hinges=units,
                templates=templates,scoreDrift=65*op.RADIUS,damage=62*(op.RADIUS+1))


if __name__=="__main__":
    print(check())
