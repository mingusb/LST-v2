"""Certificate for the finite channel construction in formal/CodedMemory.lean.

Exact integer permutations plus a float64 evaluation of all 50 formulas.
No trained parameters or inference. The pilot ranges were used in design.
The optional CUDA check uses the project's PyTorch measurement code directly.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BOARD=ROOT/"viewer/data/controllers"
SOURCE=ROOT/"src/lrt/clocked.py"
SPEC=importlib.util.spec_from_file_location("clocked_spec",SOURCE)
model=importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name]=model
SPEC.loader.exec_module(model)
WIDTH,SLOTS,LENGTH=model.WIDTH,model.SLOTS,model.LENGTH
UNIT,CUE,AMP=model.UNIT,model.CUE,model.AMP
EPS=1.e-5


def source_digest(path):
    return sha256(path.read_text(encoding="utf8").encode("utf8")).hexdigest()


def check(condition,reason):
    if not condition:
        raise ArithmeticError(reason)


def words():
    return ((np.arange(256)[:,None]>>np.arange(LENGTH))&1).astype(bool)


def relabel(letters,phase):
    """A single permutation for all eight timestamps in a window."""
    rows=model.SLOT
    swap=(rows<LENGTH)&letters[...,rows%LENGTH]
    bank=np.where(swap& (model.BANK!=0),3-model.BANK,model.BANK)
    return model.SITES[(rows+phase)%SLOTS,bank]


def check_geometry():
    p=model.SITES
    j=np.arange(WIDTH)
    check(np.array_equal(np.sort(p.ravel()),j),"Incomplete orbit")
    check(np.array_equal((13*p+3)%WIDTH,np.roll(p,-1,axis=0)),"Clock permutation")
    check(np.array_equal((65*p)%WIDTH,p[:,[0,2,1]]),"Bit involution")
    check(model.A.sum()==model.B.sum()==0,"Nonzero background mean")
    check(model.ALPHA*model.RHO==7./64. and model.CACHE==19./64.,"Wrong delay")
    np.testing.assert_allclose(model.HEADS.mean(0)*model.VALUE_SCALE,
        [19/64,19/64,19/64,38/64],rtol=0,atol=1.e-15)
    letters=words()
    baseline=model.window(0,np.zeros(LENGTH,dtype=bool),0)
    for phase in range(SLOTS):
        order=relabel(letters,phase)
        check(np.all(np.sort(order,axis=1)==j),"Missing common permutation")
        values=model.window(phase,letters,0)
        check(np.all(np.take_along_axis(values,order[:,None,:],axis=2)==baseline),
              "Joint relabelling of the eight states failed")
        check(np.all(values.sum(-1)==0),"Incorrect old cue")
        check(np.array_equal((values*model.SIDE).sum(-1),2*AMP*np.where(letters,1,-1)),
              "Wrong payload")
        check(np.all((values*np.where(model.BANK==0,2,-1)).sum(-1)==0),"Third projection")
    # Affine permutations are a stricter test than matching entropies.
    # A coprime multiplier reindexes the cyclic frequencies in pairs.
    for bit in (False,True):
        x=model.template(0,False)
        u,b=(65 if bit else 1),0
        for t in range(SLOTS):
            check(math.gcd(u,WIDTH)==1 and
                np.array_equal(model.template(t,bit)[(u*j+b)%WIDTH],x),"Wrong affine row")
            u,b=13*u%WIDTH,(13*b+3)%WIDTH
    return 2*SLOTS*len(letters)


def power_coefficients(x):
    """Exact coefficients of |DFT(x)[k]|^2 in powers of a 96th root.

    Sum products at each circular lag first, then group by phase. For
    integer x no trigonometric or floating point operation is needed.
    """
    if x.dtype!=np.int64 or x.shape!=(96,) or x.min()<-4096 or x.max()>4096:
        raise ValueError("Require a bounded 96-vector of integers")
    # Even summing all 96^2 products into one bucket is below 2^38.
    j=np.arange(96)
    corr=x[(j[:,None]+j[None,:])%96]@x
    k=np.arange(49)[:,None]
    coefficients=np.zeros((49,96),dtype=np.int64)
    np.add.at(coefficients,(k,k*j%96),corr[None,:])
    return coefficients


def shallow_signature():
    """Independent integer checks of the shallow map and folded coefficients.

    No recurrent evaluation. Compare the rational rows to the equations
    in CodedMemory.Relay, and the decoder columns to the next template.
    """
    check((model.PEAK,model.BOUND,model.UNITS,model.SELECTORS)==(1061,343,264,256),
          "Incorrect detector width or bounds")
    check(model.A[1]==1061 and np.delete(model.A,1).max()==1043,"Lost marker margin")
    check(model.A.sum()==model.B.sum()==0 and AMP==172 and UNIT==256,
          "Background or pulse differs from the proof")
    # At the correct site the three wrong scores are at most -344.
    # At another site the difference is zero, the marker contributes
    # at most -576 and the signed input can contribute at most zero net.
    check(32*(1061-1043)>2*AMP and 2*AMP-model.BOUND==1,"No comparison margin")
    slots=np.arange(32)
    mark=np.full((32,96),0,dtype=np.int64)
    mark[:,model.SITES[:,0]]=-1
    mark[slots,model.SITES[(slots+1)%32,0]]+=32
    diff=np.zeros_like(mark)
    diff[slots,model.SITES[:,1]]=1
    diff[slots,model.SITES[:,2]]=-1
    shape=(32,2,2,2)
    k,p,q,h=np.indices(shape)
    rel=mark[k]+(2*p[...,None]-1)*diff[k]
    # The affine map has no cache input to the detectors themselves.
    source=np.zeros((264,100),dtype=np.int64)
    source[:256,:96]=192*rel.reshape(256,96)
    source[:256,99]=192*(2*q-1).ravel()
    source[256,:96]=1
    source[258:264:2,96:99]=96*np.eye(3,dtype=np.int64)
    source[257::2]=-source[256::2]
    bias=np.zeros(264,dtype=np.int64)
    bias[:256]=96*((1-2*h).ravel()-2*(32*1061+344))
    weights=[]
    impulse=np.array([[14,38,38,38]]*96+[[128,0,0,0],[0,128,0,0],[0,0,128,0]])
    for turns in (False,True):
        op=model.shallow(turns)
        check(np.array_equal(op.first,source) and np.array_equal(op.bias,bias),"Wrong input map")
        check(op.last.shape==(99,264) and op.last.dtype==np.int64,"Wrong shallow head")
        check(not op.last[96:,:256].any(),"An observation leaked into the cue taps")
        check(np.array_equal(op.last[:,256::2],impulse) and
              np.array_equal(op.last[:,257::2],-impulse),"Wrong cue or shift")
        signs=p^q if turns else q
        table=model.template((k+1)%32,signs)*(1-2*h[...,None])*64
        check(np.array_equal(op.last[:96,:256].T,table.reshape(256,96)),"Wrong next sign or phase")
        # Form the hidden-to-hidden matrix with exact integer products.
        check(np.abs(op.last).max()<2**17 and np.abs(source).max()<2**13,"Coefficient bound")
        w=op.recurrence()
        check(w.shape==(264,264) and w.dtype==np.int64,"Wrong return")
        check(np.array_equal(w.T,op.last.T@source[:,:99].T),"Incorrect factorization")
        weights.append(sha256(w.astype("<i8").tobytes()).hexdigest())
    check(weights[0]!=weights[1],"The two transitions must differ")
    return dict(inputs=100,units=264,outputs=99,scores=128,noise=343,
                marker=1061,runnerUp=1043,copy=weights[0],turn=weights[1])


def exact_signatures():
    """Check the remaining nonconstant inputs to the scalar diagnostics.

    The project code has thirty rows fixed by the operators. Fourteen
    other rows follow from the joint column permutation in check_geometry.
    Row 28 needs an extra Fourier argument. Rows 35, 36, 41, 42, 43 need
    the lengths and products below, plus the tied return. All quantities
    here are integers before applying fixed units or nonlinear functions.
    """
    check((UNIT,CUE,AMP)==(256,307,172),"Changed activity grid")
    check((model.BETA,model.GAIN,model.DEPTH)==(36/64,7/64,118/125),"Changed operators")
    rot=np.array([[7,6,6],[-6,9,-2],[-6,-2,9]],dtype=np.int64)
    np.testing.assert_array_equal(rot.T@rot,121*np.eye(3,dtype=np.int64))
    numerator=np.zeros((96,96),dtype=np.int64)
    loc=model.SITES
    numerator[loc[:,:,None],loc[:,None,:]]=rot
    np.testing.assert_array_equal(numerator/11,model.orthogonal())
    contrast=np.where(model.BANK==0,2,-1)
    np.testing.assert_array_equal(contrast/32,model.READOUT[2])
    check(contrast.sum()==0,"Return is not centred")
    def product(x,y):
        # Each product is less than 2^44 and the sum below 2^51.
        for v in (x,y):
            check(v.dtype==np.int64 and v.min()>-(1<<22) and v.max()<(1<<22),"Integer bound")
        return int(x@y)
    base=power_coefficients(model.template(0,False))
    j=np.arange(49)
    signature=None
    count=0
    for phase in range(SLOTS):
        for bit in (False,True):
            x=model.template(phase,bit)
            # Translation cancels in a pair difference. The remaining
            # multiplier permutes the 49 real-frequency representatives.
            k=(j*pow(13,phase,96)*(65 if bit else 1))%96
            indices=np.minimum(k,96-k)
            check(np.array_equal(np.sort(indices),j),"Frequency map is not onto")
            check(np.array_equal(power_coefficients(x),base[indices]),"Fourier power changed")
            for prior in (False,True):
                y=model.template(phase-1,prior)
                for cue in (-CUE,CUE):
                    h=x+cue
                    prev=y+cue
                    # Denominators (in grid units) are 11*36 for drive,
                    # 11*64 for mixed, 64*118/125 for the first output.
                    drive=numerator@(64*x-7*y)
                    post=64*x+7*cue
                    mixed=numerator@post
                    check(drive.sum()==0 and product(h,contrast)==0,"Non-orthogonal signal")
                    sig=[product(p,q) for p,q in ((h,h),(prev,prev),(drive,drive),
                        (drive,h),(drive,prev),(drive,mixed),(mixed,mixed),
                        (post,post),(post,h),(contrast,contrast))]
                    if signature is None:
                        signature=sig
                    check(sig==signature,"Length or alignment changed")
                    count+=1
    return dict(spectra=2*SLOTS,frequencies=49,powers=sha256(base.astype("<i8").tobytes()).hexdigest(),
                adjacent=count,products=signature,
                windowRows=[10,11,16,17,24,25,26,27,29,30,31,45,47,48],
                fourierRows=[28],productRows=[35,36,41,42,43])


def euclid(v):
    return np.sqrt((v*v).sum(-1)+EPS)


def dot(a,b):
    return (a*b).sum(-1)


def cosine(a,b):
    return dot(a,b)/(np.sqrt(dot(a,a))*np.sqrt(dot(b,b)))


def singular(j):
    g=j.T@j+EPS*np.eye(WIDTH)
    s2=np.linalg.eigvalsh((g+g.T)*.5)[::-1].clip(min=EPS)
    return np.sqrt(s2),.5*np.log(s2),s2


def operators(op):
    """Spectra and attention, including the unmodified target intervals."""
    eps=EPS
    depth=op.depth
    temp=(depth@op.direct*model.ALPHA)@op.gate
    eff=temp/model.ALPHA
    np.testing.assert_allclose(eff,op.recurrent,atol=1.e-13,rtol=0)
    np.testing.assert_allclose(op.rotation.T@op.rotation,np.eye(WIDTH),atol=1.e-13,rtol=0)
    all_codes=np.vstack((model.codebook().reshape(-1,WIDTH),np.ones(WIDTH)))
    for mat,value in ((depth,model.DEPTH),(eff,model.RHO)):
        np.testing.assert_allclose(all_codes@mat.T,value*all_codes,rtol=0,atol=1.e-12)
    s,logs,s2=singular(depth)
    _,tlog,_=singular(eff)
    trace=s2.sum()
    geom=math.exp(logs.mean())
    p=s/(s.sum()+eps)
    attention=model.HEADS
    q=attention.mean(0)
    entropy=-np.dot(q,np.log(q))/math.log(len(q))
    mix=.5*(attention[None,:,:]+attention[:,None,:])
    js=float((attention[:,None,:]*(np.log(attention[:,None,:])-np.log(mix))).sum()/6.)
    norm=(eff**2).sum()+eps
    w=model.READOUT.T.flatten()
    ans={1:logs.sum(),2:logs[0],3:s[0],4:trace/WIDTH,5:4*entropy*(1-entropy)*geom,
       6:(1/s2).mean(),7:trace/(s[0]**2+eps),8:singular(temp)[2].mean(),
       9:np.mean((logs-logs[0])**2),12:2*logs.sum(),13:(s[0]-s[1])/(s[0]+eps),
       14:tlog[:-1].sum(),15:math.exp(-np.dot(p,np.log(p+eps))),
       18:np.linalg.eigvalsh((eff+eff.T)*.5)[-1],
       19:math.sqrt(np.sum(((eff-eff.T)*.5)**2)/norm+eps),
       20:np.linalg.norm(eff.T@eff-eff@eff.T)/norm,
       21:np.sum(1./(1.+np.exp(-4.*tlog.cumsum()))),22:np.trace(eff@eff)/norm,
       23:np.sum(depth*eff)/math.sqrt(np.sum(depth**2)*norm+eps**2),
       32:js,33:q[:-1].sum()/(q[-1]+eps),34:-math.log(float(q@q))/math.log(4.),
       37:logs[0]-logs[WIDTH//2],38:(s2**2).mean()/(s2.mean()**2+eps),
       39:np.sum((depth.T@depth-np.eye(WIDTH))**2)/WIDTH,40:model.ALPHA,44:cosine(.5*w,w),
       46:(1.-p@p)/(1.-1./WIDTH),49:np.trace(eff)/WIDTH,50:abs(logs[0]-tlog[0])}
    return ans,geom


def coordinates(hist,op):
    """Check both matrix identities on the symbolic states, independent of a model."""
    prev,h=hist[:,-2],hist[:,-1]
    # The command depends on the new letter, time and the old state.
    # The carrier is supplied by the current packet alone.
    code=h-h.mean(-1,keepdims=True)
    zero=prev-prev.mean(-1,keepdims=True)
    drive=(code-model.ALPHA*(zero@op.recurrent.T))@op.rotation.T/model.BETA
    mixed=model.BETA*drive+model.ALPHA*(prev@op.gate.T)
    first=mixed@op.direct.T
    cache=np.column_stack((hist[:,[5,4,3]].mean(-1),np.zeros(len(hist))))
    lag=(cache@model.HEADS.T).mean(-1,keepdims=True)*model.VALUE_SCALE
    np.testing.assert_allclose(first@op.depth.T+lag,h,atol=2.e-13,rtol=0)
    return drive,mixed,first


def surprise(h,sign):
    """The norm-matched, renormalized plus phase of GeneRecCoupler at gain .20."""
    residual=sign[:,None]*.5*model.READOUT[2]
    z=(residual-residual.mean(1,keepdims=True))/np.sqrt(residual.var(1,keepdims=True)+EPS)
    norm=lambda t:np.linalg.norm(t,axis=-1,keepdims=True)
    plus=h+.2*z*(norm(h)/(norm(z)+1.e-6))
    settled=plus*(norm(h)/norm(plus).clip(min=1.e-6))
    return np.linalg.norm(settled-h,axis=1)/euclid(h)


def measure(hist,next_sign,op,fixed,geom):
    """The state-dependent scalar expressions in criticality.py, rows numbered from one."""
    D=WIDTH
    eps=EPS
    h,prev,older=hist[:,-1],hist[:,-2],hist[:,-3]
    drive,mixed,first=coordinates(hist,op)
    v=h.var(-1)+eps
    center=h-h.mean(-1,keepdims=True)
    a=np.abs(center)
    floor=np.quantile(a,.1,axis=1,keepdims=True)+1.e-3
    rel=hist-hist.mean(1,keepdims=True)
    radii=euclid(rel)
    d,prior=h-prev,prev-older
    u=hist.var(1)+eps
    x=d*d/(u+eps)
    shannon=.5*np.log(2*math.pi*math.e*v)/math.log(D)
    logprod=np.log(center**2/(v[:,None]+eps)+.001).mean(-1)+1.27036
    freq=np.abs(np.fft.rfft(center,axis=-1))**2+eps
    power=freq/(freq.sum(-1,keepdims=True)+eps)
    def lag(k):
        return cosine(rel[:,k:],rel[:,:-k]).mean(1)
    cos=dot(d,prior)/np.sqrt(dot(d,d)*dot(prior,prior)+eps**2)
    target=D/(2*math.pi*math.e)
    # The first two readouts are exact. The third target is revealed
    # after prediction. Its symmetric return has constant length, even
    # when the sign changes. It is never used to choose the drive.
    innovation=surprise(h,next_sign)
    np.testing.assert_allclose(innovation,surprise(h,-next_sign),atol=1.e-13,rtol=0)
    val={10:np.sqrt(x.mean(-1)+.5*((v-(prev.var(-1)+eps))/(v+eps))**2+eps),
         11:4*shannon*(1-shannon)/geom,
         16:np.exp(np.clip(logprod,-3,3)),
         17:1.+1./(np.maximum(np.log((a+eps)/floor),0.).mean(-1)+.1),
         24:dot(d,d)/(2*D*v+eps),25:radii[:,-1]/(radii[:,-2]+eps),
         26:lag(4)/(np.abs(lag(1))+.1),
         27:np.clip((center**4/(v[:,None]**2+eps)).mean(-1)-3.,-3.,20.),
         28:-(power*np.log(power)).sum(-1)/math.log(power.shape[-1]),
         29:radii.std(-1)/(radii.mean(-1)+eps),
         30:euclid(d-prior)/(euclid(d)+.001),
         31:(dot(rel[:,-1],rel[:,-2])/(radii[:,-1]*radii[:,-2]+eps))**2,
         35:euclid(h-first)/euclid(first),36:cosine(drive,h),
         41:np.abs(cosine(drive,prev)),42:np.sqrt(dot(mixed-drive,mixed-drive))/euclid(drive),
         43:innovation,
         45:np.abs(v-target)/target,47:np.arccos(np.clip(cos,-.999,.999))/math.pi,
         48:u.std(-1)/(u.mean(-1)+eps)}
    check(not fixed.keys()&val.keys() and set(fixed)|set(val)==set(range(1,51)),"Metric coverage")
    result=np.empty((len(hist),50),dtype=float)
    for j,values in {**fixed,**val}.items():
        result[:,j-1]=values
    check(np.isfinite(result).all(),"Nonfinite diagnostic")
    return result


def certificate():
    zones=json.loads((BOARD/"zones.json").read_bytes())
    scale=np.asarray(zones["scale"])
    check(scale.shape==(50,) and np.isfinite(scale).all() and (scale>0).all(),"Missing scales")
    check(np.all(np.array(zones["lower"])<=np.array(zones["upper"])),"Unordered targets")
    number=check_geometry()
    op=model.matrices()
    fixed,geom=operators(op)
    exact=exact_signatures()
    relay=shallow_signature()
    row_ids=sorted([*fixed,*exact["windowRows"],*exact["fourierRows"],*exact["productRows"]])
    check(row_ids==list(range(1,51)),"The integer breakdown misses a row or counts it twice")
    init=model.window(0,np.zeros((1,LENGTH),dtype=bool),CUE)/UNIT
    origin=measure(init,np.ones(1),op,fixed,geom)[0]
    # Keep a readable reference whose rounding error is also strictly
    # below the quoted tolerance, even on the smallest pilot scale.
    saved=np.round(origin,11)
    peak=np.zeros(50)
    low=np.zeros(50,dtype=np.int64)
    high=np.zeros(50,dtype=np.int64)
    w=words()
    count=0
    for cue in (-CUE,CUE):
        for phase in range(SLOTS):
            history=model.window(phase,w,cue)/UNIT
            measured=measure(history,np.where(w[:,0],1.,-1.),op,fixed,geom)
            peak=np.maximum(peak,np.max(np.abs((measured-origin)/scale),axis=0))
            low+=(measured<zones["lower"]).sum(0)
            high+=(measured>zones["upper"]).sum(0)
            count+=len(w)
    check(number==count and (peak<1.e-9).all(),"Drift in construction or scalar evaluation")
    check(np.max(peak+np.abs(saved-origin)/scale)<1.e-9,"Insufficient reference precision")
    if (low+high).any():
        raise ArithmeticError("Outside pilot "+str((np.flatnonzero(low+high)+1).tolist()))
    inside=np.flatnonzero((low+high)==0)+1
    return dict(width=WIDTH,slots=SLOTS,length=LENGTH,unit=UNIT,amplitude=AMP,cue=CUE,
       a=model.A.tolist(),b=model.B.tolist(),sites=model.SITES.tolist(),heads=model.HEADS.tolist(),
       windows=number,reference=saved.tolist(),tolerance=1.e-9,
       shallow=relay,exact=exact,constantRows=sorted(fixed),inPilot=inside.tolist(),pilot=zones["profile"],
       sources={str(p.relative_to(ROOT).as_posix()):source_digest(p) for p in
                (SOURCE,ROOT/"src/lrt/criticality.py",ROOT/"src/lrt/generec.py",ROOT/"src/lrt/config.py")})


def assets(result):
    body=json.dumps(result,separators=(",",":"),allow_nan=False)
    return {"coded.json":body+"\n","coded.js":"window.codedExample="+body+";\n"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=certificate()
    for name,content in assets(result).items():
        path=BOARD/name
        if args.check:
            check(path.read_text(encoding="utf8")==content,"Different example "+name)
        else:
            path.write_text(content,encoding="utf8",newline="\n")
    print(result["windows"],"windows · fixed references",len(result["reference"]),
          "inside the pilot intervals used for design",len(result["inPilot"]))
    print(result["inPilot"])


if __name__=="__main__":
    main()
