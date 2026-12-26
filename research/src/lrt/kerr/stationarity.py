"""Check repeatability of overlapping eight-state observations.

An observation that exists at a single time need not extend to a sequence
with that same measurement at every time. These calculations use the
unaltered definitions in CriticalityMetrics, including their epsilons.
"""
from itertools import product
import math
import numpy as np
from scipy.optimize import least_squares

EPS=1.e-5
MOTION=(24,25,26,29,30,31,47)


def implied_jerks(point,width=96,eps=EPS):
    """All possibilities for row 30 if 24, 45 and 47 are constant.

    Row 45 is an *absolute* error, so keep both signs independently on
    successive exposures. The angle must be interior to the clamp.
    """
    ke,home,turn=(float(point[j-1]) for j in (24,45,47))
    c=math.cos(math.pi*turn)
    if not 0.<turn<1. or abs(c)>=.999 or home<0. or ke<=0.:
        raise ValueError("Requires positive motion and an unclamped turning angle")
    desired=width/(2.*math.pi*math.e)
    variances=[desired*(1.+sign*home) for sign in (-1,1)]
    squared=[ke*(2.*width*v+eps) for v in variances if v>=eps]
    def jerk(before,now):
        dot=c*math.sqrt(before*now+eps*eps)
        return math.sqrt(max(0.,before+now-2.*dot+eps))/(math.sqrt(now+eps)+.001)
    return [jerk(a,b) for a,b in product(squared,repeat=2)]


def excluded(point,scales,delta,width=96,eps=EPS):
    """Conservative interval exclusion for a nonzero common tolerance.

    Bound the old-to-new step ratio. The exact regularized jerk squared
    before division by (sqrt(1 + eps/s) + .001/sqrt(s))² for squared step s,
    is (1-r)² + 2r(1-c) + eps/s - 2c(sqrt(r² + (eps/s)²) - r).
    This bound applies only to positive, unclamped cosines. If it cannot
    exclude a pair of steps it gives no positive feasibility conclusion.
    """
    def span(j):
        x=point[j-1]
        rad=delta*scales[j-1]
        return x-rad,x+rad
    elo,ehi=span(24)
    jlo,jhi=span(30)
    hlo,hhi=span(45)
    tlo,thi=span(47)
    if not (0.<tlo<=thi<.5 and 0.<=hlo<=hhi<1. and elo>0.):
        return False
    cl=math.cos(math.pi*thi)
    cu=math.cos(math.pi*tlo)
    if cu>=.999:
        return False
    v=width/(2.*math.pi*math.e)
    bounds=[(elo*(2*width*v*a+eps),ehi*(2*width*v*b+eps)) for a,b in
            ((1.-hhi,1.-hlo),(1.+hlo,1.+hhi))]
    for (a,b),(x,y) in product(bounds,repeat=2):
        rlo=math.sqrt(a/y)
        rhi=math.sqrt(b/x)
        low=max(rlo-1.,1.-rhi,0.)**2+2.*rlo*(1.-cu)+eps/y-2.*eps/x
        high=max(abs(rlo-1.),abs(1.-rhi))**2+2.*rhi*(1.-cl)+eps/x
        lo=math.sqrt(max(0.,low))/(math.sqrt(1.+eps/x)+.001/math.sqrt(x))-1.e-9
        hi=math.sqrt(high)/(math.sqrt(1.+eps/y)+.001/math.sqrt(y))+1.e-9
        if hi>=jlo and lo<=jhi:
            return False
    return True


def correlations(partial):
    """Levinson recursion, giving a positive definite lag matrix."""
    a=np.empty(0)
    c=np.array([1.])
    u=1.
    for p in partial:
        if abs(p)>=1.:
            raise ValueError("Partial correlation outside the open unit interval")
        value=float(a@c[:0:-1])+p*u
        c=np.append(c,value)
        a=np.append(a-p*a[::-1],p)
        u*=1.-p*p
    return c,u


def gram(c):
    t=np.arange(len(c))
    return np.array(c)[np.abs(t[:,None]-t[None,:])]


def motion(c,width,variance,eps=EPS):
    """The exact seven temporal shape statistics for a Toeplitz Gram matrix."""
    matrix=gram(c)*width*(variance-eps)
    if matrix.shape!=(8,8) or variance<=eps:
        raise ValueError("Expected 8 states with positive variance")
    s=2*(matrix[0,0]-matrix[0,1])
    dot=2.*matrix[0,1]-matrix[0,0]-matrix[0,2]
    center=np.eye(8)-1./8.
    rel=center@matrix@center
    diag=np.diag(rel)
    rad=np.sqrt(diag+eps)
    def corr(k):
        return (np.diag(rel,k)/np.sqrt(diag[:-k]*diag[k:])).mean()
    return np.array([s/(2.*width*variance+eps),rad[-1]/(rad[-2]+eps),
              corr(4)/(abs(corr(1))+.1),rad.std()/(rad.mean()+eps),
              math.sqrt(2.*s-2.*dot+eps)/(math.sqrt(s+eps)+.001),
              (rel[-1,-2]/(rad[-1]*rad[-2]+eps))**2,
              math.acos(np.clip(dot/math.sqrt(s*s+eps*eps),-.999,.999))/math.pi])


def stationary_reference(point,scales,width=96,variance=None,freedom=.32):
    """Fit a trajectory family using a fixed calibration goal, never test flights.

    Share the same channel mean and variance over time. Infer seven partial
    autocorrelations. Retain a freely chosen component in every innovation.
    We target a component of at least 0.32 times the requested displacement.
    The returned ratio is measured, since the barrier here is soft.
    """
    target=np.asarray(point,float)[np.subtract(MOTION,1)]
    scale=np.asarray(scales,float)[np.subtract(MOTION,1)]
    if variance is None:
        variance=width/(2.*math.pi*math.e)*(1.-point[44])
    def f(p):
        c,u=correlations(p)
        rel=math.sqrt(u/(2.-2.*c[1]))
        return np.r_[(motion(c,width,variance)-target)/scale,30.*min(0.,rel-freedom),.002*p[2:]]
    p0=np.r_[1.-target[0],-.85,np.zeros(5)]
    # Bound the leading correlation away from 1 to avoid a zero step.
    bounds=([.7]+[-.99]*6,[.99995]+[.99]*6)
    result=least_squares(f,np.clip(p0,*bounds),bounds=bounds,max_nfev=500,ftol=2.e-10,xtol=2.e-10)
    if not result.success:
        raise ArithmeticError("Could not fit stationary correlations")
    c,u=correlations(result.x)
    cov=gram(c)
    eig=np.linalg.eigvalsh(cov)
    out=motion(c,width,variance)
    fraction=math.sqrt(u/(2.-2.*c[1]))
    if eig.min()<=1.e-10 or fraction<=0.:
        raise ArithmeticError("Collapsed reference")
    return dict(width=width,variance=float(variance),rows=list(MOTION),
                partial=result.x.tolist(),lags=c.tolist(),target=target.tolist(),values=out.tolist(),
                shift=((out-target)/scale).tolist(),minimum_eigenvalue=float(eig.min()),
                adjustable_fraction=float(fraction),wanted_fraction=freedom,
                free_dimensions=width-9,radius=math.sqrt(width*(variance-EPS)))


def feasibility(point,scales,width=96):
    target=float(point[29])
    numbers=implied_jerks(point,width)
    margins=[v for v in (.000001,.00001,.0001,.001,.005,.01,.02,.03,.04,.05,.075,.10)
             if excluded(point,scales,v,width)]
    return dict(target_jerk=target,implied_jerks=numbers,
        closest=min(abs(x-target) for x in numbers),excluded_up_to=max(margins) if margins else None)


def empirical_lags(hidden):
    """Unbiased, within-flight average centered direction products by lag."""
    h=np.asarray(hidden,dtype=float)
    if h.ndim!=3 or h.shape[1]<8 or not np.isfinite(h).all():
        raise ValueError("Expected finite hidden states on at least eight exposures")
    h=h-h.mean(-1,keepdims=True)
    n=np.linalg.norm(h,axis=-1,keepdims=True)
    if np.any(n<1.e-8):
        raise ValueError("No direction for a collapsed calibration state")
    h=h/n
    return np.r_[1.,[((h[:,:-k]*h[:,k:]).sum(-1)).mean() for k in range(1,8)]]


def from_lags(point,scales,lags,width=96,shrink=0.):
    """Turn a calibrated average lag curve into one feasible joint target.

    Finite windows have different sample counts by lag. If the resulting
    Toeplitz matrix needs a positive floor, contract all off-diagonal terms
    uniformly before the trial. Report that adjustment and the extra named
    shrinkage separately.
    """
    c=np.asarray(lags,dtype=float)
    if (c.shape!=(8,) or not np.isfinite(c).all() or abs(c[0]-1.)>1.e-12
            or abs(c).max()>1.+1.e-10 or not 0.<=shrink<1.):
        raise ValueError("Expected eight normalized lag products and a bounded shrinkage")
    raw=np.linalg.eigvalsh(gram(c)).min()
    required=(5.e-4-raw)/(1.-raw) if raw<5.e-4 else 0.
    c=c.copy()
    c[1:]*=(1.-required)*(1.-shrink)
    matrix=gram(c)
    gain=c[1:]@np.linalg.solve(matrix[:-1,:-1],c[1:])
    u=1.-float(gain)
    variance=width/(2.*math.pi*math.e)*(1.-float(point[44]))
    target=np.asarray(point,float)[np.subtract(MOTION,1)]
    scale=np.asarray(scales,float)[np.subtract(MOTION,1)]
    values=motion(c,width,variance)
    if u<=0. or variance<=EPS or not np.isfinite(values).all():
        raise ArithmeticError("Motion reference has no feasible innovation")
    return dict(width=width,variance=float(variance),rows=list(MOTION),lags=c.tolist(),
        target=target.tolist(),values=values.tolist(),shift=((values-target)/scale).tolist(),
        minimum_eigenvalue=float(np.linalg.eigvalsh(matrix).min()),
        measured_lags=np.asarray(lags).tolist(),estimated_min_eigenvalue=float(raw),
        required_shrinkage=float(required),additional_shrinkage=shrink,
        adjustable_fraction=math.sqrt(u/(2.-2.*c[1])),free_dimensions=width-9,
        radius=math.sqrt(width*(variance-EPS)))
