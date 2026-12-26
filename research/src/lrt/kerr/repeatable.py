"""Calibration proposals for overlapping motion constraints.

This module needs only the affected burn values and the pilot scales.
It cannot read a test sequence, model parameters or an inference result.
Returned proposals are separate from the original frozen target.
"""
from math import acos,cos,e,isfinite,pi,sqrt,tanh

EPS=1.e-5
JERK_FLOOR=.001
ROWS=(24,30,45,47)


def plan(point,scale,*,change=30,width=96):
    """Keep variance error and energy. Choose jerk OR turn for a fresh burn.

    h is centred at a fixed channel mean. The step is exact in real
    arithmetic. The next state may use any unit vector perpendicular
    to the two previous states and to the all-ones vector.
    """
    if change not in (30,47) or len(point)!=50 or len(scale)!=50 or width<4:
        raise ValueError("Require a width of at least four and a full pilot record")
    energy,jerk,home,turn=target=[float(point[r-1]) for r in ROWS]
    units=[float(scale[r-1]) for r in ROWS]
    if (not all(isfinite(v) for v in target+units) or min(units)<=0
            or energy<=0 or jerk<=0 or not 0<=home<1 or not 0<turn<1
            or abs(cos(pi*turn))>=.999):
        raise ValueError("Require positive motion on the interior variance and turn branches")
    # The solver uses the lower variance branch. The interval exclusion
    # of the old point is checked separately on both variance branches.
    variance=width/(2*pi*e)*(1.-home)
    radius2=width*(variance-EPS)
    speed2=energy*(2.*width*variance+EPS)
    if radius2<=0 or not 0<speed2<4.*radius2:
        raise ValueError("Step is incompatible with the channel variance")
    product=sqrt(speed2**2+EPS**2)
    denominator=sqrt(speed2+EPS)+JERK_FLOOR
    values=target.copy()
    if change==30:
        dot=cos(pi*turn)*product
        if 2*speed2-2*dot+EPS<=0:
            raise ValueError("Degenerate jerk ratio")
        values[1]=sqrt(2.*speed2-2.*dot+EPS)/denominator
    else:
        dot=(2.*speed2+EPS-(jerk*denominator)**2)/2.
        if not abs(dot/product)<.999:
            raise ValueError("Jerk implies an inadmissible or clipped turning angle")
        values[3]=acos(dot/product)/pi
    # Required Gram matrix of (h[t-2],h[t-1],h[t]).
    lag1=radius2-speed2/2.
    lag2=radius2-speed2-dot
    tangent2=radius2-lag1**2/radius2
    if tangent2<=0:
        raise ValueError("No direction remains")
    gamma=(lag2-lag1**2/radius2)/tangent2
    if not abs(gamma)<1:
        raise ValueError("No free input direction in a positive definite triple")
    free2=tangent2*(1.-gamma**2)
    return dict(width=width,rows=list(ROWS),changed=change,target=target,values=values,
                shift=[(b-a)/u for a,b,u in zip(target,values,units)],
                variance=variance,radius2=radius2,speed2=speed2,lag1=lag1,lag2=lag2,
                alpha=lag1/radius2,gamma=gamma,free2=free2,
                adjustable_fraction=sqrt(free2/speed2),free_dimensions=width-4)


def proposed(point,scale,*,change=30,width=96):
    """A new reference, never an in-place edit of a checkpoint."""
    result=plan(point,scale,change=change,width=width)
    ref=list(point)
    ref[change-1]=result["values"][ROWS.index(change)]
    return ref,result


WINDOW_ROWS=(24,25,26,30,31,45,47)


def _lag_sequence(partial):
    """Levinson recursion. The last pivot measures the free innovation."""
    lags=[1.]
    prediction=[]
    pivot=1.
    for value in partial:
        if not -1.<value<1.:
            raise ValueError("Each partial correlation must lie strictly between -1 and 1")
        lag=sum(a*b for a,b in zip(prediction,lags[:0:-1]))+value*pivot
        lags.append(lag)
        prediction=[a-value*b for a,b in zip(prediction,reversed(prediction))]+[value]
        pivot*=1.-value**2
    return lags,pivot


def window_plan(point,scale,*,change=30,width=96):
    """Keep 24, 26, 31, 45 and either 47 or 30 in overlapping eight-state windows.

    Return a separate calibration and the seven correlations for GramMotion.
    Row 25 and one of 30/47 are the only two edited coordinates. Other
    measurements, including 29, must still be scored as recorded.
    """
    if not isinstance(width,int) or width<9:
        raise ValueError("Need space for eight centred states")
    base=plan(point,scale,change=change,width=width)
    target=[float(point[k-1]) for k in WINDOW_ROWS]
    units=[float(scale[k-1]) for k in WINDOW_ROWS]
    if (not all(isfinite(x) for x in units+target) or min(units)<=0 or
            not 0.<target[4]<1. or target[1]<=0.):
        raise ValueError("Invalid window calibration")
    n=base["radius2"]
    first=base["alpha"]
    second=base["gamma"]

    def evaluate(z):
        partial=[first,second]+[tanh(v) for v in z]
        c,pivot=_lag_sequence(partial)
        # Centre all eight states with respect to the same window.
        mu=[sum(c[abs(i-j)] for j in range(8))/8. for i in range(8)]
        avg=sum(mu)/8.
        def inner(i,j):
            return n*(c[abs(i-j)]-mu[i]-mu[j]+avg)
        diag=[inner(i,i) for i in range(8)]
        def lag(k):
            return sum(inner(i,i+k)/sqrt(diag[i]*diag[i+k]) for i in range(8-k))/(8-k)
        ac=lag(4)/(abs(lag(1))+.1)
        a=sqrt(diag[0]+EPS)
        b=sqrt(diag[1]+EPS)
        cosine=inner(0,1)/(a*b+EPS)
        error=((ac-target[2])/units[2],(cosine**2-target[4])/units[4])
        return error,a/(b+EPS),partial,c,pivot

    # Fit the two remaining conditions with a damped 2x2 solve.
    # The candidates are checked independently by window_certificate.
    def norm2(e):
        return sum(v*v for v in e)
    z=[0.]*5
    damping=1.e-4
    for _ in range(64):
        e=evaluate(z)[0]
        if norm2(e)<1.e-20:
            break
        columns=[]
        for j in range(5):
            u=z.copy()
            u[j]+=1.e-5
            f=evaluate(u)[0]
            columns.append(((f[0]-e[0])*1.e5,(f[1]-e[1])*1.e5))
        a=damping+sum(u*u for u,v in columns)
        b=sum(u*v for u,v in columns)
        d=damping+sum(v*v for u,v in columns)
        det=a*d-b*b
        if not det>0.:
            break
        y0=(d*e[0]-b*e[1])/det
        y1=(a*e[1]-b*e[0])/det
        trial=[v-u*y0-w*y1 for v,(u,w) in zip(z,columns)]
        if max(map(abs,trial))<6. and norm2(evaluate(trial)[0])<norm2(e):
            z=trial
            damping=max(1.e-12,damping*.5)
        else:
            damping*=8.
    error,ratio,partial,c,pivot=evaluate(z)
    adjustable=sqrt(n*pivot/base["speed2"])
    if norm2(error)>1.e-16 or not 0.<adjustable<=1.:
        raise ValueError("No sufficiently accurate nondegenerate window reference")
    ref=list(point)
    ref[24]=ratio
    ref[change-1]=base["values"][ROWS.index(change)]
    values=[float(ref[k-1]) for k in WINDOW_ROWS]
    return ref,dict(width=width,rows=list(WINDOW_ROWS),changed=[25,change],target=target,
                    values=values,shift=[(b-a)/u for a,b,u in zip(target,values,units)],
                    radius=sqrt(n),lags=c,partial=partial,variance=base["variance"],
                    adjustable_fraction=adjustable,free_dimensions=width-9)
