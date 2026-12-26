"""Check the minimum number of changed targets for seven rolling statistics.

All impossibility and existence checks use rational arithmetic, outward
square-root bounds and the series enclosures from motion_certificate.
No fitting or matrix optimizer is trusted by this checker. The input
weights below are integer witnesses to positive definite quadratic forms.
"""
from fractions import Fraction as F
from math import isqrt
import json
import motion_certificate as motion

ROWS=(24,25,26,30,31,45,47)
EPS=F(1,100000)
TOL=F(1,100000)
# In order, the n squared lengths, n-1 adjacent dot products, then
# the squared radii of the last two states for each window (newest first).
NEGATIVE=(-2,2,4,7,9,5,2, 0,-27,-31,-17,-4,2, 3,19)
POSITIVE=(3,28,15,17,11,8,4, 0,34,11,17,8,7, -3,-20)
OVERLAP=(-5,-2,9,29,25,13,7,9, 0,-21,-64,-63,-32,-9,-9, 6,43,-26,15)


def need(test,detail):
    if not test:
        raise ArithmeticError(detail)


class Interval:
    def __init__(self,lo,hi=None):
        self.lo=F(lo)
        self.hi=F(hi) if hi is not None else self.lo
        need(self.hi>=self.lo,"reversed interval")

    def __neg__(self):
        return Interval(-self.hi,-self.lo)

    def __add__(self,y):
        y=interval(y)
        return Interval(self.lo+y.lo,self.hi+y.hi)

    __radd__=__add__

    def __sub__(self,y):
        return self+(-interval(y))

    def __rsub__(self,y):
        return interval(y)+(-self)

    def __mul__(self,y):
        y=interval(y)
        p=[x*z for x in (self.lo,self.hi) for z in (y.lo,y.hi)]
        return Interval(min(p),max(p))

    __rmul__=__mul__

    def __truediv__(self,y):
        y=interval(y)
        need(y.lo>0,"nonpositive interval divisor")
        return self*Interval(1/y.hi,1/y.lo)

    def root(self):
        need(self.lo>=0,"negative square root")
        unit=10**16
        def lower(x):
            return isqrt((x.numerator*unit*unit)//x.denominator)
        return Interval(F(lower(self.lo),unit),F(lower(self.hi)+1,unit))


def interval(x):
    return x if isinstance(x,Interval) else Interval(x)


def cosine(turn):
    pi,_=motion.constants()
    return Interval(motion.cosine(pi[1]*turn.hi)[0],motion.cosine(pi[0]*turn.lo)[1])


def critical():
    pi,e=motion.constants()
    return Interval(48)/(Interval(*pi)*Interval(*e))


def pivots(table):
    """Every Schur pivot must be strictly positive. No floating operations."""
    a=[list(map(F,row)) for row in table]
    n=len(a)
    need(n and all(len(row)==n for row in a),"expected a square matrix")
    need(all(a[i][j]==a[j][i] for i in range(n) for j in range(i)),"symmetry")
    diag=[]
    for i in range(n):
        pivot=a[i][i]
        need(pivot>0,"matrix is not positive definite")
        diag.append(pivot)
        for j in range(i+1,n):
            for k in range(i+1,n):
                a[j][k]-=a[j][i]*a[i][k]/pivot
    return diag


def quadratic(weights):
    """64 times the scalar quadratic in the consecutive displacements."""
    n=(len(weights)+13)//4
    need(n in (7,8) and len(weights)==4*n-13,"bad certificate length")
    q=[[0]*n for i in range(n)]
    for i in range(n):
        q[i][i]=64*weights[i]
        if i+1<n:
            q[i][i+1]=q[i+1][i]=32*weights[n+i]
    for start in range(n-6):
        for offset in range(2):
            v=[7-8*offset,6,5,4,3,2,1]
            w=weights[2*n-1+2*start+offset]
            for i in range(7):
                for j in range(7):
                    q[start+i][start+j]+=w*v[i]*v[j]
    pivots(q)
    return q


def bands(point,scale,tolerance):
    return {k:Interval(F(point[k-1])-F(scale[k-1])*tolerance,
                       F(point[k-1])+F(scale[k-1])*tolerance) for k in ROWS}


def common_branch(profile):
    # This also holds if the energy or inhibition target is reselected
    # anywhere in the pilot interval. Channel centring cannot add length.
    radius=motion.RADIUS
    def envelope(k):
        d=F(profile["scale"][k-1])*radius
        return Interval(F(profile["lower"][k-1])-d,F(profile["upper"][k-1])+d)
    energy,home=envelope(24),envelope(45)
    need(energy.lo>0 and 0<home.lo<home.hi<1,"check pilot domain")
    low=critical()*(1-home)
    high=critical()*(1+home)
    speed=energy*(192*Interval(low.lo,high.hi)+EPS)
    gap=(96*(high-EPS)).root().lo-(96*(low-EPS)).root().hi
    need(gap>speed.root().hi,"cannot rule out a change of variance branch")
    # Relative change between adjacent squared lengths on one branch.
    de=2*radius*F(profile["scale"][23])
    dh=2*radius*F(profile["scale"][44])
    factor=(1+de/energy.lo)*(1+dh/(1-home.hi))
    bound=Interval(factor).root().hi
    return gap,speed,bound


def old_pair(rows,speed,bound):
    # r = ||v_(t-1)|| / ||v_t|| in [1/bound,bound]. Drop the jerk
    # denominator floors and decrease the positive cosine product.
    c=cosine(rows[47])
    need(0<c.lo<=c.hi<F(999,1000) and rows[30].lo>0,"angle clamp or jerk sign")
    upper=(bound-1)**2+2*bound*(1-c.lo)+EPS/speed.lo
    gap=rows[30].lo**2-upper
    need(gap>0,"old jerk and turn could agree")
    return gap


def radii(rows,speed,sign):
    # a,b are regularized norms, q signed cosine, r=a/(b+eps).
    # Solving ||A-B||^2=D for b gives alpha*b^2+2*beta*b+gamma=0.
    r=rows[25]
    q=sign*rows[31].root()
    alpha=r*r+1-2*r*q
    beta=r*EPS*(r-q)
    gamma=r*r*EPS**2-2*EPS*(1+q)-speed
    need(alpha.lo>0 and gamma.hi<0 and r.lo>0,"ambiguous radius root")
    b=((beta*beta-alpha*gamma).root()-beta)/alpha
    a=r*(b+EPS)
    need(b.lo>0,"nonpositive radius")
    return a*a-EPS,b*b-EPS


def certificate_bound(weights,speed,dot,x,y):
    n=len(quadratic(weights))
    values=[speed]*n+[dot]*(n-1)+[x,y]*(n-6)
    total=sum(w*v for w,v in zip(weights,values))
    need(total.hi<0,"quadratic witness inconclusive")
    return -total.hi


def exclusion(point,scale,profile,seed):
    """One edited target cannot give eight consecutive passing updates."""
    gap,all_speeds,bound=common_branch(profile)
    rows=bands(point,scale,motion.RADIUS)
    pair=old_pair(rows,all_speeds,bound)
    checks=[]
    for branch in (-1,1):
        speed=rows[24]*(192*critical()*(1+branch*rows[45])+EPS)
        c=cosine(rows[47])
        # When retaining jerk, solve its identity for the dot product.
        # When retaining turn, directly invert the unclipped angle.
        jerk=rows[30]*((speed+EPS).root()+F(1,1000))
        dots={30:(2*speed+EPS-jerk*jerk)/2,
              47:c*(speed*speed+EPS**2).root()}
        for keep,dot in dots.items():
            for sign in (-1,1):
                # First exclude a negative cosine in any individual
                # window. Remaining windows must all use positive roots.
                witness=NEGATIVE if sign<0 else OVERLAP if seed=="101" else POSITIVE
                x,y=radii(rows,speed,sign)
                delta=certificate_bound(witness,speed,dot,x,y)
                checks.append(dict(branch=branch,keep=keep,sign=sign,margin=float(delta)))
    return dict(lengthGap=float(gap-all_speeds.root().hi),jerkGap=float(pair),checks=checks)


def certify_plan(point,scale,profile,change):
    new,plan=motion.repeatable.window_plan(point,scale,change=change)
    changed=[i for i,(before,after) in enumerate(zip(point,new),1) if before!=after]
    need(changed==[25,change],"unexpected edited coordinates")
    for k in changed:
        need(profile["lower"][k-1]<=new[k-1]<=profile["upper"][k-1],"new target outside pilot")
    # Use exactly the finite binary values delivered by the planner.
    c=list(map(F,plan["lags"]))
    n=F(plan["radius"])**2
    need(c[0]==1 and len(c)==8 and n>0,"lag convention")
    gram=[[n*c[abs(i-j)] for j in range(8)] for i in range(8)]
    last=pivots(gram)[-1]
    mu=[sum(row)/8 for row in gram]
    mean=sum(mu)/8
    def centred(i,j):
        return gram[i][j]-mu[i]-mu[j]+mean
    a=Interval(centred(0,0)+EPS).root()
    b=Interval(centred(1,1)+EPS).root()
    q=Interval(centred(0,1))/(a*b+EPS)
    step=2*n*(1-c[1])
    dot=n*(2*c[1]-1-c[2])
    need(step>0 and last>step*F(43,100)**2,"insufficient innovation")
    variance=n/96+EPS
    need(variance<critical().lo,"lower variance construction")
    radii=[Interval(centred(i,i)).root() for i in range(8)]
    need(min(a.lo for a in radii)>F(1,10**8),"lag cosine denominator")
    def lag(k):
        return sum(Interval(centred(i,i+k))/(radii[i]*radii[i+k]) for i in range(8-k))/(8-k)
    adjacent=lag(1)
    need(adjacent.lo>0,"expected a positive lag-one correlation")
    ac=lag(4)/(adjacent+F(1,10))
    measured={24:Interval(step/(192*variance+EPS)),25:a/(b+EPS),26:ac,
              30:Interval(2*step-2*dot+EPS).root()/(Interval(step+EPS).root()+F(1,1000)),
              31:q*q,45:1-Interval(variance)/critical()}
    allowed=bands(new,scale,TOL)
    for k,v in measured.items():
        need(allowed[k].lo<=v.lo<=v.hi<=allowed[k].hi,f"row {k} outside tolerance")
    # The forward cosine is decreasing, so check containment by evaluating
    # both endpoints, without calling acos or rounding the test inwards.
    ct=Interval(dot)/Interval(step*step+EPS**2).root()
    need(F(-999,1000)<ct.lo<=ct.hi<F(999,1000),"clipped turn")
    need(cosine(Interval(allowed[47].hi)).hi<=ct.lo and
         ct.hi<=cosine(Interval(allowed[47].lo)).lo,"turn outside tolerance")
    return dict(changed=changed,values=[new[k-1] for k in changed],
                free=float(Interval(last/step).root().lo),dimension=plan["free_dimensions"])


def check():
    profile=json.loads(motion.PROFILE.read_bytes())
    need(profile["width"]==96 and len(profile["scale"])==50,"profile dimensions")
    scale=profile["scale"]
    need(all(F(u)>0 for u in scale),"scales must be strictly positive")
    record={}
    for seed in motion.FITS:
        source=motion.ROOT/"results/video/p1"/seed/"closed_path/retention_dev/report.json"
        saved=json.loads(source.read_bytes())
        need(saved["locked"] and saved["signature"]["profile"]==motion.digest(motion.PROFILE),
             "different calibration source")
        point=saved["burn_point"]
        need(all(profile["lower"][i-1]<=point[i-1]<=profile["upper"][i-1] for i in ROWS),
             "a burn target is outside the pilot bounds")
        result=exclusion(point,scale,profile,seed)
        result["plans"]=[certify_plan(point,scale,profile,k) for k in (30,47)]
        record[seed]=result
    return record


if __name__=="__main__":
    for seed,r in check().items():
        print(seed,"branch separation",r["lengthGap"],"jerk gap",r["jerkGap"],
              "smallest quadratic gap",min(t["margin"] for t in r["checks"]))
        for p in r["plans"]:
            print(" Change rows",p["changed"],"to",p["values"],"free fraction",p["free"])
