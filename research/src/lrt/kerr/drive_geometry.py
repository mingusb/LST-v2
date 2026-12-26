"""Joint geometry of LST diagnostics 36, 41 and 42.

Hold the current and previous hidden states and the mixed activation fixed.
For each sign in row 41 we solve the radius intervals and minimize the
change in drive for originals in the span of the three inputs by
checking a quadratic vertex and endpoints. General drives use a
bounded scalar search. Dependent directions are dropped after checking
that their constraints are compatible.

This is pure vector algebra. The deployment call supplies CUDA tensors.
NumPy tests use generated geometric fixtures, never a model.
"""


def project(xp, original, current, prior, mixed, target, *, guess=None, eps=1.e-5, refinements=5):
    """Return a drive, validity mask, maximum absolute residual and branch.

    Rows are examples. The last axis holds the channels. Target has shape
    (3,) or (batch,3), in the order cosine, unsigned cosine, innovation.
    The inputs must already be in double precision. An invalid proposal
    carries the original drive and branch 0 so callers can reject it.
    """
    if type(refinements) is not int or not 0<=refinements<=12:
        raise ValueError("Use zero through twelve scalar refinements")
    if (original.ndim!=2 or original.shape[1]<4 or not original.shape[0] or eps<=0
            or any(x.shape!=original.shape for x in (current,prior,mixed))
            or target.shape not in ((3,),(len(original),3))
            or (guess is not None and guess.shape!=original.shape)):
        raise ValueError("Expected matching channel vectors and three targets")
    if any(x.dtype!=xp.float64 for x in (original,current,prior,mixed,target)):
        raise ValueError("Use double precision for the projection")
    if guess is None:
        guess=original
    if guess.dtype!=xp.float64:
        raise ValueError("Use double precision for the candidate drive")
    def norm2(x):
        return xp.sum(x*x,-1)
    def dot(u,v):
        return xp.sum(u*v,-1)
    def sqrt(x):
        return xp.sqrt(xp.clip(x,0.,None))
    def div(x):
        return xp.clip(x,1.e-15,None)
    def times(a,v):
        return a[...,None]*v
    def normalize(v):
        return v/div(sqrt(norm2(v)))[...,None]

    # An orthogonal frame in the order h_t, h_{t-1}, m. Projection
    # coefficients below are for the unit direction of the new drive.
    e1=normalize(current)
    prev=normalize(prior)
    rho=dot(prev,e1)
    other=prev-times(rho,e1)
    beta=sqrt(norm2(other))
    parallel=beta<=1.e-12
    e2=xp.where(parallel[:,None],xp.zeros_like(other),normalize(other))
    m1=dot(mixed,e1)
    m2=dot(mixed,e2)
    remainder=mixed-times(m1,e1)-times(m2,e2)
    eta=sqrt(norm2(remainder))
    coplanar=eta<=1.e-12*(1.+sqrt(norm2(mixed)))
    e3=xp.where(coplanar[:,None],xp.zeros_like(remainder),normalize(remainder))
    eta=xp.where(coplanar,xp.zeros_like(eta),eta)

    def normal(v):
        return v-times(dot(v,e1),e1)-times(dot(v,e2),e2)-times(dot(v,e3),e3)

    # The nearest point at a fixed radius maximizes alignment with the
    # part of the original vector left over after the three projections.
    # If this is zero, take a well-conditioned orthogonal direction.
    residual=normal(original)
    idx=xp.argmin(e1*e1+e2*e2+e3*e3,-1)
    coordinate=xp.cumsum(xp.ones_like(original),-1)-1
    basis=xp.where(coordinate==idx[:,None],xp.ones_like(original),xp.zeros_like(original))
    usable=norm2(residual)>1.e-20*(1.+norm2(original))
    e4=normalize(xp.where(usable[:,None],residual,normal(basis)))

    r0=sqrt(norm2(original))
    goal=target+xp.zeros_like(original[:,:3])
    c,d,k=goal[:,0],goal[:,1],goal[:,2]
    base=(xp.isfinite(goal).all(-1)&(xp.abs(c)<=1.)&(d>=0.)&(d<=1.)&
          (k>0.)&(k<1.)&(norm2(current)>1.e-14)&(norm2(prior)>1.e-14))
    signed=xp.stack((d,-d),-1)
    contrast=signed-(rho*c)[:,None]
    consistent=(~parallel[:,None])|(xp.abs(contrast)<=1.e-12)
    q=xp.where(parallel[:,None],xp.zeros_like(signed),contrast/div(beta)[:,None])
    free=1.-(c*c)[:,None]-q*q
    center=(c*m1)[:,None]+q*m2[:,None]
    spread=eta[:,None]*sqrt(free)
    # The row 42 identity requires m dot direction = A*r + B/r.
    # For A,B>0 this has two monotone branches about sqrt(B/A).
    a=(1.-k*k)/2.
    b=(norm2(mixed)-k*k*eps)/2.
    base=base&(a>1.e-14)&(b>1.e-14)
    aa,bb=div(a)[:,None],div(b)[:,None]
    floor=2.*sqrt(aa*bb)
    top=center+spread
    lower=xp.maximum(center-spread,floor)
    upper=xp.maximum(top,lower)
    allowed=base[:,None]&consistent&(free>=-1.e-12)&(top+1.e-12>=floor)

    def roots(value):
        # The conjugate expression avoids cancellation at the lower root.
        v=value+sqrt(value*value-4.*aa*bb)
        return 2.*bb/div(v),v/(2.*aa)

    l1,h1=roots(upper)
    l2,h2=roots(lower)
    lo=xp.stack((l1,h2),-1)
    hi=xp.stack((l2,h1),-1)
    near=lambda radius:xp.minimum(hi,xp.maximum(lo,radius[:,None,None]))
    radii=[near(r0),near(sqrt(norm2(guess)))]
    radii.extend(lo+(hi-lo)*qtr for qtr in (0.,.125,.25,.5,.75,.875,1.))
    # For each sign let e be the fixed combination c*e1+q*e2.
    # At radius r the third coordinate of the drive is
    # G(r)=(a*r^2+b-center*r)/eta and the fourth is
    # H(r)=sqrt(free*r^2-G(r)^2). Ignoring ||original||^2, squared
    # distance is r^2-2*(r*<e,original>+G*u3+H*u4).
    fixed=times(c,e1)[:,None,:]+q[:,:,None]*e2[:,None,:]
    along=dot(fixed,original[:,None,:])
    u3=dot(e3,original)[:,None]
    u4=dot(e4,original)[:,None]
    mix3=u3/div(eta)[:,None]
    quadratic=1.-2.*aa*mix3
    linear=along-center*mix3
    # In the span of h, p and m, u4=0. The constrained minimum is
    # exactly an endpoint or the vertex of the quadratic. In the
    # general case also use this vertex as a search point.
    vertex=linear/div(quadratic)
    trial=xp.maximum(lo,xp.minimum(hi,vertex[:,:,None]))
    radii.append(trial)
    if refinements:
        def best(probes):
            g=(aa[:,:,None,None]*probes*probes+bb[:,:,None,None]-
               center[:,:,None,None]*probes)/div(eta)[:,None,None,None]
            g=xp.where(coplanar[:,None,None,None],xp.zeros_like(g),g)
            h=sqrt(free[:,:,None,None]*probes*probes-g*g)
            objective=probes*probes-2.*(along[:,:,None,None]*probes+
                       u3[:,:,None,None]*g+u4[:,:,None,None]*h)
            score=xp.where(xp.isfinite(objective),objective,
                           xp.full_like(objective,float("inf")))
            winner=xp.argmin(score,-1)
            index=xp.cumsum(xp.ones_like(score),-1)
            return xp.sum(xp.where(index==(winner+1)[...,None],probes,xp.zeros_like(probes)),-1)

        anchor=best(xp.stack(radii,-1))
        fractions=xp.stack([xp.full_like(r0,i/4.) for i in range(-4,5)],-1)
        span=(hi-lo)/8.
        for _ in range(refinements):
            probes=anchor[...,None]+span[...,None]*fractions[:,None,None,:]
            probes=xp.minimum(hi[...,None],xp.maximum(lo[...,None],probes))
            anchor=best(probes)
            span=span*.25
        # Keep the original finite set even if the refinement was unstable.
        radii.append(anchor)
    r=xp.stack(radii,-1)
    third=(aa[:,:,None,None]*r+bb[:,:,None,None]/div(r)-
           center[:,:,None,None])/div(eta)[:,None,None,None]
    third=xp.where(coplanar[:,None,None,None],xp.zeros_like(third),third)
    fourth=sqrt(free[:,:,None,None]-third*third)
    # Dimensions here are example, sign, radius branch, trial, channel.
    direction=(fixed[:,:,None,None,:]+third[...,None]*e3[:,None,None,None,:]+
               fourth[...,None]*e4[:,None,None,None,:])
    candidates=r[...,None]*direction
    # Reject unstable frames or a rounded feasibility bound. Recompute the
    # original three functions on the proposed vectors before ranking them.
    norm=sqrt(norm2(candidates))
    unit=candidates/div(norm)[...,None]
    got1=dot(unit,e1[:,None,None,None,:])
    got2=dot(unit,prev[:,None,None,None,:])
    got3=sqrt(norm2(mixed[:,None,None,None,:]-candidates)/(norm*norm+eps))
    err=xp.maximum(xp.abs(got1-c[:,None,None,None]),
                   xp.maximum(xp.abs(got2-signed[:,:,None,None]),xp.abs(got3-k[:,None,None,None])))
    ok=allowed[:,:,None,None]&(norm>1.e-8)&(err<=1.e-9)
    cost=norm2(candidates-original[:,None,None,None,:])
    ok=ok&xp.isfinite(cost)
    cost=xp.where(ok,cost,xp.full_like(cost,float("inf"))).reshape(len(original),-1)
    win=xp.argmin(cost,-1)
    selected=(xp.cumsum(xp.ones_like(cost),-1)==(win+1)[:,None])
    found=ok.reshape(len(original),-1).any(-1)
    found=found&xp.isfinite(original).all(-1)
    flat=candidates.reshape(len(original),-1,original.shape[-1])
    chosen=xp.sum(xp.where(selected[...,None],flat,xp.zeros_like(flat)),1)
    picked=xp.sum(xp.where(selected,err.reshape(len(original),-1),xp.zeros_like(cost)),1)
    positive=xp.ones_like(win)
    branch=xp.where(found,xp.where(win<cost.shape[1]//2,positive,-positive),xp.zeros_like(win))
    return (xp.where(found[:,None],chosen,original),found,
            xp.where(found,picked,xp.full_like(picked,float("inf"))),branch)

def admissible(xp, previous, proposed, count, change, radius, found, *, threshold=4.e-6,
               tolerance=1.e-5, pose_slack=2.e-6):
    """Screen the rounded command, one decision per forecast.

    The first count columns are scaled metric errors. The remaining columns
    are weighted deviations of the frozen pose outputs. A step must reduce
    the maximum metric error and keep all earlier successes at both cutoffs.
    Protect each pose coordinate relative to the previous command.
    """
    if (previous.shape!=proposed.shape or previous.ndim!=2 or
            not 0<count<=previous.shape[1] or change.ndim!=2 or
            change.shape[0]!=len(previous) or found.shape!=(len(previous),) or
            radius.shape!=found.shape or not 0<threshold<=tolerance or pose_slack<0):
        raise ValueError("Malformed projection decision")
    valid=(found&xp.isfinite(previous).all(-1)&xp.isfinite(proposed).all(-1)&
           xp.isfinite(change).all(-1)&xp.isfinite(radius)&(radius>0.)&
           (xp.sum(change*change,-1)<=radius*radius))
    old,new=xp.abs(previous),xp.abs(proposed)
    valid=valid&((new[:,count:]<=old[:,count:]+pose_slack).all(-1))
    old,new=old[:,:count],new[:,:count]
    before=xp.amax(old,-1)
    valid=valid&(before>threshold)&(xp.amax(new,-1)<before)
    for limit in (threshold,tolerance):
        valid=valid&((old>limit)|(new<=limit)).all(-1)
    return valid


def window_drive(xp,raw,prior_drive,current,previous,mixed,goals,units,*,tolerance=1.e-5):
    """Choose between two rounded drive commands for the seven-lag protocol.

    This score holds the requested hidden and mixed states fixed. The
    actual step still has to be measured separately, including gate rounding.
    """
    if (units.shape!=(3,) or goals.shape not in ((3,),(len(raw),3))
            or units.dtype!=xp.float64 or not tolerance>0):
        raise ValueError("Require three scales and a positive acceptance tolerance")
    trial,ok,_,_=project(xp,raw,current,previous,mixed,goals,guess=prior_drive)

    def rounded(x):
        if hasattr(x,"to"):
            return x.to(dtype=xp.float32).to(dtype=xp.float64)
        return x.astype(xp.float32).astype(xp.float64)

    def norm2(x):
        return xp.sum(x*x,-1)
    def score(x):
        def cosine(y):
            den=xp.sqrt(norm2(y)*norm2(x))
            return xp.sum(x*y,-1)/xp.clip(den,1.e-20,None)
        ratio=xp.sqrt(norm2(mixed-x)/(norm2(x)+1.e-5))
        values=xp.stack((cosine(current),xp.abs(cosine(previous)),ratio),-1)
        return xp.abs(values-goals)/xp.clip(units,1.e-20,None)

    old,new=rounded(prior_drive),rounded(trial)
    before,after=score(old),score(new)
    old_max=xp.amax(before,-1)
    new_max=xp.amax(after,-1)
    valid=(ok&xp.isfinite(units).all()&(units>0).all()&xp.isfinite(after).all(-1))
    keep=((before>tolerance)|(after<=tolerance)).all(-1)
    improve=(old_max>tolerance)&(new_max<old_max)
    cheaper=(new_max<=tolerance)&(norm2(new-raw)<norm2(old-raw))
    take=valid&keep&(improve|cheaper)
    return xp.where(take[:,None],new,old),take
