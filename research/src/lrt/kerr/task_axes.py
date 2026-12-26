"""Keep the frozen decoder's most influential linear combinations available."""
import torch


def normal_matrix(net):
    """A task metric from the frozen RGB and optical flow readouts.

    These are their linear responses at the midpoint of a GELU, up to
    scale. Take the two Gram matrices over their input coordinates, give
    both equal trace, and map them through the last LayerNorm weights.
    No stored training state, fitted pose head or test label enters.
    """
    if net.training or not net.sealed or net.transport is None:
        raise ValueError("Expected frozen RGB and motion readouts")
    weight=net.ln_f.weight.detach().double()
    parts=[]
    for block in (net.rgb,net.transport.fields):
        a,b=block[0].weight.detach().double(),block[-1].weight.detach().double()
        if a.shape[-1]!=len(weight) or a.shape[0]!=b.shape[-1]:
            raise ValueError("Decoder dimensions changed")
        local=a*weight
        local=local-local.mean(-1,keepdim=True)
        g=local.T@(b.T@b)@local
        parts.append(g/g.trace().clamp_min(1.e-13))
    return (parts[0]+parts[1])*.5


def protect_axes(policy,number,penalty):
    """Add optional exact logit constraints or a soft decoder-weighted cost.

    The basic servo already protects 12 outputs of a fixed unembedding.
    Project these out before finding additional independent directions.
    Also apply the same protection to any prefix controller.
    """
    if not policy.settings.keep_pose or not 0<=number<policy.width-16 or penalty<0:
        raise ValueError("Invalid response protection")
    metric=normal_matrix(policy.model)
    root=policy.covectors
    q,_=torch.linalg.qr((root-root.mean(-1,keepdim=True)).T,mode="reduced")
    p=torch.eye(policy.width,dtype=q.dtype,device=q.device)-q@q.T
    val,u=torch.linalg.eigh(p@metric@p)
    if number and val[-number]<=1.e-12:
        raise ValueError("The requested directions have deficient rank")
    for part in (policy,getattr(policy,"primer",None),getattr(policy,"opening",None)):
        if part is None:
            continue
        if number:
            cov=u[:,-number:].T
            part.covectors=torch.cat([part.covectors,cov])
            part.pose_scale=torch.cat([part.pose_scale,cov.new_ones(number)])
            part.eye=torch.eye(len(part.eye)+number,device=q.device,dtype=q.dtype)
            part.size+=number
        if penalty:
            eye=torch.eye(part.width,device=q.device,dtype=q.dtype)
            w=part.depth
            cost=eye+w.T@(part.settings.safeguard*eye+metric*(penalty*part.width))@w
            part.recolor=torch.linalg.inv(torch.linalg.cholesky(cost))*part.leverage
    return policy
