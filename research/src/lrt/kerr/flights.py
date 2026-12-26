"""Movie trajectories in Kerr. Initial data and sampling stay independent per flight."""

from dataclasses import dataclass
import math

import torch

from .geometry import (circular_L, from_bl, hamiltonian2, radius, rhs, scale,
                       to_pose, vector)


@dataclass
class Flight:
    state: torch.Tensor  # N,T,7 Cartesian Kerr-Schild
    tau: torch.Tensor    # N,T proper time
    a: torch.Tensor      # N spin
    E: torch.Tensor      # N specific energy, or N,T for an impulse trajectory
    roll: torch.Tensor   # N,T in radians
    yaw: torch.Tensor    # N,T in radians
    plunge: torch.Tensor # N, bool

    @property
    def pose(self):
        return to_pose(self.state, self.a[:, None])

    @property
    def horizon(self):
        return 1 + (1-self.a.square()).sqrt()

    def check(self):
        q, p = self.state[..., 1:4], self.state[..., 4:]
        energy = self.E[:,None] if self.E.ndim==1 else self.E
        h2 = hamiltonian2(q, p, energy, self.a[:, None])
        L = torch.linalg.cross(q, p)[..., 2]
        reference = L[:,:1]
        if self.E.ndim==2:
            # Conservation holds separately either side of a change in energy.
            starts = torch.arange(L.size(1),device=L.device).expand_as(L).clone()
            starts[:,1:] *= self.E[:,1:]!=self.E[:,:-1]
            reference=L.gather(1,starts.cummax(1).values)
        r = radius(q, self.a[:, None])
        inside = r < self.horizon[:, None]
        assert torch.isfinite(self.state).all()
        assert (self.tau.diff(dim=1) > 0).all()
        assert (self.state[..., 0].diff(dim=1) > 0).all()
        assert not inside[:, 0].any() and (inside[:, -1] == self.plunge).all()
        assert not (inside[:, :-1] & ~inside[:, 1:]).any()
        return dict(max_mass_shell_error=float((h2+1).abs().max()),
                    max_Lz_drift=float((L-reference).abs().max()),
                    min_radius=float(r.min()), max_radius=float(r.max()),
                    crossings=int(inside[:, -1].sum()))


def _clock(s, E, a):
    # Integrate with d tau / d sigma = r**(3/2). Cameras take denser
    # proper-time exposures near the hole. This does not alter the geodesic.
    y = s[..., :7]
    dtau = radius(s[..., 1:4], a).pow(1.5)
    return torch.cat((scale(dtau, rhs(y, E, a)), dtau[..., None]), -1)


def _step(s, E, a, delta):
    h = delta[..., None]
    m1 = _clock(s, E, a)
    m2 = _clock(s + 0.5*h*m1, E, a)
    m3 = _clock(s + 0.5*h*m2, E, a)
    m4 = _clock(s + h*m3, E, a)
    return s + h/6 * (m1 + 2*m2 + 2*m3 + m4)


def _duration(s, E, a, end, h=.025):
    """Bracket the last exposure safely above the inner horizon."""
    delta = torch.full_like(E, h)
    duration = torch.zeros_like(E)
    for i in range(int(16/h)):
        active = radius(s[:, 1:4], a) > end
        s = _step(s, E, a, delta*active)
        duration += delta*active
        if i % 10 == 0 and not active.any():
            return duration
    raise RuntimeError("Initial conditions did not produce a plunging trajectory")


def _smooth(x):
    x = x.clamp(0,1)
    return x*x*(3-2*x)


@torch.no_grad()
def flights(n, frames, seed, kind="both", *, device="cpu", max_step=.018,
            hero=False, extended=False):
    """Deterministic free flights, no texture or sensor randomization here.

    An orbit lasts about two revolutions. A plunge is sampled until it
    passes the outer horizon. Orbit and plunge examples have the same
    tensor shape. No future sample times or crossing labels are model inputs.
    """
    if kind not in ("both","orbit","plunge") or n < 1 or frames < 2:
        raise ValueError("Choose orbit, plunge or both and at least two exposures")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rand = torch.rand((n, 16), generator=gen, dtype=torch.float64).to(device)
    def value(col, lo, hi):
        return lo + (hi-lo)*rand[:, col]
    plunge = (rand[:, 0] < .5) if kind == "both" else torch.full((n,), kind=="plunge", device=device)
    a = value(1,.15,.88)
    r = value(2,21.,36.)
    lat = value(3,-.265,.265)
    az = value(4,-math.pi,math.pi)
    inc = value(5,-.23,.23)
    L = circular_L(r,a)*torch.where(plunge, value(6,.14,.39), value(6,.948,1.012))
    pr = torch.where(plunge, value(7,-.44,-.17), value(7,-.026,.026))
    if hero:
        # A director's trajectory for standalone films, excluded from training.
        a.fill_(.66)
        r.fill_(35.)
        lat.fill_(.117)
        az.fill_(-.025)
        inc.fill_(-.038)
        L = circular_L(r,a)*torch.where(plunge, .30, .984)
        pr = torch.where(plunge, -.21, -.009).to(r.dtype)
    pth = L*inc
    Lz = L*(1-inc.square()).sqrt()*lat.cos()
    y,E = from_bl(a, r, math.pi/2-lat, az, pr, pth, Lz)
    s = torch.cat((y, torch.zeros_like(y[:, :1])), -1)
    span = value(8, 10.8, 14.4)
    if extended:
        span *= frames/48
    if plunge.any():
        end = (1 + (1-a.square()).sqrt()) * value(9,.725,.855)
        span[plunge] = _duration(s[plunge], E[plunge], a[plunge], end[plunge])
    sub = max(1, math.ceil(float(span.max())/(frames-1)/max_step))
    delta = span / ((frames-1)*sub)
    snapshots = [s]
    for i in range(frames-1):
        for j in range(sub):
            s = _step(s, E, a, delta)
        snapshots.append(s)
    s = torch.stack(snapshots, dim=1)
    state, tau = s[..., :7], s[..., 7]
    pose = to_pose(state, a[:, None])
    r, _, _, _, _, pe = pose.unbind(-1)
    progress = torch.linspace(0,1,frames,dtype=a.dtype,device=device)[None, :]
    # Gimballed visual navigation. Turn toward the visible sky on the way in.
    pan = _smooth(torch.log(12/r)/math.log(12/1.45))
    phase = value(10,0,2*math.pi)[:, None]
    roll = (value(11,-.20,.20)[:, None]
            + value(12,.025,.27)[:,None]*(progress*6.1+phase).sin()
            + .044*(progress*14.2+phase).sin())
    yaw = (pe.clamp_max(.36) + 1.49*pan + value(13,-.06,.06)[:,None]
           + .075*(progress*8.2 + value(14,0,2*math.pi)[:,None]).cos())
    if hero:
        roll = -.062 + .17*(progress*4.1).sin() - .32*pan
        yaw = pe.clamp_max(.36) + .017 + 1.45*pan
    return Flight(state, tau, a, E, roll, yaw, plunge)
