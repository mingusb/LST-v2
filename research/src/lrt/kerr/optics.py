"""Ray transfer maps. PyTorch reference and a fused CUDA implementation."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch

from .geometry import advance, camera, radius, rhs, scale


def isco(a):
    """Equatorial prograde ISCO, for spins in [0,1)."""
    z1 = 1 + (1 - a*a).pow(1/3) * ((1 + a).pow(1/3) + (1 - a).pow(1/3))
    z2 = (3*a*a + z1*z1).sqrt()
    return 3 + z2 - ((3 - z1) * (3 + z1 + 2*z2)).clamp_min(0).sqrt()


def _ok(result):
    err, *out = result
    if int(err) != 0:
        raise RuntimeError(f"CUDA ray tracer failed with {err!r}")
    return out[0] if len(out) == 1 else out


@lru_cache(maxsize=8)
def _kernel(device_index):
    """Compile in memory using NVRTC shipped with current CUDA PyTorch."""
    from cuda.bindings import driver, nvrtc
    major, minor = torch.cuda.get_device_capability(device_index)
    source = Path(__file__).with_name("trace.cu").read_bytes()
    program = _ok(nvrtc.nvrtcCreateProgram(source, b"trace.cu", 0, [], []))
    opts = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++17"]
    try:
        ret = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
        if int(ret[0]):
            buf = b" " * _ok(nvrtc.nvrtcGetProgramLogSize(program))
            _ok(nvrtc.nvrtcGetProgramLog(program, buf))
            raise RuntimeError(buf.decode())
        ptx = b" " * _ok(nvrtc.nvrtcGetPTXSize(program))
        _ok(nvrtc.nvrtcGetPTX(program, ptx))
        module = _ok(driver.cuModuleLoadData(ptx))
        return module, _ok(driver.cuModuleGetFunction(module, b"trace"))
    finally:
        nvrtc.nvrtcDestroyProgram(program)


def trace_cuda(state, a, rays, inner, outer, fac=0.071, steps=1500, escape=100., feather=False):
    from cuda.bindings import driver
    if not state.is_cuda or not (a.device == rays.device == inner.device == state.device):
        raise ValueError("All input tensors must share a CUDA device")
    if rays.shape[0] != len(state) or rays.shape[-1] != 4 or state.shape != (len(a), 7):
        raise ValueError("Expected [B,7] states, [B] spins and [B,...,4] rays")
    with torch.cuda.device(state.device):
        origins = torch.cat((state[:, 1:4], a[:, None], inner[:, None],
                             1 + (1 - a[:, None].square()).sqrt()), -1).float().contiguous()
        rays = rays.float().contiguous()
        _, kernel = _kernel(state.device.index)
        out = rays.new_empty(*rays.shape[:-1], 16 if feather else 8)
        n = rays.numel() // 4
        values = [ct.c_void_p(x.data_ptr()) for x in (origins, rays, out)]
        values += [ct.c_int(j) for j in (n, n // len(a), steps)]
        values += [ct.c_float(j) for j in (fac, escape, outer)]
        values.append(ct.c_int(int(feather)))
        args = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
        stream = torch.cuda.current_stream().cuda_stream
        _ok(driver.cuLaunchKernel(kernel, (n + 127)//128, 1, 1, 128, 1, 1,
                                  0, stream, ct.addressof(args), 0))
    return out


@torch.no_grad()
def trace_torch(state, a, rays, inner, outer, fac=0.05, steps=920, escape=100.):
    """Small reference scenes, including CPU. Use a tighter step for accuracy."""
    shape = rays.shape[:-1]
    rays = rays.reshape(len(a), -1, 4)
    a = a[:, None]
    q = state[:, None, 1:4].expand_as(rays[..., 1:])
    s = torch.cat((torch.zeros_like(q[..., :1]), q, rays[..., 1:]), -1)
    e = rays[..., 0]
    lz = q[..., 0] * rays[..., 2] - q[..., 1] * rays[..., 1]
    tag = -torch.ones_like(e)
    direction = torch.zeros_like(q)
    r = radius(q, a)
    lag = torch.zeros_like(e)
    rh = 1 + (1 - a*a).sqrt()
    for _ in range(steps):
        m = rhs(s, e, a)
        sky = (tag < 0) & (r >= escape)
        tag = torch.where(sky, 1., tag)
        direction = torch.where(sky[..., None], -torch.nn.functional.normalize(m[..., 1:4], dim=-1), direction)
        cap = (((r - rh).abs() < .003) & (m[..., 0] > 12)) | (m[..., 0] > 1500)
        tag = torch.where(cap & (tag < 0), 0., tag)
        if not (tag < 0).any():
            break
        dt = -fac * r / m[..., 0]
        nxt = advance(s, e, a, dt)
        z, z2 = s[..., 3], nxt[..., 3]
        u = (z / (z - z2 + 1e-25)).clamp(0, 1)
        cross = (z * z2 <= 0) & (z != z2) & (tag < 0)
        hit = advance(s, e, a, u * dt)
        hit_r = radius(hit[..., 1:4], a)
        disk = cross & (hit_r >= inner[:, None]) & (hit_r <= outer)
        direction = torch.where(disk[..., None], torch.nn.functional.normalize(hit[..., 1:4], dim=-1), direction)
        s = torch.where((tag < 0)[..., None], torch.where(disk[..., None], hit, nxt), s)
        tag = torch.where(disk, 2., tag)
        r = radius(s[..., 1:4], a)
        lag = s[..., 0]
    return torch.cat((tag[..., None], r[..., None], lag[..., None], direction,
                      e[..., None], lz[..., None]), dim=-1).reshape(*shape, 8)


@torch.no_grad()
def transfer(state, a, roll, yaw, width, height, fov=71., *, outer=16., fac=None, fast=True, feather=False, pitch=None):
    """Return (endpoint, r, delay, dir_x, dir_y, dir_z, E, L_z) for each ray."""
    rays = camera(state, a, roll, yaw, width, height, fov, pitch=pitch)
    trace = trace_cuda if state.is_cuda and fast else trace_torch
    kwargs = {} if fac is None else dict(fac=fac, steps=max(1024, int(105/fac)))
    if feather and trace is trace_cuda:
        kwargs["feather"] = True
    first = trace(state, a, rays, isco(a), outer, **kwargs)
    if feather and trace is trace_torch:
        behind = trace(state, a, rays, isco(a), .71*outer, **kwargs)
        return torch.cat((first, behind), -1)
    return first
