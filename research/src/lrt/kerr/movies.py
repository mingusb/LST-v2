"""Encode, read and ray-trace silent RGB movies. Frames are in display order."""

from contextlib import contextmanager
from pathlib import Path
import subprocess

import imageio_ffmpeg as ff
import numpy as np
import torch

from .radiance import render


@contextmanager
def movie(path, size, fps, crf=15, lossless=False):
    """Atomic H.264 output. RGB lossless mode preserves sensor pixels exactly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.inprogress{path.suffix}")
    w,h = size
    command = [ff.get_ffmpeg_exe(), "-v","error","-y", "-f","rawvideo",
               "-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(fps),"-i","pipe:0","-an"]
    if lossless:
        command += ["-c:v","libx264rgb","-crf","0","-pix_fmt","rgb24"]
    else:
        command += ["-c:v","libx264","-crf",str(crf),"-pix_fmt","yuv420p",
                    "-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709",
                    "-vf","scale=out_color_matrix=bt709"]
    command += ["-preset","fast","-threads","4","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as enc:
        def write(array):
            if array.shape != (h,w,3) or array.dtype != np.uint8:
                raise ValueError(f"Expected RGB24 {w}x{h}, got {array.shape}, {array.dtype}")
            enc.stdin.write(array.tobytes())
        try:
            yield write
        finally:
            enc.stdin.close()
            code = enc.wait()
            if code:
                raise RuntimeError(f"ffmpeg failed with status {code}")
    tmp.replace(path)


def frames(path, size=None):
    """Stream a movie with ffmpeg. No temporal interpolation or frame lookahead."""
    source = ff.read_frames(str(path), pix_fmt="rgb24", output_params=(
        ["-vf", f"scale={size[0]}:{size[1]}:flags=area"] if size else []))
    try:
        metadata = next(source)
        w,h = size or metadata["size"]
        for frame in source:
            yield np.frombuffer(frame, dtype=np.uint8).reshape(h,w,3).copy()
    finally:
        source.close()


@torch.no_grad()
def expose(state, spin, roll, yaw, size, ss=2, fov=72., device="cuda", batch=1, pitch=None, **kwargs):
    """Render flat lists of observer events. The renderer has no truth argument."""
    w,h = size
    state, spin, roll, yaw = (x.to(device, torch.float32) for x in (state,spin,roll,yaw))
    for i in range(0,len(state),batch):
        sl = slice(i,i+batch)
        colors, path = render(state[sl],spin[sl],roll[sl],yaw[sl],w,h,ss=ss,
                              fov=fov,diagnostics=True,pitch=None if pitch is None else pitch[sl].to(state),**kwargs)
        invalid = (path[...,0]<0) | ~torch.isfinite(path).all(-1)
        if path.shape[-1]==16:
            invalid |= path[...,8]<0
        failed = invalid.flatten(1).sum(1).cpu().tolist()
        if not torch.isfinite(colors).all():
            raise ValueError("Non-finite radiance")
        rgb = (colors*255+.5).byte().cpu().numpy()
        del path, colors
        yield from zip(rgb, failed)


def film(path, flight, size, fps, *, progress=True, **options):
    from time import perf_counter
    if len(flight.state)!=1:
        raise ValueError("film expects one trajectory")
    n=flight.state.size(1)
    t0=perf_counter()
    failed=[]
    with movie(path,size,fps) as put:
        for i,(rgb,miss) in enumerate(expose(flight.state[0],flight.a.expand(n),
                                             flight.roll[0],flight.yaw[0],size,**options)):
            put(rgb)
            failed.append(miss)
            if progress and (i%24==0 or i+1==n):
                print(f"{i+1}/{n} frames, {perf_counter()-t0:.1f} s, {sum(failed)} unresolved samples",flush=True)
    return failed
