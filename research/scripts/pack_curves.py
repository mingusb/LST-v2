"""Losslessly encode the browser's 64 × 6,000 Lorenz trajectories."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zlib

import numpy as np


def encode_integer(values):
    signed=values.astype("<i4",copy=False)
    mapped=np.ascontiguousarray((signed<<1)^(signed>>31),dtype="<u4")
    return mapped.view(np.uint8).reshape(-1,4).T.copy().tobytes()


def decode_integer(data):
    m=np.frombuffer(data,np.uint8).reshape(4,-1).T.copy().view("<u4").flatten()
    return ((m>>1)^(-(m&1))).view("<i4")


def packet(x,power=17,order=6):
    """Compress finite differences and an exact correction to the IEEE bits."""
    if x.dtype!=np.dtype("<f4") or x.shape!=(6000,64) or not np.isfinite(x).all():
        raise ValueError("Unexpected floating point trajectory")
    while np.abs(x).max()*(2.**power)>=2.**30:
        power-=1
    multiple=np.float32(2.**power)
    coarse=np.rint(x*multiple).astype("<i4")
    restored=coarse.astype("<f4")/multiple
    bits=x.view("<i4")-restored.view("<i4")
    residual=np.diff(coarse,n=order,axis=0,prepend=np.zeros((order,64),dtype="<i4"))
    arrays=encode_integer(residual)+encode_integer(bits)
    coded=zlib.compress(arrays,3)
    check=reconstruct(coded,power,order)
    if check.tobytes()!=x.tobytes():
        raise ArithmeticError("Inexact compressed path")
    return coded,power,order


def reconstruct(coded,power,order):
    data=zlib.decompress(coded)
    n=len(data)//2
    a=decode_integer(data[:n]).reshape(-1,64)
    for _ in range(order):
        np.cumsum(a,dtype="<i4",axis=0,out=a)
    z=(a.astype("<f4")/np.float32(2.**power)).view("<i4")
    z+=decode_integer(data[n:]).reshape(-1,64)
    return z.view("<f4")


def compress(path,key):
    raw=path.read_bytes()
    token=('window.rawFlight("'+key+'","').encode()
    if not raw.startswith(token) or not raw.endswith(b'");\n'):
        raise ValueError("Unexpected path "+str(path))
    floats=base64.b64decode(raw[len(token):-4],validate=True)
    x=np.frombuffer(floats,"<f4").reshape(6000,64)
    data,power,order=packet(x)
    return (f'packedFlight("{key}",{order},{power},"'.encode()+base64.b64encode(data)+b'");\n',
            sha256(floats).hexdigest())


def convert(folder,out):
    folder=Path(folder)
    out=Path(out)
    if folder.resolve()==out.resolve():
        raise ValueError("Preserve the original results")
    out.mkdir(exist_ok=True,parents=True)
    catalog=folder/"catalog.js"
    source=catalog.read_text(encoding="utf8").strip()
    index=json.loads(source.removeprefix("window.lorenz=").removesuffix(";"))
    keys={v["key"] for seed in index["models"].values() for variant in seed.values()
          for v in variant["values"]}
    keys.update("truth_"+str(i) for i in range(index["n"]))
    totals=[0,0]
    hashes={}
    for i,key in enumerate(sorted(keys)):
        path=folder/(key+".js")
        dest=out/path.name
        payload,original=compress(path,key)
        hashes[key]=original
        if not dest.exists() or dest.read_bytes()!=payload:
            tmp=dest.with_suffix(".part")
            tmp.write_bytes(payload)
            tmp.replace(dest)
        totals[0]+=path.stat().st_size
        totals[1]+=len(payload)
        if i%32==0 or i+1==len(keys):
            print("Exact paths",i+1,"of",len(keys),"MiB"," -> ".join(f"{n/2**20:.2f}" for n in totals),flush=True)
    shutil.copyfile(catalog,out/catalog.name)
    (out/"checksums.json").write_text(json.dumps(hashes,sort_keys=True),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("viewer/data/lorenz"))
    p.add_argument("--out",type=Path,default=Path("experiments/packed/lorenz"))
    args=p.parse_args()
    convert(args.input,args.out)
