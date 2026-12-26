"""Capture a GPU forward pass for the paper and the interactive ViT figure.

The movie archive contains the original float detector values and native
network outputs. Replay one *prefix* with the identical checkpoint and
verify every forecast. No future sample enters a query. Store the actual
patch probabilities, including the four register columns.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from lrt.kerr.training import load_net
from lrt.kerr.vit5 import rotate
from lrt.kerr.sensors import SMALL


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def spatial(v,frame):
    """Independently propagate tokens and check the spatial module after each step."""
    if frame.ndim!=3 or tuple(frame.shape)!=(32,64,3) or v.blocks.passes!=1 or not v.lift:
        raise ValueError("The illustration requires 32 colour patches and the one-pass ViT.")
    raw=(frame.reshape(4,8,8,8,3).transpose(1,2).reshape(1,32,192)-.15)*4
    rgb=v.patch(raw)
    extra=v.lift(raw,v.quadratic,v.fourier)
    h=rgb+v.position+extra
    patches=h.clone()
    m=v.blocks
    h=torch.cat([h,m.registers],1)
    rows=[h[0]]
    probs=[]
    for layer in m.blocks:
        if not layer.spatial or layer.heads!=3:
            raise ValueError("Unexpected attention configuration")
        before=h
        qkv=layer.qkv(layer.pre(h)).view(1,36,3,3,16)
        q,k,value=qkv.permute(2,0,3,1,4).unbind(0)
        q=rotate(layer.q(q),m.cos,m.sin)
        k=rotate(layer.k(k),m.cos,m.sin)
        a=((q@k.transpose(-2,-1))/4.).softmax(-1)
        torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))
        probs.append(a[0])
        update=(a@value).transpose(1,2).reshape(1,36,48)
        y=before+layer.gain[0]*layer.out(update)
        actual=layer(before,m.cos,m.sin)
        torch.testing.assert_close(y+layer.gain[1]*layer.ff(y),actual,rtol=2.e-5,atol=1.e-5)
        h=actual
        rows.append(h[0])
    torch.testing.assert_close(h[:,:32],m(patches))
    reduced=v.pool[:3](h[:,:32])
    visual=v.pool[3:](reduced)
    torch.testing.assert_close(visual,v.pool(m(patches)))
    return dict(tokens=torch.stack(rows),attn=torch.stack(probs),
                reduced=reduced[0],visual=visual[0],
                components=torch.stack((rgb[0],v.position[0],extra[0])))


def as_arrays(data):
    return {k:v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else np.asarray(v)
            for k,v in data.items()}


@torch.inference_mode()
def replay(model,frames,aux):
    if len(frames)<8 or len(aux)!=len(frames) or model.training or model.variant!="full":
        raise ValueError("Expected a prefix from the full model")
    device=next(model.parameters()).device
    if device.type!="cuda" or frames.device!=device or aux.device!=device:
        raise ValueError("Capture requires the model and the input prefix on the same CUDA device")
    inputs=torch.cat((frames.flatten(1),aux),-1)
    if not inputs.isfinite().all() or not (aux[:,0]==1).all() or (aux[:,1:]!=0).any():
        raise ValueError("Expected a valid camera-only prefix")
    state=model.init_state(batch_size=1,device=device)
    steps={k:[] for k in ("h_bu","h_dest","h_in","h_src")}
    predictions=[]
    gate=model.recirc_gate
    for i,row in enumerate(inputs):
        old=state.z_prev_s
        y,state,info=model.step(row[None,None],state,return_attn=True)
        for key,entries in steps.items():
            entries.append(info[key][0,0].clone())
        predictions.append(y[0,0])
        if i>0:
            torch.testing.assert_close(old[0,0],steps["h_src"][i-1],rtol=0,atol=0)
    b=steps["h_bu"][-1]
    prev=steps["h_src"][-2]
    a,d=gate.mlp(gate.ln_in(torch.cat([prev,b]))).chunk(2,-1)
    alpha=a.sigmoid().clamp_max(gate.cfg.max_alpha)
    beta=d.sigmoid()
    visual=beta*b
    delayed=alpha*prev*(b.norm()/(prev.norm()+gate.eps))
    total=visual+delayed
    mixed=total*b.norm()/(total.norm()+gate.eps)
    torch.testing.assert_close(mixed,steps["h_dest"][-1],rtol=1.e-5,atol=4.e-6)
    r=spatial(model.cont_encoder,frames[-1])
    v=model.cont_encoder
    signal=v.instruments(torch.cat((aux[-1,:4],v.survey(aux[-1:])[0]*3.)))
    torch.testing.assert_close(v.norm(r["visual"]+signal),b,rtol=2.e-5,atol=2.e-5)
    y=torch.stack(predictions)
    result=dict(frame=frames[-1],direct=y[-1,SMALL:].reshape(32,64,3),**r,
        alpha=alpha,beta=beta,delayed=delayed,current=visual,auxiliary=signal,
        temporal=torch.stack([h[0] for h in info["attns"]]),
        **{k:torch.stack(v)[-8:] for k,v in steps.items()})
    return as_arrays(result),y.cpu().numpy()


def write_web(data,meta,path):
    def encode(x):
        return np.round(x.astype(float),7).tolist()
    payload={k:encode(v) for k,v in data.items()}
    payload["meta"]=meta
    path.parent.mkdir(exist_ok=True,parents=True)
    text=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    path.write_text("window.lstTrace="+text+";\n",encoding="utf8",newline="\n")


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(101)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--movie",type=Path,default=Path("movies/hero"))
    ap.add_argument("--index",type=int,default=32,help="Input index counted from zero")
    ap.add_argument("--out",type=Path,default=Path("results/illustrations"))
    ap.add_argument("--web",type=Path,default=Path("viewer/data/geometry/lst_trace.js"))
    ap.add_argument("--archive",type=Path,help="Alternative portable prefix with provenance")
    ap.add_argument("--weights",type=Path)
    opt=ap.parse_args()
    t=opt.index
    if opt.archive:
        with np.load(opt.archive,allow_pickle=False) as a:
            frames,aux,outcome=(a[k].copy() for k in ("detector","aux","output"))
            log=json.loads(str(a["metadata"]))
            t=len(frames)-1
    else:
        src=opt.movie/"prediction.npz"
        log=json.loads((opt.movie/"inference.json").read_text(encoding="utf8"))
        log={k:log[k] for k in ("model","weights_sha256","source")}
        log["movie_archive_sha256"]=digest(src)
        with np.load(src,allow_pickle=False) as a:
            if not 7<=t<len(a["target_frame"]) or a["target_frame"][t]!=t+1:
                raise ValueError("Time index outside the verified movie")
            frames,aux,outcome=(a[k][:t+1].copy() for k in ("detector","aux","output"))
    folder=opt.weights or Path(log["model"].replace("\\","/"))
    if digest(folder/"model.pt")!=log["weights_sha256"]:
        raise ValueError("Wrong film checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("A new trace requires CUDA. The preprint builds from the saved trace without a model pass.")
    torch.set_float32_matmul_precision("highest")
    model,cfg=load_net(folder,device="cuda")
    device=next(model.parameters()).device
    arrays,pred=replay(model,torch.from_numpy(frames).to(device),torch.from_numpy(aux).to(device))
    delta=float(np.abs(pred-outcome).max())
    print(f"Maximum stored-output discrepancy {delta:.8g}",flush=True)
    if not np.isfinite(delta) or delta>2.e-4:
        raise ValueError("Stored and repeated predictions disagree")
    if any(not np.isfinite(tensor).all() for tensor in arrays.values()):
        raise ValueError("Nonfinite intermediate")
    img=arrays["frame"].reshape(4,8,8,8,3).transpose(0,2,1,3,4).reshape(32,64,3)
    # Mark the patch with largest within-patch variation in mean RGB intensity.
    ix=int(img.mean(-1).std(-1).argmax())
    meta=dict(**log,frame=t,seed=int(cfg.seed),patch=ix,block=0,
              max_error=delta,steps=t+1,domain="camera",device=str(device))
    opt.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(opt.out/"lst_state.npz",**arrays,meta=json.dumps(meta))
    if not opt.archive:
        np.savez_compressed(opt.out/"prefix.npz",detector=frames,aux=aux,output=outcome,
                            metadata=json.dumps(log))
    write_web(arrays,meta,opt.web)
    print("Trace",t,"patch",ix,"dimensions",{k:v.shape for k,v in arrays.items()})
    print("Attention maxima",arrays["attn"][0,:,ix,:].max(-1),
          "register mass",arrays["attn"][0,:,ix,32:].sum(-1))
    print("Frame intensity",np.quantile(frames[-1],[.1,.5,.95,.99]))


if __name__=="__main__":
    main()
