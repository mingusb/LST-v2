"""Exercise both decoders and the independent movie audit across the horizon."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import subprocess
import imageio_ffmpeg as ff
import numpy as np
import torch

from lrt.kerr.live import PROFILE,activate
from lrt.kerr.inference import infer
from lrt.kerr.native import native_video
from lrt.kerr.movies import frames
from lrt.kerr.training import load_net
from lrt.kerr.detail_data import features
from verify_film import evaluate


def run(base,head,out,device="cuda"):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out.mkdir(exist_ok=True,parents=True)
    video=out/"clip.mp4"
    bank=out/"clip.npz"
    name="preview"
    pred=out/name
    start,count=326,32
    # Retain the frame immediately before and the frame after the horizon.
    with np.load("data/kerr/round.npz") as f:
        data={k:f[k] for k in f.files}
    config=json.loads(str(data["config"]))
    assert start<config["first_frame_inside"]<start+count-1
    subprocess.run([ff.get_ffmpeg_exe(),"-v","error","-y","-threads","2","-ss",
        "%.9f"%(start/config["fps"]),"-i","movies/umbra.mp4","-an","-filter_threads","1",
        "-vf","scale=256:128:flags=lanczos","-frames:v",str(count),"-c:v","libx264",
        "-threads","2","-crf","16",str(video)],check=True)
    arrays={k:v[:,start:start+count] if v.ndim>=2 else v for k,v in data.items()}
    config.update(width=256,height=128,frames=count,first_frame_inside=config["first_frame_inside"]-start)
    arrays["config"]=json.dumps(config)
    np.savez_compressed(bank,**arrays)
    infer(base,pred,source=video,bank=bank,interval=1,device=device,controller=head)
    print("Physical state predictions complete",flush=True)
    checks=native_video(base,video,pred/"direct.mp4",device=device,controller=head,
                        compare=pred/"prediction.npz")
    assert checks["identical_controlled_hidden"] and checks["identical_sensor"]
    assert len(list(frames(pred/"direct.mp4")))==count-1
    evaluate(SimpleNamespace(movies=out,device=device,decode=device,profile=PROFILE,
                             suffix="",site=out/"data"),name)
    report=json.loads((pred/"maintenance.json").read_text(encoding="utf8"))
    assert report["paired"]["equal_metrics"]==50 and report["rgb_equal"]
    assert set(report["regions"])=={"outside","inside"}
    assert report["output_max"]==0.
    with np.load(pred/"maintenance.npz") as a,np.load(pred/"criticality.npz") as b:
        np.testing.assert_array_equal(a["final"],b["metrics"])
        np.testing.assert_array_equal(a["frames"],b["frames"])
    # The training extractor sees the exact same past through its segment
    # interface. A changed future image must leave all earlier features alone.
    net,_=load_net(base,device)
    active=activate(base,head,device=device)
    pixels=torch.from_numpy(np.stack(list(frames(video))))[None]
    preload=torch.empty((1,0,32,64,3),dtype=torch.uint8)
    field,color,z=features(net,pixels,preload,device,active=active)
    with np.load(pred/"prediction.npz") as archive:
        actual=torch.from_numpy(archive["control_hidden"][1:]).to(device)
    torch.testing.assert_close(z,net.ln_f(actual),rtol=0,atol=1.e-6)
    pixels[:,-1]=255-pixels[:,-1]
    second=features(net,pixels,preload,device,active=active)
    for old,new in zip((field,color,z),second):
        torch.testing.assert_close(old,new,rtol=0,atol=0)
    print("Exact controlled trajectory replay, source and movie states agree, no final-frame leakage")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=Path("results/video/p1/101/closed_path"))
    p.add_argument("--controller",type=Path,default=Path(
        "results/calibrated_readout/101/closed_path/fast_heads_moments/history/readout.pt"))
    p.add_argument("--out",type=Path,default=Path("experiments/controlled_clip"))
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    run(a.model,a.controller,a.out,a.device)
