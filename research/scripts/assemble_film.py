"""Synchronize camera, learned forecast, withheld target and projected camera.

The native and pose heads must agree about the exact detector values and model
checkpoint. No new interpolation in time, no smoothing of the inferred pose.
"""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import subprocess
import struct

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image,ImageDraw
from filmstrip import face

TITLES={
    "hero":"First light","north":"Northern passage","round":"Umbra","burn":"Ignition",
    "orbit":"Across the disk","zenith":"Zenith","locked":"At the threshold"
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data_for(folder,version="native"):
    info=read(folder/"inference.json")
    meta=read(folder/(version+".json"))
    if version=="phase" and meta["sky_transport"]!="phase":
        raise ValueError("The selected comparison needs sky alignment")
    raw=read(folder/"raw.json")
    project=read(folder/"projection.json")
    source=Path(meta["source"])
    geom=read(source.with_suffix(".json"))
    n=info["targets"]
    law=info.get("controller")
    if any(m.get("controller")!=law for m in (meta,raw,project)):
        raise ValueError("The comparison mixes different feedback controllers")
    if law and not all(m["identical_controlled_hidden"] for m in (meta,raw)):
        raise ValueError("The image and pose decoders use different recurrent states")
    if project.get("outer",16.)!=geom.get("outer",16.):
        raise ValueError("Different outer disk radii")
    if (not all(v["weights_sha256"]==info["weights_sha256"] for v in (project,meta,raw))
        or not all(m["identical_sensor"] and m["max_pose_discrepancy"]<=2.e-4 and
                   m["targets"]==n and m["source"]==info["source"] for m in (meta,raw))
        or not meta["limb_constraint"] or raw["limb_constraint"] or project["frames"]!=n
        or project["unresolved"] or geom["frames"]!=n+1 or not source.is_file()):
        raise ValueError("Inconsistent cameras, invalid rays, frame counts or weight provenance")
    if meta["width"]!=project["width"] or project["height"]!=meta["height"]:
        raise ValueError("Mismatched raster dimensions")
    with np.load(folder/"prediction.npz") as z,np.load(source.with_suffix(".npz")) as truth:
        if not np.array_equal(z["target_frame"],np.arange(1,n+1)) or not z["seen"].all():
            raise AssertionError("Missing or shifted targets")
        for k in ("pose","state","roll","tau","yaw"):
            if not np.allclose(z["true_"+k],truth[k][0,1:],rtol=1.e-6,atol=1.e-6):
                raise AssertionError(f"Wrong film reference for {k}")
        if not np.allclose(truth["a"][0],z["true_a"],rtol=1.e-6):
            raise AssertionError("Mismatched black hole spin")
        if "pitch" in truth and not np.allclose(truth["pitch"][0,1:],z["true_pitch"]):
            raise AssertionError("Mismatched gimbal pitch")
        arrays={}
        def add(key,values):
            if not np.isfinite(values).all() or np.asarray(values).shape!=(n,):
                raise ValueError(f"Invalid series {key}")
            arrays[key]=np.asarray(values,dtype=float).round(8).tolist()
        for k,key in (("","model"),("true_","actual")):
            a=z[k+"a"]
            add(key+"Spin",a)
            add(key+"Radius",z[k+"pose"][:,0])
            add(key+"Lat",np.rad2deg(z[k+"pose"][:,1]))
            add(key+"Lon",np.rad2deg(z[k+"pose"][:,2]))
            add(key+"Horizon",1.+np.sqrt(1.-a*a))
        for k,key in (("true_tau","tau"),("error_angle_deg","bearingError"),
                      ("error_radius_pct","radiusError"),("error_rgb_mae","sensorMAE"),
                      ("error_hold_mae","sensorHold")):
            add(key,z[k])
        detect=lambda m:int(1+np.flatnonzero(m)[0]) if np.any(m) else None
        actual=detect(z["error_actual"])
        predicted=detect(z["error_inside"])
        if actual!=geom.get("first_frame_inside"):
            raise AssertionError(f"Incorrect crossing alignment {actual}")
        detector={k:base64.b64encode(np.ascontiguousarray(z[k],dtype=np.uint8)).decode("ascii")
                  for k in ("sensor","direct","actual")}
        detector["shape"]=[n,32,64,3]
    for key,report,col in (("nativeMAE",meta,"mae"),("holdMAE",meta,"hold"),("rawMAE",raw,"mae")):
        add(key,np.asarray(report["frames"])[:,report["columns"].index(col)])
    run=info["settings"]
    d=dict(id=folder.name,title=TITLES.get(folder.name,folder.name.title()),
           controller={k:law[k] for k in ("case","sha256","history_lags","law")} if law else None,
           model=run["variant"],seed=run["seed"],weights=info["weights_sha256"],
           decoder=meta["decoder_sha256"],width=meta["width"],height=meta["height"],
           version=version,sky=meta.get("sky_transport",False),
           fps=info["fps"],count=n,crossing=actual,estimated=predicted,
           source=source.name,resolution=[meta["width"],meta["height"]],
           actualMAE=meta["means"]["mae"],rawMAE=raw["means"]["mae"],
           hold=meta["means"]["hold"],metrics=info["metrics"],series=arrays,
           sweep=geom.get("azimuth_turns"),lat=geom.get("cross_latitude"),
           km=geom.get("cross_tau"),speed=geom.get("speed_cross_local"),
           comparison=meta["max_pose_discrepancy"],geometry=geom)
    if "navigation" in geom:
        control=geom["navigation"]
        root=Path("results/mission/test/p1")/str(control["pilot_seed"])/control["pilot"]/"first"
        if control["pilot_hash"]!=d["weights"] or control["trace"]!=read(root/"events.json")["navigation"]["trace"]:
            raise ValueError("Mismatched sparse navigation experiment")
        with np.load(root/"controller.npz") as f:
            rgb=(f["detector"]*255.).round().clip(0,255).astype(np.uint8)
            if (len(rgb)!=len(control["trace"]) or int(f["trigger"])!=geom["sparse_trigger"]
                    or int(f["flight"])!=geom["flight"] or not control["trace"][-1]["triggered"]):
                raise ValueError("Inconsistent controller prefix")
            control["images"]=base64.b64encode(rgb.tobytes()).decode("ascii")
    return d,detector,source


def options(crf,fps):
    return ["-an","-r",str(fps),"-fps_mode","cfr","-c:v","libx264","-preset","fast","-threads","3","-crf",str(crf),
        "-pix_fmt","yuv420p","-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709",
        "-g",str(round(fps)),"-bf","2","-movflags","+faststart"]


def packet_table(file):
    """Read sample timings from our single-track, fast-start MP4 files."""
    with Path(file).open("rb") as f:
        meta=f.read(1024*1024)
    def field(tag,i):
        return struct.unpack_from(">I",meta,meta.index(tag)+i)[0]
    def entries(tag):
        if tag not in meta:
            return []
        return [(field(tag,i*8+12),field(tag,i*8+16)) for i in range(field(tag,8))]
    if field(b"mdhd",4)>>24:
        raise ValueError("Expected a short single-track MP4 with a 32-bit timebase")
    return field(b"mdhd",16),field(b"mdhd",20),entries(b"stts"),entries(b"ctts")


def validate_timing(path,n,fps):
    """An xstack output can have an intact final frame with zero duration."""
    rate,duration,stts,ctts=packet_table(path)
    step=round(rate/fps)
    if abs(rate-step*fps)>1.e-4 or sum(k for k,v in stts)!=n:
        raise ValueError("Incorrect frame count or unsupported time base")
    if stts==[(n-1,step),(1,0)]:
        target=path.with_suffix(".time.mp4")
        subprocess.run([ff.get_ffmpeg_exe(),"-loglevel","error","-y","-i",str(path),
                  "-map","0:v:0","-c","copy","-bsf:v",f"setts=pts=PTS:dts=DTS:duration={step}",
                  "-movflags","+faststart",str(target)],check=True)
        if packet_table(target)!=(rate,n*step,[(n,step)],ctts):
            raise ValueError("Remux altered the presentation order")
        target.replace(path)
    elif stts!=[(n,step)] or duration!=n*step:
        raise ValueError(f"Unexpected sample timing {path}, {stts}")


def encode_grid(folder,d,source,output,width=None,crf=14):
    # Tile numbers 0 and 2 are successive samples of the same simulator.
    # All quadrants have identical dimensions. Cropping cannot change aspect.
    width=width or d["width"]
    if width%4:
        raise ValueError("Each quadrant must have even width and height")
    size=f"scale={width}:{width//2}:flags=lanczos"
    n=d["count"]
    chain=(f"[0:v]{size},split=2[s][t];[s]trim=end_frame={n},setpts=PTS-STARTPTS[src];"
           "[t]trim=start_frame=1,setpts=PTS-STARTPTS[dst];"
           f"[1:v]{size},setpts=PTS-STARTPTS[n];[2:v]{size},setpts=PTS-STARTPTS[p];"
           "[src][n][dst][p]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1,setsar=1[grid]")
    tmp=output.with_suffix(".tmp.mp4")
    cmd=[ff.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y","-filter_complex_threads","2"]
    for name in (source,folder/(d["version"]+".mp4"),folder/"estimated_camera.mp4"):
        cmd+=["-threads","2","-i",str(name)]
    cmd+=["-filter_complex",chain,"-map","[grid]","-frames:v",str(n)]
    subprocess.run(cmd+options(crf,d["fps"])+[str(tmp)],check=True)
    validate_timing(tmp,n,d["fps"])
    actual=round(ff.count_frames_and_secs(str(tmp))[0])
    if actual!=n:
        raise ValueError(f"Expected {n} frames in {tmp}, found {actual}")
    tmp.replace(output)
    print(output,n,"synchronized frames",round(output.stat().st_size/2**20,1),"MiB",flush=True)


def export(d,detector,output):
    output.mkdir(parents=True,exist_ok=True)
    name=d["id"]
    obj=json.dumps(d,separators=(",",":"),allow_nan=False)
    blob=json.dumps(detector,separators=(",",":"))
    for key,field,content in (("log","flightData",obj),("detector","sensorData",blob)):
        path=output/f"{name}.{key}.js"
        path.write_text(f'window.{field}["{name}"]='+content+";\n",encoding="utf-8")


def screen(folder,d):
    """Encode a labeled 1080p review print, without changing the raw grid."""
    root=folder/"sync.mp4"
    output=folder/"screening.mp4"
    tmp=output.with_suffix(".tmp.mp4")
    n=d["count"]
    fps=d["fps"]
    width=1920
    # Pipe only the graphical 120-pixel strip. Do all scaling and composition
    # in ffmpeg. The source file has exactly one frame per target.
    filtergraph=("[0:v]scale=1920:960:flags=lanczos,split=2[x][y];"
        "[x]crop=1920:480:0:0[top];[y]crop=1920:480:0:480[bottom];"
        "[1:v]scale=1920:120:out_color_matrix=bt709,format=yuv420p,split=3[a][b][c];"
        "[a]crop=1920:40:0:0[r1];[b]crop=1920:40:0:40[r2];[c]crop=1920:40:0:80[r3];"
        "[r1][top][r2][bottom][r3]vstack=inputs=5:shortest=1,setsar=1[out]")
    cmd=[ff.get_ffmpeg_exe(),"-loglevel","error","-y","-filter_complex_threads","2",
         "-threads","2","-i",str(root),"-f","rawvideo","-pix_fmt","rgb24","-s","1920x120",
         "-r",str(fps),"-i","pipe:0","-filter_complex",filtergraph,"-map","[out]","-frames:v",str(n)]
    blank=Image.new("RGB",(width,120),"#0d121b")
    ink=ImageDraw.Draw(blank)
    heading=face(22,True)
    small=face(18)
    for x,y,label,color in [(24,4,"01     Probe camera     /     Observed at t","#e5ebf5"),
                            (984,4,"02     LST + native decoder     /     Forecast at t + 1","#ffca87"),
                            (24,44,"03     Kerr simulator     /     Withheld until t + 1","#e5ebf5"),
                            (984,44,"04     Ray trace of LST camera estimate     /     t + 1","#7de0dd")]:
        ink.text((x,y),label,font=heading,fill=color)
    ink.text((24,86),"LST     /     "+d["title"]+"     ·     "+d["model"].replace("_"," ")+"     ·     seed "+str(d["seed"]),
             font=small,fill="#b0bed2")
    ink.text((1894,85),"Star map     ·     Ernie Wright / NASA SVS",font=small,fill="#a5b4c8",anchor="ra")
    series=d["series"]
    def label(k,i):
        inside=series[k+"Radius"][i]<series[k+"Horizon"][i]
        return ("Inside" if inside else "Outside")+f"     r / M   {series[k+'Radius'][i]:.3f}"
    with subprocess.Popen(cmd+options(15,fps)+[str(tmp)],stdin=subprocess.PIPE) as enc:
        for i in range(n):
            strip=blank.copy()
            pen=ImageDraw.Draw(strip)
            pen.text((936,6),f"Exposure {i:03d}",font=small,fill="#ccd2da",anchor="ra")
            pen.text((1896,6),f"MAE   {series['nativeMAE'][i]:.4f}",font=small,fill="#ffca87",anchor="ra")
            pen.text((936,46),label("actual",i),font=small,fill="#ccd2da",anchor="ra")
            pen.text((1896,46),label("model",i),font=small,fill="#7de0dd",anchor="ra")
            pen.text((960,85),f"Target {i+1:03d} / {n}      ·      Probe time   {series['tau'][i]:.3f} M",
                     font=small,fill="#eff5fa",anchor="ma")
            pen.rectangle((0,117,round(width*(i+1)/n),119),fill="#ffca87")
            enc.stdin.write(strip.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Could not encode the review film")
    validate_timing(tmp,n,fps)
    if ff.count_frames_and_secs(str(tmp))[0]!=n:
        raise ValueError("Presentation length mismatch")
    tmp.replace(output)
    print(output,round(output.stat().st_size/2**20,1),"MiB",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("flights",nargs="+")
    ap.add_argument("--root",type=Path,default=Path("movies"))
    ap.add_argument("--viewer",type=Path,default=Path("viewer/data/films"))
    ap.add_argument("--skip-grid",action="store_true")
    ap.add_argument("--version",choices=["native","phase"],default="phase")
    ap.add_argument("--update",nargs="+",help="Rebuild only these named grids while listing every film")
    ap.add_argument("--screen",action="store_true")
    a=ap.parse_args()
    rows=[]
    for flight in a.flights:
        folder=a.root/flight
        d,sensors,source=data_for(folder,a.version)
        print(d["title"],"actual",d["crossing"],"estimated",d["estimated"],flush=True)
        update=not a.update or flight in a.update
        sources=[source,folder/(a.version+".mp4"),folder/"estimated_camera.mp4"]
        proof=folder/"sync.json"
        if not a.skip_grid and update:
            encode_grid(folder,d,source,folder/"sync.mp4")
            proof.write_text(json.dumps(dict(version=a.version,weights=d["weights"],
                 sha256=[hashlib.sha256(q.read_bytes()).hexdigest() for q in sources])),encoding="utf-8")
        else:
            if not (folder/"sync.mp4").exists() or not proof.exists():
                raise ValueError("Rebuild grids once to record their source fingerprints")
            expected=read(proof)
            if (expected["version"]!=a.version or expected["weights"]!=d["weights"] or
                expected["sha256"]!=[hashlib.sha256(q.read_bytes()).hexdigest() for q in sources]):
                raise ValueError(f"Stale video grid at {folder}")
        export(d,sensors,a.viewer)
        if a.screen and update:
            screen(folder,d)
        rows.append({k:d[k] for k in ("id","title","model","seed","count","fps","source")})
    manifest=dict(movieRoot="../movies/",flights=rows)
    (a.viewer/"index.js").write_text("window.filmIndex="+json.dumps(manifest)+";\n",encoding="utf-8")


if __name__=="__main__":
    main()
