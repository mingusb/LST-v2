"""Export short, silent simulator excerpts for the flight selector."""
import argparse
import json
from pathlib import Path
import subprocess
import imageio_ffmpeg as ff

CHAPTERS={
    "hero":("first_light",6,0,84,"First light","Fall past the inner disk"),
    "north":("northern_passage",681,634,108,"Northern passage","3.6 turns to a polar crossing"),
    "burn":("ignition",145,116,108,"Ignition","A maneuver commanded by the LST"),
    "round":("umbra",135,118,108,"Umbra","A radial fall and a circular shadow"),
    "zenith":("zenith",80,48,106,"Zenith","A polar view of the photon ring"),
    "slingshot":("slingshot",55,38,108,"Slingshot","A flyby against the spin and back out"),
    "eclipse":("eclipse",263,182,108,"Eclipse","A circular shadow against the Milky Way"),
    "flare":("flare",215,169,108,"Flare","The same camera with a luminous disk"),
}


def export(key,src,dest):
    stem,poster,start,count,title,summary=CHAPTERS[key]
    source=src/(stem+".mp4")
    meta=json.loads(source.with_suffix(".json").read_text(encoding="utf8"))
    fps=meta["fps"]
    if start+count>meta["frames"]:
        raise ValueError("Missing film segment")
    dest.mkdir(parents=True,exist_ok=True)
    image=dest/(key+".jpg")
    video=dest/(key+".preview.mp4")
    def source_at(first):
        return [ff.get_ffmpeg_exe(),"-loglevel","error","-y","-threads","2","-ss",
        "%.8f"%(first/fps),"-i",str(source),"-an","-filter_threads","1"]
    subprocess.run(source_at(poster)+["-vf","scale=880:440:flags=lanczos","-frames:v","1",
                   "-threads","1","-q:v","2",str(image)],check=True)
    subprocess.run(source_at(start)+["-vf","scale=640:320:flags=lanczos,setsar=1,format=yuv420p",
                "-frames:v",str(count),"-c:v","libx264","-threads","2","-preset","fast",
                "-crf","18","-movflags","+faststart",str(video)],check=True)
    if ff.count_frames_and_secs(str(video))[0]!=count:
        raise ValueError("Bad preview duration")
    print(title,poster,start,count,flush=True)
    return dict(id=key,title=title,caption=summary,exposure=poster,previewStart=start,
            previewLength=count,spin=meta["spin"],fps=fps,count=meta["frames"],source=source.name,
            width=meta["width"],height=meta["height"],crossing=meta["first_frame_inside"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("movies"))
    p.add_argument("--dest",type=Path,default=Path("viewer/data/films"))
    p.add_argument("--films",nargs="+",choices=list(CHAPTERS),default=list(CHAPTERS))
    a=p.parse_args()
    entries=[export(k,a.root,a.dest) for k in a.films]
    (a.dest/"gallery.js").write_text("window.filmGallery="+json.dumps(entries,ensure_ascii=False)+";\n",encoding="utf8")
