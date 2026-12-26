"""Build a self-contained, subdirectory-safe copy of Flight Lab for GitHub Pages."""
import argparse
import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlparse,unquote
import zlib

from site_video import checksum,read_js

MAX_PAGES=1_000_000_000
MAX_BLOB=100*2**20
TABLE=re.compile(rb'window\.(probes|filmAudit|flightData|sensorData)\["([-a-zA-Z0-9_]+)"\]=(.*);',re.S)


def pack_record(payload):
    match=TABLE.fullmatch(payload.strip())
    if not match:
        raise ValueError("Unsupported data file format "+repr(payload[:60]))
    table,key,raw=match.groups()
    json.loads(raw)
    b=zlib.compress(raw,6)
    if zlib.decompress(b)!=raw:
        raise ArithmeticError("Failed to verify compressed data")
    return b'packedData("'+table+b'","'+key+b'","'+base64.b64encode(b)+b'");\n'


def script(key,data):
    return ("window."+key+"="+json.dumps(data,ensure_ascii=False,allow_nan=False,
                          separators=(",",":"))+";\n").encode("utf8")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]

    def handle_starttag(self,tag,attrs):
        self.links.extend(value for key,value in attrs if key in ("href","src","poster") and value)


def validate_links(root,files):
    for f in files:
        if not f.endswith(".html"):
            continue
        p=Links()
        p.feed((root/f).read_text(encoding="utf8"))
        for location in p.links:
            ref=urlparse(location)
            if ref.scheme in ("http","https","mailto","data") or not ref.path:
                continue
            if ref.scheme or ref.netloc or ref.path.startswith("/"):
                raise ValueError(f"{f} absolute link {location}")
            target=((root/f).parent/unquote(ref.path)).resolve().relative_to(root.resolve()).as_posix()
            if target not in files:
                raise FileNotFoundError(f"{f} links to missing {target}")


class Bundle:
    def __init__(self,out):
        self.out=out.resolve()
        self.out.mkdir(exist_ok=True,parents=True)
        if any(self.out.iterdir()) and not (self.out/".nojekyll").exists():
            raise ValueError("Build in an empty directory or a previous site output")
        self.files={}
        self.totals={}
        self.put(".nojekyll",b"")
        # Keep the manifest valid on Windows with automatic CRLF conversion.
        self.put(".gitattributes",b"* -text\n")

    def put(self,name,value):
        dst=(self.out/name).resolve()
        name=dst.relative_to(self.out).as_posix()
        if name in self.files:
            raise ValueError("Duplicate asset "+name)
        dst.parent.mkdir(exist_ok=True,parents=True)
        src=isinstance(value,Path)
        if src and value.resolve()==dst:
            raise ValueError("Refusing to overwrite a source file")
        digest=checksum(value) if src else hashlib.sha256(value).hexdigest()
        size=value.stat().st_size if src else len(value)
        if size>=MAX_BLOB:
            raise ValueError(f"{name} too large for a regular GitHub file")
        if not dst.exists() or dst.stat().st_size!=size or checksum(dst)!=digest:
            tmp=dst.with_suffix(dst.suffix+".pending")
            if src:
                shutil.copyfile(value,tmp)
            else:
                tmp.write_bytes(value)
            tmp.replace(dst)
        self.record(name,digest,size)

    def record(self,name,digest,size):
        if name in self.files:
            raise ValueError("Duplicate entry "+name)
        self.files[name]=dict(sha256=digest,bytes=size)
        group=name.split("/")[0] if "/" in name else "ui"
        if group=="data":
            group="data/"+name.split("/")[1] if name.count("/")>1 else "tables"
        self.totals[group]=self.totals.get(group,0)+size

    def reuse_media(self,cache):
        """Refresh the reader while leaving the previous media export intact."""
        manifest=json.loads((cache/"site-manifest.json").read_text(encoding="utf8"))
        if sum(d["bytes"] for d in manifest["files"].values())!=manifest["bytes"]:
            raise ValueError("Incomplete site manifest")
        keep=("movies/","data/lorenz/","data/films/","data/retention/")
        for name,meta in manifest["files"].items():
            if not name.startswith(keep):
                continue
            path=(self.out/name).resolve()
            if (not path.is_relative_to(self.out) or not path.is_file() or
                path.stat().st_size!=meta["bytes"] or not re.fullmatch("[0-9a-f]{64}",meta["sha256"])):
                raise ValueError("Missing or changed asset. Run a full build for "+name)
            # Use the previous hash only for unchanged media. A separate
            # --verify operation rehashes every byte in the deployment.
            self.record(name,meta["sha256"],meta["bytes"])
        if "data/films/index.js" not in self.files:
            raise ValueError("A refresh requires an existing media export")

    def finish(self,cache):
        validate_links(self.out,self.files)
        unexpected=sorted(set(entries(self.out))-set(self.files))
        if unexpected:
            raise ValueError("Unlisted files in the upload directory "+str(unexpected[:4]))
        total=sum(self.totals.values())
        biggest=max(self.files,key=lambda name:self.files[name]["bytes"])
        report=dict(bytes=total,largest=biggest,groups=self.totals,files=self.files)
        print("Groups (MB)",{k:round(v/1.e6,2) for k,v in self.totals.items()},flush=True)
        print(len(self.files),"files,",total,"bytes,",biggest,"largest",flush=True)
        if total>=MAX_PAGES:
            raise ValueError("Over the Pages site limit")
        cache.mkdir(exist_ok=True,parents=True)
        (cache/"site-manifest.json").write_text(json.dumps(report,indent=2),encoding="utf8")


def lorenz(bundle,cache,viewer,binary=False):
    folder=cache/"lorenz"
    if checksum(viewer/"data/lorenz/catalog.js")!=checksum(folder/"catalog.js"):
        raise ValueError("Stale Lorenz catalogue")
    codes=json.loads((folder/"checksums.json").read_text(encoding="utf8"))
    for key in codes:
        src=folder/(key+".js")
        if binary:
            payload=src.read_bytes()
            label,order,power,other=payload.split(b",",3)
            if label!=b'packedFlight("'+key.encode()+b'"':
                raise ValueError("Mismatched packed file")
            bundle.put("data/lorenz/"+key+".bin",bytes([int(order),int(power)&255])+
                       base64.b64decode(other.split(b'"')[1],validate=True))
        else:
            bundle.put("data/lorenz/"+key+".js",src)
    catalog=read_js(folder/"catalog.js","lorenz")
    catalog["binary"]=binary
    bundle.put("data/lorenz/catalog.js",script("lorenz",catalog))
    bundle.put("data/lorenz/checksums.json",folder/"checksums.json")
    bundle.put("data/lorenz/per_path.csv",Path("results/lorenz96_per_path.csv"))


def gallery_copy(item,cache,root,mode):
    """Only distribute a web copy derived from this exact master."""
    src=root/item["source"]
    if mode=="masters":
        return src,None
    staged=cache/"sources"/src.name
    sidecar=staged.with_suffix(".json")
    if mode=="available" and not (sidecar.exists() and staged.exists()):
        return src,None
    record=json.loads(sidecar.read_text(encoding="utf8"))
    original=record["master"]
    if (original["sha256"]!=checksum(src) or original["source"]!=src.name or
        original["n"]!=item["count"] or original["bytes"]!=src.stat().st_size or
        record["sha256"]!=checksum(staged) or record["bytes"]!=staged.stat().st_size or
        any(record[prop]!=item[prop] for prop in ("width","height","fps"))):
        raise ValueError("Changed original, timing or web encode for "+src.name)
    for key in ("ssim","luma","psnr"):
        q=record["comparison"][key]
        if (not 0<=q["worst_frame"]<item["count"] or not 0<=q["perfect"]<=item["count"]
                or (q["perfect"]<item["count"] and not 0<q["minimum"]<=q["mean"]+1.e-10)):
            raise ValueError("Incomplete transfer measurements for "+src.name)
    return staged,record


def films(bundle,cache,viewer,root,also,gallery_web="masters"):
    assets=viewer/"data/films"
    index=read_js(assets/"index.js","filmIndex")
    gallery=read_js(assets/"gallery.js","filmGallery")
    index["movieRoot"]="movies/"
    ids={v["id"] for v in index["flights"]}
    catalog={f["id"]:f for f in gallery}
    if not ids<=catalog.keys():
        raise ValueError("Flight missing from gallery")
    links=index["links"]={}
    transfers={}
    for key,item in catalog.items():
        for suffix in (".jpg",".preview.mp4"):
            name=key+suffix
            bundle.put("data/films/"+name,assets/name)
        name=item["source"]
        chosen,record=gallery_copy(item,cache,root,gallery_web)
        if record is not None:
            transfers[key]=record
        bundle.put("movies/"+name,chosen)
        links[key]=["original"]
    if transfers:
        index["transfers"]="data/films/transfers.json"
        bundle.put(index["transfers"],json.dumps(transfers,indent=2,allow_nan=False).encode("utf8"))
    bundle.put("data/films/gallery.js",assets/"gallery.js")
    previews=read_js(assets/"seek.js","seekIndex")
    bundle.put("data/films/seek.js",assets/"seek.js")
    for row in index["flights"]:
        key=row["id"]
        original=root/key
        synced=cache/"sync"/key
        meta=json.loads((synced/"sync.json").read_text())
        if (meta["sha256"]!=checksum(synced/"sync.mp4") or meta["input"]["source"]!=checksum(original/"sync.mp4")
            or meta["input"]["frames"]!=row["count"] or meta["fps"]!=row["fps"]):
            raise ValueError("Stale camera copy for "+key)
        sheets=assets/"timeline"
        record=json.loads((sheets/(key+".json")).read_text(encoding="utf8"))
        entry=previews[key]
        stride=entry["columns"]*entry["rows"]
        if (record["source"]!=entry or entry["sha256"]!=meta["input"]["source"]
            or entry["count"]!=row["count"] or entry["fps"]!=row["fps"]
            or len(record["sheets"])!=(row["count"]+stride-1)//stride):
            raise ValueError("Stale frame preview for "+key)
        for number,expected in enumerate(record["sheets"],1):
            frame=sheets/f"{key}.{number:03d}.webp"
            if checksum(frame)!=expected:
                raise ValueError("Incorrect preview "+frame.name)
            bundle.put("data/films/timeline/"+frame.name,frame)
        for name in ("log","detector","maintenance"):
            file=key+"."+name+".js"
            bundle.put("data/films/"+file,pack_record((assets/file).read_bytes()))
        bundle.put("movies/"+key+"/sync.mp4",synced/"sync.mp4")
        bundle.put("movies/"+key+"/maintenance.csv",original/"maintenance.csv")
        row["playbackWidth"]=meta["width"]//2
        raw=(assets/(key+".log.js")).read_bytes()
        info=json.loads(TABLE.fullmatch(raw.strip()).group(3))
        for code,name in dict(neural=info.get("version","native"),unconstrained="raw",
                              projected="estimated_camera",review="screening").items():
            if code in also:
                bundle.put("movies/"+key+"/"+name+".mp4",original/(name+".mp4"))
                links[key].append(code)
    bundle.put("data/films/index.js",script("filmIndex",index))


def entries(out):
    """Treat a linked checkout's Git metadata as local, never as web content."""
    for top in out.iterdir():
        if top.name==".git" and not top.is_symlink():
            if top.is_file() and top.read_bytes().startswith(b"gitdir: "):
                continue
            if top.is_dir() and (top/"HEAD").is_file():
                continue
        if top.is_symlink():
            raise ValueError("Unexpected link "+str(top))
        for f in ([top] if top.is_file() else top.rglob("*")):
            if f.is_symlink():
                raise ValueError("Unexpected link "+str(f))
            if f.is_file():
                yield f.relative_to(out).as_posix()


def verify(out,cache):
    meta=json.loads((cache/"site-manifest.json").read_text(encoding="utf8"))
    files=meta["files"]
    actual=set(entries(out))
    if actual!=set(files):
        raise ValueError("Missing or extra assets "+str(sorted(actual^set(files))[:6]))
    total=0
    for name,expected in files.items():
        f=(out/name).resolve()
        if (not f.is_relative_to(out.resolve()) or f.stat().st_size!=expected["bytes"] or
                checksum(f)!=expected["sha256"]):
            raise ValueError("Stale asset "+name)
        total+=expected["bytes"]
    if total!=meta["bytes"] or total>=MAX_PAGES:
        raise ValueError("Unexpected site size")
    validate_links(out,files)
    print("Verified",len(files),"files and",total,"bytes")


def build(a):
    if a.verify:
        verify(a.out,a.cache)
        return
    viewer=a.viewer.resolve()
    if a.out.resolve().is_relative_to(viewer):
        raise ValueError("Use a separate build directory")
    site=Bundle(a.out)
    if a.refresh:
        site.reuse_media(a.cache)
    for f in viewer.iterdir():
        if f.is_file() and f.suffix in (".html",".css",".js",".svg",".ico"):
            if f.suffix==".html":
                html=f.read_text(encoding="utf8")
                html=html.replace("../results/lorenz96_per_path.csv","data/lorenz/per_path.csv")
                html=html.replace("../output/pdf/","paper/").replace("../docs/","paper/")
                html=html.replace("../formal/","paper/formal/")
                site.put(f.name,html.encode("utf8"))
            else:
                site.put(f.name,f)
    for file in (viewer/"data").iterdir():
        if file.suffix in (".js",".csv",".json"):
            site.put("data/"+file.name,file)
    for source in (() if a.refresh else (viewer/"data/retention").glob("*")):
        if source.suffix not in (".js",".csv"):
            continue
        target="data/retention/"+source.name
        if source.suffix==".csv" or source.name=="manifest.js":
            site.put(target,source)
        else:
            site.put(target,pack_record(source.read_bytes()))
    for folder in ("controllers","geometry"):
        for f in (viewer/"data"/folder).rglob("*"):
            added=f.name in ("zones.json","centres.json","persistence.json","margins.json","coded.json","motion_certificate.json","LST_proofs.zip")
            if f.is_file() and (added or f.suffix in (".js",".csv",".png",".webp",".jpg",".mp4",".svg")):
                site.put(f.relative_to(viewer),f)
    for p in a.paper:
        site.put("paper/"+p.name,p)
    source=viewer.parent/"formal"
    if (viewer/"proofs.html").is_file():
        proofs=[*source.glob("*.lean"),*source.glob("*.checks.json")]
        proofs.extend(source/name for name in ("README.md","Results.md","lean-toolchain","verify.py"))
        for f in proofs:
            site.put("paper/formal/"+f.name,f)
    if not a.refresh:
        lorenz(site,a.cache,viewer,a.binary)
        films(site,a.cache,viewer,a.movies,a.include,a.gallery_web)
    site.finish(a.cache)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--refresh",action="store_true",
                      help="Update the UI, proof files and paper using the previous media export")
    mode.add_argument("--verify",action="store_true",help="Rehash an existing export and validate links")
    p.add_argument("--viewer",type=Path,default=Path("viewer"))
    p.add_argument("--movies",type=Path,default=Path("movies"))
    p.add_argument("--cache",type=Path,default=Path("experiments/packed"))
    p.add_argument("--out",type=Path,default=Path("output/site"))
    p.add_argument("--include",nargs="*",default=[],choices=["neural","unconstrained","review","projected"])
    p.add_argument("--paper",nargs="*",type=Path,default=[])
    p.add_argument("--binary",action="store_true",help="Use binary Lorenz files for HTTP serving")
    p.add_argument("--gallery-web",choices=("masters","available","all"),default="masters",
                   nargs="?",const="all",help="Use the verified web copies at full camera resolution")
    build(p.parse_args())
