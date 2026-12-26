"""Serve a Pages export under a project URL and test real HTTP byte ranges."""
import argparse
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import mimetypes
from pathlib import Path
import re
import threading
from urllib.error import HTTPError
from urllib.parse import unquote,urlsplit
from urllib.request import Request,urlopen

PREFIX="/flight-lab/"


def interval(header,size):
    """Parse the single ranges used by the movie player. Endpoints are inclusive."""
    match=re.fullmatch(r"bytes=(\d*)-(\d*)",header.strip())
    if not match or not any(match.groups()) or size<1:
        raise ValueError("Invalid range")
    a,b=match.groups()
    if not a:
        start,stop=max(0,size-int(b)),size-1
    else:
        start,stop=int(a),min(int(b),size-1) if b else size-1
    if not 0<=start<=stop<size:
        raise ValueError("Unreachable range")
    return start,stop


class Project(BaseHTTPRequestHandler):
    def __init__(self,*args,root,**kwargs):
        self.root=root
        super().__init__(*args,**kwargs)

    def log_message(self,*args):
        pass

    def do_HEAD(self):
        self.send(False)

    def do_GET(self):
        try:
            self.send(True)
        except (BrokenPipeError,ConnectionAbortedError,ConnectionResetError):
            # A scrub can cancel a prior range request.
            pass

    def send(self,body):
        request=unquote(urlsplit(self.path).path)
        if request=="/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if not request.startswith(PREFIX):
            self.send_error(404)
            return
        rel=request[len(PREFIX):] or "index.html"
        if any(bad in rel for bad in ("\\","\x00",":","..")) or rel.startswith("/"):
            self.send_error(404)
            return
        path=(self.root/rel).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            self.send_error(404)
            return
        size=path.stat().st_size
        header=self.headers.get("Range")
        try:
            start,stop=interval(header,size) if header else (0,size-1)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range",f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(206 if header else 200)
        if header:
            self.send_header("Content-Range",f"bytes {start}-{stop}/{size}")
        self.send_header("Accept-Ranges","bytes")
        self.send_header("Content-Length",str(stop-start+1))
        mime={".js":"text/javascript",".webp":"image/webp",".mp4":"video/mp4",
              ".html":"text/html; charset=utf-8",".css":"text/css",
              ".bin":"application/octet-stream"}.get(path.suffix)
        self.send_header("Content-Type",mime or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.end_headers()
        if body:
            with path.open("rb") as f:
                f.seek(start)
                remaining=stop-start+1
                while remaining:
                    block=f.read(min(remaining,128*1024))
                    if not block:
                        raise IOError("Short read in exported file")
                    self.wfile.write(block)
                    remaining-=len(block)


@contextmanager
def local_url(root):
    with ThreadingHTTPServer(("127.0.0.1",0),partial(Project,root=root.resolve())) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{PREFIX}"
        finally:
            server.shutdown()
            thread.join()


def check_delivery(root,url):
    with urlopen(url,timeout=30) as page:
        assert page.status==200 and page.read()==(root/"index.html").read_bytes()
    for path in sorted((root/"movies").rglob("*.mp4")):
        address=url+path.relative_to(root).as_posix()
        n=path.stat().st_size
        with urlopen(Request(address,method="HEAD"),timeout=30) as info:
            assert int(info.headers["Content-Length"])==n
            assert info.headers["Content-Type"]=="video/mp4"
        for header in ("bytes=0-63","bytes=-1024",f"bytes={n//3}-{n//3+2047}"):
            low,high=interval(header,n)
            with urlopen(Request(address,headers={"Range":header}),timeout=30) as data:
                assert data.status==206
                assert data.headers["Content-Range"]==f"bytes {low}-{high}/{n}"
                with path.open("rb") as local:
                    local.seek(low)
                    assert data.read()==local.read(high-low+1)
    for route in ("../index.html","%2e%2e/index.html","/index.html"):
        try:
            urlopen(url+route,timeout=30)
        except HTTPError as error:
            assert error.code==404
        else:
            raise AssertionError("Unexpected route outside project")
    print("Project root, links and movie ranges OK",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("output/site"))
    parser.add_argument("--pages",nargs="*",default=["index","study","controllers","criticality","lorenz","paper","proofs"])
    parser.add_argument("--serve",action="store_true",help="Keep the local preview open until stopped")
    parser.add_argument("--curves",action="store_true",help="Check all Lorenz paths in the browser")
    a=parser.parse_args()
    with local_url(a.root) as url:
        check_delivery(a.root,url)
        print("Local preview",url,flush=True)
        if a.pages:
            from check_viewer import check_all
            check_all(a.pages,base=url,all_curves=a.curves)
        if a.serve:
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass


if __name__=="__main__":
    main()
