"""Check white-paper metadata against primary records and the local evidence.

Crossref checks apply to the journal entries. The remaining entries are
checked against arXiv or the original host. Online mode contacts these
public sources using their public identifiers only. Paths in tmp hold
working copies and are excluded from distribution.
"""

import argparse
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
import unicodedata
import urllib.request

from build_references import read_sources,split_author,ROOT,SOURCE,documents

CACHE=ROOT/"tmp/pdfs/evidence"
OUTPUT=ROOT/"results/references.json"


def normalize(s):
    s=re.sub(r"<[^>]*>"," ",html.unescape(s))
    return re.sub(r"[^a-z0-9]","",unicodedata.normalize("NFKD",s.casefold().replace("Ł","L").replace("ł","l")))


def check(test,detail):
    if not test:
        raise ValueError(detail)


class Meta(HTMLParser):
    def __init__(self,doc):
        super().__init__()
        self.tags={}
        self.feed(doc)

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=="meta" and "content" in a:
            k=a.get("name",a.get("property","")).lower()
            self.tags.setdefault(k,[]).append(a["content"])


def read(url,path,online):
    if not path.exists() and online:
        req=urllib.request.Request(url,headers={"User-Agent":"local-scholarly-verification/1.0"})
        with urllib.request.urlopen(req,timeout=25) as incoming:
            buf=incoming.read()
            check(len(buf)>50,"short response")
        path.write_bytes(buf)
    return path.read_bytes()


def crossref(row,online):
    code=row["key"]
    cache=CACHE/(code+".json")
    if not cache.exists() and online:
        url="https://api.crossref.org/works/"+row["id"]
        c=json.loads(read(url,CACHE/(code+".crossref"),online))["message"]
        cache.write_text(json.dumps({k:c.get(k) for k in ("DOI","author","container-title","title",
            "issued","published","published-print","volume","issue","page","article-number")},indent=2),encoding="utf8")
        time.sleep(.55)
    doc=json.loads(cache.read_text(encoding="utf8"))
    check(row["id"].lower()==doc["DOI"].lower(),"DOI")
    check(normalize(row["title"])==normalize(doc["title"][0]),"article title")
    listing=doc["author"]
    check(len(listing)==len(row["authors"]),"author count")
    for a,name in zip(listing,row["authors"]):
        family,given=split_author(name)
        full=normalize(a.get("given","")+" "+a["family"])
        # Some records attach the family-name particle to the given name.
        check(full.endswith(normalize(family)),"family name "+name)
        if a.get("given"):
            check(normalize(a["given"])[0]==normalize(given)[0],"initial "+name)
    year=doc.get("published-print") or doc["published"]
    check(str(year["date-parts"][0][0])==row["year"],"issue year")
    check(str(doc["volume"])==row["volume"],"volume")
    if row.get("issue"):
        check(str(doc["issue"]).zfill(2)==row["issue"],"issue")
    pages=doc.get("page") or doc.get("article-number")
    if pages and "-" in pages:
        first,last=pages.split("-",1)
        if first==last:
            pages=first
    check(pages==row["pages"].replace("–","-"),"pages or e-locator")
    return "Crossref DOI, title, author count and sequence, issue year, volume and locator"


def online_record(row,online):
    k=row["key"]
    t=row["type"]
    if t=="journal":
        result=crossref(row,online)
        if k=="edge":
            from pypdf import PdfReader
            import io
            body=read(row["url"],CACHE/"edge.pdf",online)
            pages=PdfReader(io.BytesIO(body)).pages
            section=normalize(" ".join(p.extract_text() for p in pages[3:5]))
            check(all(s in section for s in ("326","327","edgeofchaos","lyapunovexponents","smallinputdifferences")),
                  "Legenstein and Maass section 3")
            result+=" and perturbation test on pp. 326 and 327"
        if k=="maass":
            from pypdf import PdfReader
            import io
            body=read(row["url"],CACHE/"maass.pdf",online)
            pages=PdfReader(io.BytesIO(body)).pages
            first=pages[16].extract_text()
            second=pages[18].extract_text()
            check("2547" in first and "2549" in second and "extrageneral-" in first and
                  "ization in neural microcircuits" in second,"Maass terminology and page numbers")
            result+=" and definition in section 8 on pp. 2547 and 2549"
        return result
    if k=="mingus":
        body=read(row["url"],CACHE/"liquid.pdf",online)
        from pypdf import PdfReader
        import io
        first=PdfReader(io.BytesIO(body)).pages[0].extract_text()
        for part in (row["title"],row["authors"][0],"Undated manuscript"):
            check(normalize(part) in normalize(first),"cover mismatch "+part)
        return "Manuscript cover, title, author and undated status"
    if k=="blackhole":
        sha=row["url"].split("/")[-1]
        link=f"https://raw.githubusercontent.com/damiavicensramis/blackhole/{sha}/bhsim/kerr.py"
        raw=read(link,CACHE/"upstream-kerr.txt",online)
        existing=(ROOT/"src/lrt/_vendor/bhsim/kerr.py").read_bytes()
        check(raw.replace(b"\r\n",b"\n")==existing.replace(b"\r\n",b"\n"),"vendor mismatch")
        check(sha in row["venue"],"revision")
        return "Pinned GitHub file compared with bundled source"
    address=row["url"]
    if t=="preprint" or k=="vit":
        cache=CACHE/(k+".arxiv")
        if online and not cache.exists():
            time.sleep(3.1)
        try:
            body=read(address,cache,online)
        except Exception:
            body=read(re.sub(r"v\d+$","",address),cache,online)
        doc=body.decode("utf8")
        tags=Meta(doc).tags
        check(normalize(tags["citation_title"][0])==normalize(row["title"]),"arXiv title")
        check(address.split("/")[-1] in doc,"version")
        a=tags["citation_author"]
        check(len(a)==len(row["authors"]),"author count")
        for name,v in zip(row["authors"],a):
            family,given=split_author(name)
            check(normalize(family) in normalize(v),"author "+name)
        if k!="vit":
            check(row["year"]==("20"+row["id"][:2]),"preprint year")
        return "arXiv metadata, version and author order"
    body=read(address,CACHE/(k+".html"),online).decode("utf8",errors="replace")
    plain=normalize(body)
    check(normalize(row["title"]) in plain,"host title")
    for name in row["authors"]:
        check(normalize(split_author(name)[0]) in plain,"host author "+name)
    check(row["year"] in plain,"host year")
    return "Original host, title, year and author names"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--online",action="store_true")
    ap.add_argument("--allow-manual",action="store_true",
                    help="Allow individually documented primary-source checks if a host blocks retrieval")
    args=ap.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    rows=read_sources()
    items=[]
    for k,source in enumerate(rows,1):
        key=source["key"]
        out=dict(number=k,key=key)
        try:
            out["metadata"]=online_record(source,args.online)
            out["ok"]=True
        except Exception as exc:
            out.update(ok=False,reason=str(exc).splitlines()[0][:100])
        if source["evidence"]:
            path=(CACHE.parent/"2612.37755.pdf" if key=="yang"
                  else CACHE/(source["evidence"]+".pdf"))
            if path.exists():
                out["pdf_sha256"]=digest(path)
        items.append(out)
        print(k,key,out.get("metadata",out.get("reason")),flush=True)
    from paper_content import CITATIONS
    by_key={r["key"]:r for r in rows}
    for name,expected in documents([by_key[key] for key in CITATIONS]).items():
        check((ROOT/"docs"/name).read_text(encoding="utf8")==expected,f"Stale {name}")
    report=dict(database_sha256=digest(SOURCE),records=items,
                checked=sum(x["ok"] for x in items),total=len(items))
    if not all(r["ok"] for r in items):
        path=ROOT/"docs/reference-check-notes.json"
        if args.allow_manual and path.exists():
            notes=json.loads(path.read_text(encoding="utf8"))
            for r in items:
                if not r["ok"] and r["key"] in notes:
                    r["source_review"]=notes[r["key"]]
    OUTPUT.parent.mkdir(exist_ok=True,parents=True)
    OUTPUT.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["checked"],"machine checks of",len(items))
    if any(not r["ok"] and not r.get("source_review") for r in items):
        raise SystemExit(1)


if __name__=="__main__":
    main()
