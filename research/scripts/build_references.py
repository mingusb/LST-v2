"""Render the proof copy's numbered reference list and source-check sheet.

The human-readable list, BibTeX file and PDF all use the same records.
The separate validation command checks external records without uploading
the manuscript, author details, results or local files.
"""

from pathlib import Path
import argparse
import html
import json
import re

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/"docs"
SOURCE=DOC/"sources.json"
CHECKED="26 December 2026"


def read_sources():
    rows=json.loads(SOURCE.read_text(encoding="utf8"))
    for k in ("key","title","url"):
        assert len({v[k] for v in rows})==len(rows),f"Duplicate {k}"
    for v in rows:
        assert v["url"].startswith("https://")
        assert v["claim"] and v["locator"] and v["caution"]
        if v["type"]=="preprint":
            assert re.fullmatch(r"\d{4}\.\d{4,5}v\d+",v["id"])
            assert v["url"].endswith(v["id"])
        if v["type"]=="journal":
            assert v["volume"] and v["pages"] and v["id"].startswith("10.")
    return rows


def split_author(s):
    if s.endswith("von Tunzelmann"):
        return "von Tunzelmann","Eugénie"
    *first,last=s.split()
    return last," ".join(first)


def initials(given):
    return " ".join("-".join(q[0].upper() for q in p.split("-") if q) for p in given.split())


def authors(row):
    a=[(family+" "+initials(first)).strip() for family,first in map(split_author,row["authors"])]
    return (", ".join(a[:-1])+" and "+a[-1]) if len(a)>1 else a[0]


def primary(row):
    return "https://doi.org/"+row["id"] if row["type"]=="journal" else row["url"]


def compact(row,mode="md"):
    def italics(s):
        return f"*{s}*" if mode=="md" else f"<i>{html.escape(s)}</i>"
    def bold(s):
        return f"**{s}**" if mode=="md" else f"<b>{html.escape(s)}</b>"
    def link(t,u):
        return f"[{t}]({u})" if mode=="md" else f'<a href="{html.escape(u)}">{html.escape(t)}</a>'
    title=row["title"]
    if mode!="md":
        title=html.escape(title)
    if row["type"]=="preprint":
        publication=link("arXiv:"+row["id"],row["url"])
    else:
        publication=italics(row["venue"])
        if row["volume"]:
            publication+=" "+bold(row["volume"])
        if row.get("issue"):
            publication+=" ("+row["issue"]+")"
        if row["pages"]:
            publication+=" "+row["pages"]
        if row["type"]=="journal":
            publication+=" ("+link("doi:"+row["id"],primary(row))+")"
        else:
            publication+=" · "+link("source",row["url"])
    return f'{authors(row)} {row["year"]} {title} {publication}'


def bib(row):
    t=row["type"]
    typ={"conference":"inproceedings","journal":"article","manuscript":"unpublished"}.get(t,"misc")
    fields={"author":" and ".join(f"{f}, {g}" if g else "{"+f+"}"
                for f,g in map(split_author,row["authors"])),"title":"{"+row["title"]+"}"}
    if row["year"].isdigit():
        fields["year"]=row["year"]
    if t=="journal":
        fields["journal"]=row["venue"]
        fields["doi"]=row["id"]
        if row.get("issue"):
            fields["number"]=row["issue"]
    elif t=="preprint":
        fields["archivePrefix"]="arXiv"
        fields["eprint"]=row["id"]
    elif t=="conference":
        fields["booktitle"]=row["venue"]
    elif t=="manuscript":
        fields["note"]="Undated manuscript. "+row["venue"]+". Accessed "+CHECKED
    else:
        fields["howpublished"]=row["venue"]
        fields["note"]="Accessed "+CHECKED
    for k in ("volume","pages"):
        if row[k]:
            fields[k]=row[k].replace("–","--")
    fields["url"]=row["url"]
    return ("@"+typ+"{"+row["key"]+",\n"+",\n".join("  "+k+" = {"+v+"}" for k,v in fields.items())+"\n}")


def documents(rows):
    numbered=["# References for The Liquid State Transformer","",
        "For the preprint *The Liquid State Transformer*. Numbered in order of citation. Records checked on "+CHECKED+".",
        "","[Claim and source checks](source-checks.md) · [BibTeX](references.bib) · [Publication notes](publication.md)",""]
    checks=["# Source checks for the proofreader","",
        "Each entry identifies the source of one idea or input. The performance numbers in this study come from the local runs. A citation to the method does not establish our results.","",
        "The checks below were prepared with AI assistance on "+CHECKED+". Independent human review is pending. The linked papers and records allow the reader to check each attribution. The manuscript draft uses the same numbering as the [reference list](references.md).",""]
    for i,row in enumerate(rows,1):
        numbered.extend([f"[{i}] "+compact(row),""])
        checks.extend([f'## [{i}] {row["title"]}',"",
                       f'**Source**  [{authors(row)} ({row["year"]})]({row["url"]})'])
        if row["type"]=="journal":
            checks[-1]+=f' · [Version of record]({primary(row)})'
        checks.extend(["",f'**Where to check**  {row["locator"]}',"",
                       row["claim"]+" "+row["caution"],""])
    return {"references.md":"\n".join(numbered),"source-checks.md":"\n".join(checks),
            "references.bib":"\n\n".join(map(bib,rows))+"\n"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    from paper_content import CITATIONS
    sources={r["key"]:r for r in read_sources()}
    rows=[sources[key] for key in CITATIONS]
    for name,body in documents(rows).items():
        if args.check:
            if (DOC/name).read_text(encoding="utf8")!=body:
                raise ValueError(f"Reference file is stale: {name}")
        else:
            (DOC/name).write_text(body,encoding="utf8",newline="\n")
    print(f"{len(rows)} distinct references, {sum(r['type']=='journal' for r in rows)} journal articles")
