"""Render a local proofreading copy and matching Pages article from measured data."""
import argparse
import html
import json
from pathlib import Path
import re

from build_references import compact,documents
from journal import render_pdf,SOURCE,REPOSITORY,FLIGHT_LAB
from journal_figures import render as render_figures
from paper_content import DATE,FILE,LEGACY,ROOT,SHORT,TITLE,Measurements,base_article

PATCH_EXPLORER="""<div id="patchLab" role="region" aria-label="Interactive vision transformer" hidden>
  <div class="vlHead"><div><div class="overline">Interactive figure · First light</div><h3>Follow one patch through the ViT</h3></div><button id="patchReset" type="button">Reset</button></div>
  <div class="vlNote">Choose a patch in the exposure. Each attention head combines values from 32 patches and four learned registers.</div>
  <div class="vlSensor">
    <div><div class="vlTitle"><strong>Camera input</strong><span>t = 32</span></div>
      <div class="vlGrid"><canvas id="rawGrid" width="64" height="32" aria-hidden="true"></canvas><div id="vlPatches" role="group" aria-label="Patch to follow. Use the arrow keys to move."></div></div>
    </div>
    <div><div class="vlTitle"><strong id="patchId">Patch</strong></div><canvas id="patchZoom" width="8" height="8" aria-label="Selected eight by eight patch"></canvas></div>
    <div><div class="vlTitle"><strong>Forecast</strong><span>t = 33</span></div><canvas id="rawPrediction" width="64" height="32" aria-label="The actual 64 by 32 next-image prediction"></canvas></div>
  </div>
  <div class="vlFoot"><span>Native resolution · 64 × 32 pixels</span>
    <a href="index.html?flight=hero&amp;frame=33&amp;view=wipe&amp;a=input&amp;b=native&amp;split=500#console">Compare in the film viewer ↗</a></div>
  <div class="vlConfig"><span>Vision block</span><div id="vlBlocks" role="group" aria-label="Spatial transformer block"></div></div>
  <div class="vlHeads" id="vlHeads"></div>
  <div class="vlFoot"><span id="vlKey"><i></i> Attention weight</span><span>Bottom row · 4 registers</span></div>
  <div id="vlRead" aria-live="polite"></div>
  <div class="vlDivider"></div>
  <label class="vlCoord">Patch channel <output id="vlCh" for="vlChannel">1</output>
    <input id="vlChannel" type="range" min="1" max="48" value="1" step="1">
  </label>
  <div id="vlStripe"></div>
  <div class="vlFoot"><span><i class="vlSigned"></i> −&thinsp; Activation &thinsp;+</span><span>One scale across these rows</span></div>
  <div class="vlNote" id="vlSum"></div>
  <div class="vlDivider"></div>
  <div class="vlTitle"><strong>After block 6</strong><span>8 features per patch</span></div>
  <div class="vlFeatures" id="vlReduced"></div>
  <details id="vlDelay"><summary>How the 96-channel state changes</summary>
    <div class="vlNote">After block 6, each patch supplies eight numbers. The model projects all 256 numbers to 96 channels and adds the sensor encoding. The gate combines this observation with the preceding top-layer output.</div>
    <label class="vlCoord">State channel <output id="vlSelect" for="vlState">96</output>
      <input id="vlState" type="range" min="1" max="96" value="96" step="1">
    </label>
    <div id="vlTemporal"></div>
    <div class="vlNote" id="vlExplain"></div>
    <div class="vlDivider"></div>
    <div class="vlTitle"><strong>Temporal attention</strong><span>Share of each head’s weight</span></div>
    <div class="vlTime" id="vlTime"></div>
  </details>
  <div class="vlNote vlSource">Changing a patch selects a different saved query from the same exposure. The forecast and the temporal state use all 32 patches. The values come from a trace of the trained checkpoint, checked against the original film output.</div>
  <div class="vlFoot"><span>Full model · Seed 101 · Stored activations</span><a href="data/geometry/lst_trace.js" download>Download values ↓</a></div>
</div>"""

NUMBER={"vision":1,"state":2,"memory":3}
PDFDIR=ROOT/"output/pdf"
SITE=ROOT/"viewer"
DOC=ROOT/"docs"


def atomic(path,text):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+".building")
    temp.write_text(text,encoding="utf8",newline="\n")
    temp.replace(path)


def markdown(pages,refs):
    lines=[f"# {TITLE}","",f"*Preprint · {DATE}*","",
           f"**[GitHub repository]({REPOSITORY})** · **[Flight Lab]({FLIGHT_LAB})**","",
           "## Abstract",""]
    for p in pages:
        if p.slug!="abstract":
            heading=p.title if p.slug=="availability" else p.label.split()[0]+". "+p.title
            lines.extend(["## "+heading,""])
        for kind,*values in p.content:
            if kind=="text":
                lines.extend([values[0],""])
            elif kind=="statement":
                lines.extend(["**"+values[0]+"** "+values[1],""])
            elif kind=="heading":
                lines.extend(["### "+values[0],""])
            elif kind=="aside":
                lines.extend(["> **"+values[0]+"**"," >","> "+values[1],""])
            elif kind=="formula":
                lines.extend(["    "+values[0],""])
            elif kind=="plot":
                key,caption,alt=values
                lines.extend([f"![{alt}](../viewer/data/geometry/lst_{key}.svg)","",
                              f"*Figure {NUMBER[key]}. {caption}*",""])
            elif kind=="pictures":
                items,desc=values
                for title,src,href in items:
                    lines.extend([f"[![{title}](../viewer/{src})](../viewer/{href})",""])
                lines.extend(["*"+desc+"*",""])
            elif kind=="table":
                head,body,widths,desc=values
                for r in [head,["---"]+["---:"]*(len(head)-1),*body]:
                    lines.append("| "+" | ".join(str(s) for s in r)+" |")
                lines.extend(["","*"+desc+"*",""])
        if p.link:
            url=p.link[1]
            if url.startswith("#"):
                url="paper.html"+url
            lines.extend([f"[{p.link[0]}](../viewer/{url})",""])
    lines.extend(["## References","","Working bibliography assembled with AI assistance for proofreading. Human verification is pending.",""])
    for i,row in enumerate(refs,1):
        lines.extend([f"[{i}] {compact(row)}",""])
    return "\n".join(lines)


def cited(text):
    def render(m):
        return "["+", ".join('<a class="cite" href="#ref-'+n+'">'+n+"</a>" for n in m[1].split(", "))+"]"
    return re.sub(r"\[(\d+(?:, \d+)*)\]",render,html.escape(text))


def article(pages,refs):
    studio=(SITE/"index.html").read_text(encoding="utf8")
    ribbon="<header>"+studio.split("<header>",1)[1].split("</header>",1)[0]+"</header>"
    ribbon=ribbon.replace(' aria-current="page"','').replace('href="paper.html"','aria-current="page" href="paper.html"')
    esc=html.escape
    out=[f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark"><title>{esc(SHORT)} · LST Flight Lab</title>
<meta name="description" content="Read the Liquid State Transformer preprint on recurrent memory, calibration and feedback control.">
<link rel="stylesheet" href="studio.css"><link rel="stylesheet" href="paper.css"><link rel="stylesheet" href="vision.css">
</head><body id="top"><div class="shell">
{ribbon}
<div class="readingProgress" aria-hidden="true"><div id="reading"></div></div>
<main>
<div class="paperCover">
 <div class="paperHeading">
  <div class="overline">Preprint &nbsp; / &nbsp; {DATE}</div>
  <h1>{esc(SHORT)}</h1>
  <div class="coverActions"><a class="primary" id="paperPdf" href="../output/pdf/{FILE}.pdf">Preprint PDF ↗</a>
    <a class="textlink" href="proofs.html">Proofs and assumptions →</a>
    <a class="textlink" href="#abstract">Read online ↓</a></div>
  <p class="dim"><a href="{REPOSITORY}">GitHub repository ↗</a> &nbsp;·&nbsp; <a href="{FLIGHT_LAB}">Interactive Flight Lab ↗</a></p>
 </div>
 <a class="paperStill" href="#patchLab" aria-label="Inspect patch activations and attention heads">
  <img class="modelDiagram" src="data/geometry/lst_vision.svg" alt="An image divided into 32 patches, six transformer blocks and three spatial attention maps">
  <span><b>Inside the vision transformer</b><span>Follow one patch →</span></span>
 </a>
</div>
<div class="paperLayout">
<aside><nav class="contents" aria-label="Contents">
<div class="overline">In this paper</div>"""]
    for i,p in enumerate(pages):
        prefix="" if i==0 else (p.label.split()[-1] if p.label.startswith("Appendix") else p.label.split()[0])
        label="Abstract" if i==0 else p.title if p.label.startswith("Appendix") else p.label.split("   ")[-1]
        out.append(f'<a href="#{p.slug}"><span>{prefix}</span>{esc(label)}</a>')
    out.append('<a href="#references"><span></span>References</a></nav></aside><article class="paperBody">')
    for p in pages:
        out.append(f'<section class="paperSection" id="{p.slug}">')
        if p.slug=="results":
            out.append('<span id="experiments"></span>')
        if p.slug=="abstract":
            out.append('<h2>Abstract</h2>')
        else:
            out.append(f'<div class="overline">{esc(p.label)}</div><h2>{esc(p.title)}</h2>')
        for kind,*values in p.content:
            if kind=="text":
                out.append(f"<p>{cited(values[0])}</p>")
            elif kind=="statement":
                out.append(f"<p><strong>{esc(values[0])}</strong> {cited(values[1])}</p>")
            elif kind=="heading":
                if values[0]!="Abstract":
                    out.append(f"<h3>{cited(values[0])}</h3>")
            elif kind=="formula":
                out.append(f'<div class="formula">{esc(values[0])}</div>')
            elif kind=="plot":
                key,caption,alt=values
                out.append(f'<figure><img class="articleFigure" src="data/geometry/lst_{key}.svg" alt="{esc(alt)}"><figcaption>Figure {NUMBER[key]}. {cited(caption)}</figcaption></figure>')
                if key=="vision":
                    out.append(PATCH_EXPLORER)
            elif kind=="aside":
                out.append(f'<div class="callout"><b>{esc(values[0])}</b><p>{cited(values[1])}</p></div>')
            elif kind=="pictures":
                items,desc=values
                out.append('<figure><div class="plates">')
                for title,src,href in items:
                    out.append(f'<a href="{esc(href)}"><img loading="lazy" width="880" height="440" src="{src}" alt="{esc(title)}"><span>{esc(title)} ↗</span></a>')
                out.append(f'</div><figcaption>{cited(desc)}</figcaption></figure>')
            elif kind=="table":
                head,body,_,desc=values
                title=desc.split(".")[0]
                out.append(f'<figure class="paperTable"><div class="scroll" tabindex="0" role="region" aria-label="{esc(title)}"><table><thead><tr>')
                out.extend('<th scope="col">'+esc(s)+'</th>' for s in head)
                out.append('</tr></thead><tbody>')
                for r in body:
                    out.append('<tr><th scope="row">'+esc(r[0])+'</th>')
                    out.extend('<td>'+esc(s)+'</td>' for s in r[1:])
                    out.append('</tr>')
                out.append(f'</tbody></table></div><figcaption>{cited(desc)}</figcaption></figure>')
            else:
                raise ValueError(kind)
        if p.slug=="availability":
            out.append('<div class="referencesActions proofLinks"><a href="proofs.html#clocked">Explore the 96 channels →</a><a href="proofs.html">Read the proofs →</a><a href="controllers.html#zones">Check all 50 metrics →</a></div>')
        if p.link:
            name,url=p.link
            out.append(f'<a class="textlink articleLink" href="{esc(url)}">{esc(name)} →</a>')
        out.append('</section>')
    out.append("""<section class="paperSection" id="references">
<div class="overline">Source record</div><h2>References</h2>
<p>The working list was assembled with AI assistance for proofreading. The numbered entries link to source records. The verification notes describe the claim checked and the limitations of each source.</p>
<div class="referencesActions">
<a download href="../docs/references.md">List ↓</a>
<a download href="../docs/references.bib">BibTeX ↓</a>
<a download href="../docs/source-checks.md">Source checks ↓</a></div>
<ol class="sources">""")
    for i,r in enumerate(refs,1):
        out.append(f'<li id="ref-{i}"><span>[{i}]</span><div>{compact(r,"html")}</div></li>')
    out.append("""</ol></section></article></div></main>
<footer><span>LST Flight Lab &nbsp; / &nbsp; Preprint</span><a href="#top">Back to top ↑</a></footer></div>
<script src="data/geometry/lst_trace.js"></script><script src="vision.js"></script>
<script src="paper.js"></script>
</body></html>""")
    return "\n".join(out)+"\n"


def sources_used(pages,n):
    found=set()
    for page in pages:
        for item in page.content:
            content=item[-1] if item[0] in ("pictures","table") else " ".join(item[1:])
            for code in re.findall(r"\[(\d+(?:, \d+)*)\]",content):
                found.update(map(int,code.split(", ")))
    if found!=set(range(1,n+1)):
        raise ValueError("Check reference coverage "+str(sorted(found)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf",type=Path,default=PDFDIR/(FILE+".pdf"))
    p.add_argument("--no-pdf",action="store_true",help="Update the online and Markdown versions only")
    args=p.parse_args()
    draft=Measurements()
    pages=base_article(draft)
    sources_used(pages,len(draft.references))
    SOURCE.mkdir(parents=True,exist_ok=True)
    render_figures(draft,SOURCE)
    draft.digest("viewer/data/geometry/lst_trace.js")
    for key in NUMBER:
        draft.digest(f"viewer/data/geometry/lst_{key}.svg")
    for p in pages:
        for item in p.content:
            if item[0]=="pictures":
                for _,src,_ in item[1]:
                    draft.digest("viewer/"+src)
    web=article(pages,draft.references)
    proof=markdown(pages,draft.references)
    layout=None
    if not args.no_pdf:
        layout=render_pdf(draft,pages,args.pdf)
        print(args.pdf,len(layout),"pages",flush=True)
        if args.pdf==PDFDIR/(FILE+".pdf"):
            legacy=PDFDIR/(LEGACY+".pdf")
            if legacy.is_file():
                copy=legacy.with_suffix(".pdf.pending")
                copy.write_bytes(args.pdf.read_bytes())
                copy.replace(legacy)
    for name,body in documents(draft.references).items():
        atomic(DOC/name,body)
    atomic(SITE/"paper.html",web)
    atomic(DOC/"probe.md",proof)
    out=dict(sources=draft.used,layout=layout,conditions=draft.completed,
             references=len(draft.references),controlled=[r["trial"] for r in draft.confirmations])
    atomic(ROOT/"results/paper.json",json.dumps(out,indent=2)+"\n")
    print(len(draft.completed),"conditions,",len(draft.references),"references",flush=True)


if __name__=="__main__":
    main()
