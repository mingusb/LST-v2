"""Typeset the research manuscript from the same audited data as the reader.

Use IOP's original journal class, omitting production-only placeholders in
the proof. The printed article and its editable source contain no web code.
"""
from pathlib import Path
import hashlib
import io
import json
import re
import shutil
import subprocess
import zipfile

from build_references import authors,primary
from paper_content import ROOT,FILE,TITLE,DATE

REPOSITORY="https://github.com/mingusb/LST-v2"
FLIGHT_LAB="https://mingusb.github.io/LST-v2/"
CLASS="iopjournal.cls"
URL="https://publishingsupport.iopscience.iop.org/wp-content/uploads/2025/07/ioplatextemplate.zip"
ARCHIVE="796c337cc2099a86e736bf86b5d5b17f66f1b29441bb5dfc3272ff3819ce7114"
DIGEST="0fa5404542b8ba606b9c63a55cd818733cf259cb93ea34198a4bdd8d665f4b94"
SOURCE=ROOT/"output/manuscript"


def journal_class(out):
    source=ROOT/"tmp/pdfs/iop"/CLASS
    if (out/CLASS).exists():
        data=(out/CLASS).read_bytes()
    elif source.exists():
        data=source.read_bytes()
    else:
        from urllib.request import urlopen
        with urlopen(URL,timeout=60) as response:
            archive=response.read()
        if hashlib.sha256(archive).hexdigest()!=ARCHIVE:
            raise ValueError("IOP template archive differs from the checked version")
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            data=z.read(CLASS)
    if hashlib.sha256(data).hexdigest()!=DIGEST:
        raise ValueError("The original class file has changed")
    (out/CLASS).write_bytes(data)


def tex(text):
    """Escape prose only. Explicit maths and references are written separately."""
    a={"&":r"\&","%":r"\%","#":r"\#","_":r"\_","{":r"\{","}":r"\}","$":r"\$",
       "°":r"\ensuremath{^\circ}","−":r"\ensuremath{-}","×":r"\ensuremath{\times}",
       "Δ":r"\ensuremath{\Delta}","≤":r"\ensuremath{\leq}","³":r"\ensuremath{^3}",
       "ε":r"\ensuremath{\varepsilon}","₂":r"\ensuremath{{}_2}","₁":r"\ensuremath{{}_1}",
       "α":r"\ensuremath{\alpha}","β":r"\ensuremath{\beta}","π":r"\ensuremath{\pi}"}
    symbols={"qₜ":"q_t","Wₛ":"W_s","±":r"\pm","mₜ":"m_t","d₀":"d_0","dₖ":"d_k","xₜ":"x_t","Sₜ":"S_t","Jₜ":"J_t","bₜ":"b_t","hₜ₋₁":"h_{t-1}","hₜ":"h_t","αₜ":r"\alpha_t","βₜ":r"\beta_t",
             "b*":r"b^\ast","mᵢₜⱼ":"m_{itj}","sⱼ":"s_j","Dⱼ":"D_j","uₜ":"u_t",
             "A₁":"A_1","A₂":"A_2","φ":r"\phi","θ":r"\theta","λ":r"\lambda","⊙":r"\odot"}
    def escape(token):
        if token in symbols:
            return r"\("+symbols[token]+r"\)"
        return "".join(a.get(c,c) for c in token)
    text="".join(escape(t) for t in re.split("("+ "|".join(map(re.escape,sorted(symbols,key=len,reverse=True)))+")",str(text)))
    text=re.sub(r"(\d(?:\.\d+)?)e([+-]?[0-9]+)\b",lambda m:r"\("+m[1]+r"\times 10^{"+str(int(m[2]))+r"}\)",text)
    # Keep both dimensions and the multiplication sign on the same line.
    text=re.sub(r"(\d+) \\ensuremath\{\\times\} (\d+)",lambda m:r"\mbox{\("+m[1]+r"\times "+m[2]+r"\)}",text)
    return re.sub(r"\[(\d+(?:, \d+)*)\]",lambda m:r"\cite{"+",".join("s"+v for v in m[1].split(", "))+r"}",text)


def bibentry(i,r):
    result=r"\bibitem{s"+str(i)+"} "+tex(authors(r)+" "+str(r["year"])+" "+r["title"])
    def link(label):
        return r" \href{"+primary(r).replace("%",r"\%").replace("#",r"\#")+"}{"+tex(label)+"}"
    if r["type"]=="preprint":
        return result+link("arXiv:"+r["id"])
    result+=r" \emph{"+tex(r["venue"])+"}"
    if r["volume"]:
        result+=r" \textbf{"+tex(r["volume"])+"}"
    if r.get("issue"):
        result+=" ("+tex(r["issue"])+")"
    if r["pages"]:
        result+=" "+tex(r["pages"])
    if r["type"]=="journal":
        result+=link("doi:"+r["id"])
    else:
        result+=link("[record]")
    return result


PREAMBLE=r"""% Research article prepared for human review. LaTeX source generated from recorded results.
\documentclass[12pt]{iopjournal}
\usepackage{amsmath,amssymb,booktabs,array,placeins}
\usepackage[margin=26mm,bottom=25mm,top=24mm]{geometry}
\voffset=0pt
\pagestyle{plain}
\definecolor{resource}{HTML}{005578}
\newcommand{\projectlink}[2]{\href{https://#2}{\textcolor{resource}{\textsf{\textbf{#1}}\enspace\texttt{#2}}}}
\hypersetup{hidelinks,pdftitle={"""+TITLE+r"""},pdfauthor={},pdfsubject={Research manuscript. Proofreading copy.}}
\setlength{\parindent}{1.25em}
\setlength{\parskip}{2pt plus 0.4pt}
\setlength{\abovedisplayskip}{5pt plus 2pt}
\setlength{\belowdisplayskip}{5pt plus 2pt}
\setlength{\textfloatsep}{13pt plus 3pt minus 2pt}
\setlength{\intextsep}{13pt plus 3pt minus 2pt}
\setlength{\emergencystretch}{1.3em}
\renewcommand{\baselinestretch}{1.075}
\widowpenalty=10000
\clubpenalty=10000
\setcounter{topnumber}{3}
\setcounter{bottomnumber}{2}
\renewcommand{\topfraction}{.88}
\renewcommand{\bottomfraction}{.65}
\renewcommand{\textfraction}{.10}
\renewcommand{\floatpagefraction}{.68}
\makeatletter
\long\def\@makecaption#1#2{%
 \vskip 5pt
 {\small\raggedright\noindent\textbf{#1.} #2\par}\vskip 4pt}
\makeatother
\AtBeginDocument{\rightskip=0pt \leftskip=0pt \parfillskip=0pt plus 1fil}
\begin{document}
\noindent\textit{Preprint}\hfill """+DATE+r"""\par
\vspace{10pt}
\title{The Liquid State Transformer}
\vspace{5pt}
{\small\noindent
\projectlink{GitHub}{"""+REPOSITORY.removeprefix("https://")+r"""}\hfill
\projectlink{Flight Lab}{"""+FLIGHT_LAB.removeprefix("https://")+r"""}\par}
\vspace{-4pt}
\begin{abstract}
\normalsize\noindent
"""

def block(kind,page,idx=0):
    return [node for node in page.content if node[0]==kind][idx]


class Journal:
    def __init__(self,m,pages,out):
        self.m=m
        self.out=out
        self.pages={p.slug:p for p in pages}
        self.tables={}
        self.items=[PREAMBLE]
        self.files=[CLASS]
        self.captions=[]
        for p in pages:
            for kind,*v in p.content:
                if kind=="table":
                    n=re.match(r"Table (A?\d+)\. ",v[-1])[1]
                    self.tables[n]=v

    def add(self,s):
        self.items.append(s)

    def p(self,s):
        self.add(tex(s))

    def sec(self,s):
        self.add(r"\section{"+tex(s)+"}")

    def sub(self,s):
        self.add(r"\subsection{"+tex(s)+"}")

    def table(self,num,caption=None,head=None,rows=None):
        key=str(num)
        source,data,_,explain=self.tables[key]
        if rows is None:
            rows=data
        head=source if head is None else head
        desc=caption or re.sub(r"^Table A?\d+\. ","",explain)
        self.captions.append(("table",key))
        out=[r"\begin{table}[!htbp]",r"\centering",
             r"\caption{"+tex(desc)+r"}\label{tab:"+key+"}",
             r"\renewcommand{\arraystretch}{1.11}",
             r"\setlength{\tabcolsep}{3.6pt}",
             r"\fontsize{10.4}{12.4}\selectfont",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"+"r"*(len(head)-1)+r"@{}}",
             r"\toprule"," & ".join(r"\textbf{"+tex(v)+"}" for v in head)+r" \\",
             r"\midrule"]
        for r in rows:
            if len(r)!=len(head):
                raise ValueError("Mismatched table row")
            out.append(" & ".join(tex(s) for s in r)+r" \\")
        out.extend([r"\bottomrule",r"\end{tabular*}",r"\end{table}"])
        self.add("\n".join(out))

    def file(self,name):
        self.files.append(name)
        return self.out/name

    def figure(self,num,name,description,width=".99"):
        self.captions.append(("figure",num))
        self.add("\n".join([r"\begin{figure}[!htbp]",r"\centering",
              r"\includegraphics[width="+width+r"\linewidth]{"+name+"}",
              r"\caption{"+tex(description)+r"}\label{fig:"+str(num)+"}",
              r"\end{figure}"]))

    def finish(self):
        refs=self.m.references
        self.add(r"\FloatBarrier")
        self.add(r"\begin{thebibliography}{99}"+"\n"+r"\linespread{1.0}\small\setlength{\itemsep}{1.8pt}\setlength{\parsep}{0pt}")
        for n,r in enumerate(refs,1):
            self.add(bibentry(n,r))
        self.add(r"\end{thebibliography}"+"\n"+r"\end{document}")
        source="\n\n".join(self.items)+"\n"
        called=re.findall(r"\\cite\{([s0-9,]+)\}",source)
        used=list(dict.fromkeys(int(x[1:]) for row in called for x in row.split(",")))
        if used!=list(range(1,1+len(refs))):
            raise ValueError("First use of numbered references "+str(used))
        if re.search(r"&\s*(None|NaN)\s*(?:&|\\\\)",source):
            raise ValueError("Missing numeric table cell")
        path=self.file(FILE+".tex")
        path.write_text(source,encoding="utf8",newline="\n")
        return path


def render_pdf(m,pages,path):
    from pypdf import PdfReader
    from journal_text import write
    root=SOURCE
    root.mkdir(parents=True,exist_ok=True)
    journal_class(root)
    doc=Journal(m,pages,root)
    write(doc)
    source=doc.finish()
    binary=shutil.which("tectonic")
    if not binary:
        raise FileNotFoundError("Install Tectonic to compile the journal manuscript")
    process=subprocess.run([binary,"--untrusted","--keep-logs","--keep-intermediates",source.name],
                             cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log=process.stdout.decode("utf8",errors="replace")
    (root/"build.txt").write_text(log,encoding="utf8")
    print(log[-1500:],flush=True)
    process.check_returncode()
    proof=source.with_suffix(".pdf")
    data=proof.read_bytes()
    reader=PdfReader(io.BytesIO(data))
    urls={link.get_object().get("/A",{}).get("/URI") for link in reader.pages[0].get("/Annots",[])}
    if not {REPOSITORY,FLIGHT_LAB}.issubset(urls):
        raise ValueError("Both project links must be active on the first page")
    joined=" ".join(" ".join(page.extract_text().split()) for page in reader.pages)
    if "??" in joined or any(k not in joined for k in ("Introduction","The recurrent state","Results",
             "Discussion","The Liquid State Transformer","References","OpenAI Codex","proofreading")):
        raise ValueError("Missing sections or unresolved cross-references")
    layout=[dict(page=n,width=float(pg.mediabox.width),height=float(pg.mediabox.height),
                 words=len(pg.extract_text().split())) for n,pg in enumerate(reader.pages,1)]
    pdfdir=path.parent
    pdfdir.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(".pdf.pending")
    temp.write_bytes(data)
    temp.replace(path)
    # Keep build inputs in the local manuscript directory.
    return layout
