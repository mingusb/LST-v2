"""Print the same article and data as the online reader in the IOP class."""
from paper_content import EQUATIONS
from journal import tex


def write(j):
    formulas=dict(EQUATIONS.values())
    figures=0
    tables=0
    for page in j.pages.values():
        if page.slug!="abstract":
            if page.slug in ("discussion","availability"):
                j.add(r"\FloatBarrier")
            if page.slug=="availability":
                j.add(r"\section*{"+tex(page.title)+"}")
            else:
                j.sec(page.title)
        for kind,*item in page.content:
            if kind=="text":
                j.p(item[0])
            elif kind=="statement":
                j.add(r"\par\smallskip\noindent\textbf{"+tex(item[0])+"} "+tex(item[1]))
            elif kind=="formula":
                j.add(formulas[item[0]])
            elif kind=="heading":
                if page.slug=="availability":
                    j.add(r"\section*{"+tex(item[0])+"}")
                else:
                    j.sub(item[0])
            elif kind=="plot":
                key,caption,alt=item
                figures+=1
                j.figure(figures,key+".pdf",caption,width=".99")
            elif kind=="table":
                tables+=1
                j.table(tables)
            else:
                raise ValueError(kind)
        if page.slug=="abstract":
            j.add(r"""\end{abstract}
\noindent \textit{Keywords} \quad liquid state machines, transformers, criticality, extrageneralization""")
    if (figures,tables)!=(3,1):
        raise ValueError("Check the numbering of figures and tables")
