"""Measured transformer activity and the paired-sequence test."""
from pathlib import Path
import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from state_figures import vision,temporal
from paper_content import ROOT

STYLE={"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":10,
       "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
       "mathtext.fontset":"stix","pdf.fonttype":42,"svg.fonttype":"path",
       "svg.hashsalt":"lst-research-figures"}
INK="#16232d"
BLUE="#135573"


def response(m):
    fig=Figure(figsize=(6.25,2.64))
    ax=fig.add_axes([.113,.228,.853,.732])
    t=np.array(m.twins["offsets"])
    ax.set(xlim=(-1.54,9.47),ylim=(0,104),yticks=[0,30,60,90],
           xticks=[-1,0,1,3,6,9])
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.52,color=".88")
    ax.axvline(0,color=".70",linestyle="--",lw=.68)
    ax.axhline(90,color=".48",linestyle=(0,(1,2)),lw=1.08)
    for k,name,marker,c,ls in [("no_feedback","Short attention only","s","#535353","--"),
                               ("full","Liquid State Transformer","o",BLUE,"-")]:
        y=m.series[k].mean((0,2))
        ax.plot(t,y,color=c,marker=marker,ls=ls,mfc="white" if k=="no_feedback" else c,
                ms=5,markeredgewidth=1,lw=1.27,label=name)
    ax.tick_params(labelsize=9,width=.7,length=3)
    ax.set_ylabel("Mean angular error (°)",fontsize=9.6)
    ax.set_xlabel("Time relative to the new direction reading (steps)",fontsize=9.6,labelpad=6)
    ax.text(3.62,78,"Without feedback",color=".25",ha="center",fontsize=9.7)
    ax.text(3.62,35,"Liquid State Transformer",color=BLUE,ha="center",fontsize=9.7)
    return fig


def render(m,folder):
    art=ROOT/"viewer/data/geometry"
    art.mkdir(parents=True,exist_ok=True)
    path="results/illustrations/lst_state.npz"
    m.digest(path)
    with np.load(ROOT/path,allow_pickle=False) as trace,rc_context(STYLE):
        for key,fig in [("vision",vision(trace)),("state",temporal(trace)),("memory",response(m))]:
            fig.savefig(folder/(key+".pdf"),dpi=240,metadata={"Creator":"Liquid State Transformer","CreationDate":None})
            fig.savefig(art/("lst_"+key+".svg"),dpi=240,metadata={"Date":None},facecolor="white")
            fig.clear()
