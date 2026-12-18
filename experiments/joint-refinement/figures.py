"""Deterministic SVG for every verified panel, from the same JSON as the tables."""
from io import BytesIO
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, LogLocator
import numpy as np

BLUE = "#225baa"
GOLD = "#ac4606"
INK = "#172f45"
GREY = "#526579"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelcolor":INK,
                     "xtick.color":GREY, "ytick.color":GREY,"axes.edgecolor":"#d2dae3",
                     "svg.hashsalt":"joint-refinement", "svg.fonttype":"none",
                     "text.color":INK,"axes.titleweight":"bold","axes.spines.top":False,
                     "axes.spines.right":False, "axes.axisbelow":True})


def draw(name,panel,cfg):
    m = panel["groups"]["model"]
    fig,(a,b) = plt.subplots(1,2,figsize=(11.2,4.6),gridspec_kw={"width_ratios":[1,1.65]})
    fig.subplots_adjust(left=.083,right=.968,top=.76,bottom=.23,wspace=.34)
    fig.text(.025,.925,cfg["family"],weight="bold",fontsize=15)
    fig.text(.025,.857,"Relative errors in percent   /   peak over evolved frames   /   case medians",color=GREY)
    for ax in (a,b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(color="#dfe5eb",lw=.8)
        ax.grid(which="minor",color="#eff2f5",lw=.5)
        ax.tick_params(length=0,pad=5)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    a.set_title("Joint refinement",loc="left",fontsize=11,pad=10)
    a.set_xlabel("Bank width",labelpad=6)
    a.set_ylabel("Error (%)")
    ws = np.array([m["rows"][key]["width"] for key in m["order"]])
    errors = [100*r["error"] if r["error"] and not r["failed"] else np.nan
              for r in (m["rows"][key] for key in m["order"])]
    a.plot(ws,errors,"o-",lw=2.2,color=BLUE,ms=6)
    a.set_xlim(ws[0]/1.13,ws[-1]*1.13)
    a.xaxis.set_major_locator(FixedLocator(ws))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:str(int(v))))
    b.set_title("Cost for the requested fields",loc="left",fontsize=11,pad=10)
    b.set_xlabel("Error (%)    ·    higher accuracy to the left",labelpad=6)
    b.set_ylabel("Time per trajectory (ms)")
    for group,color,marker in (("full",GOLD,"s"),("model",BLUE,"o")):
        g = panel["groups"][group]
        def coords(records):
            return ([100*r["error"] for r in records],[1000*r["seconds"] for r in records])
        points = [r for r in g["rows"].values() if not r["failed"] and r["error"]]
        b.scatter(*coords(points),s=24,marker=marker,color=color,alpha=.32,lw=0)
        front = [g["rows"][key] for key in g["time"]["keys"]]
        b.plot(*coords(front),color=color,marker=marker,lw=2,ms=5)
    b.margins(x=.09,y=.15)
    for ax,dim in ((a,"y"),(b,"x"),(b,"y")):
        axis = ax.yaxis if dim=="y" else ax.xaxis
        lo,hi = ax.get_ylim() if dim=="y" else ax.get_xlim()
        if hi/lo<1.5:
            if dim=="y": ax.set_ylim(lo/1.3,hi*1.3)
            else: ax.set_xlim(lo/1.3,hi*1.3)
        lo,hi = ax.get_ylim() if dim=="y" else ax.get_xlim()
        if hi/lo < 4:
            ticks = np.geomspace(lo*1.03,hi/1.03,4)
            axis.set_major_locator(FixedLocator(ticks))
        elif hi/lo < 100:
            axis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
        else:
            axis.set_major_locator(LogLocator(base=10,numticks=8))
        axis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.3g}"))
    handles = [Line2D([],[],marker=mk,color=c,lw=2,label=label) for mk,c,label in
               (("o",BLUE,"Reduced model"),("s",GOLD,"Full solver"))]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.015,.01),ncol=2,frameon=False)
    flags = []
    if name=="sh": flags.append("Descriptive")
    if panel["reference"]["failed"] or any(r["ref_close"] for g in panel["groups"].values()
                                          for r in g["rows"].values() if not r["failed"]):
        flags.append("Provisional points flagged in tables")
    flags.append("Faint marks are dominated on time")
    fig.text(.97,.052,"   /   ".join(flags),ha="right",va="center",color=GREY,fontsize=9)
    f = BytesIO()
    fig.savefig(f,format="svg",metadata={"Date":None,"Title":cfg["family"]})
    plt.close(fig)
    return f.getvalue()
