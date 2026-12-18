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


def overview(data):
    """Dimensionless, within-job multipliers only. Keep unsupported rows visible."""
    families = list(data["plan"]["panels"].items())
    n = len(families)
    fig = plt.figure(figsize=(11.2,2.35+.65*n))
    ax = fig.add_axes([.27,.15,.445,.69])
    fig.text(.025,.925,"Time to halve the error",weight="bold",fontsize=16)
    fig.text(.025,.865,"Fitted multipliers and paired 95% case intervals over each solver’s own accuracy range",color=GREY)
    ax.set_xscale("log")
    ax.set_ylim(-.5,n-.5)
    ax.set_yticks([])
    ax.grid(axis="x",lw=.8,color="#dfe5eb")
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_xlabel("Time multiplier   ·   lower means less growth in cost",labelpad=8)
    hi = 2.
    for index,(key,cfg) in enumerate(families):
        y = n-1-index
        p = data["panels"][key]
        trans = ax.get_yaxis_transform()
        ax.text(-.55,y,cfg["family"],transform=trans,va="center",weight="bold")
        if index:
            ax.plot([-.55,1.51],[y+.5,y+.5],transform=trans,clip_on=False,color="#e0e7ef",lw=.8)
        for name,color,marker,delta in (("model",BLUE,"o",.16),("full",GOLD,"s",-.16)):
            t = p["groups"][name]["time"]
            v,ci = t["factor"]["point"],t["factor"]["ci"]
            label = "Model" if name=="model" else "Full"
            if v is None:
                caption = "no supported halving"
            else:
                hi = max(hi,v,*(ci or []))
                if ci:
                    ax.plot(ci,[y+delta]*2,color=color,lw=2,solid_capstyle="round")
                ax.scatter(v,y+delta,s=65,color=color,marker=marker,edgecolor="white",lw=1,zorder=4)
                caption = f"{v:.3g}×"
            if key=="sh" or len(t["keys"])==2:
                caption += " †"
            if t["provisional"]:
                caption += " *"
            ax.text(1.04,y+delta,label,color=color,transform=trans,va="center",weight="bold")
            ax.text(1.18,y+delta,caption,color=color,transform=trans,va="center")
    ticks = [1,1.25,1.5,2,2.5,3,4,5,6,8,10] if hi<=10 else [1,1.5,2,3,5,8,12,20,30,50,80,120]
    ax.set_xlim(.97,hi*1.07)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}×"))
    fig.text(.025,.035,"† Descriptive     * Provisional",color=GREY,fontsize=9)
    fig.text(.972,.035,"Intervals condition on draws with a supported halving",ha="right",color=GREY,fontsize=9)
    f = BytesIO()
    fig.savefig(f,format="svg",metadata={"Date":None,"Title":"Time to halve the error"})
    plt.close(fig)
    return f.getvalue().replace(b" \n",b"\n")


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
    return f.getvalue().replace(b" \n",b"\n")
