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


def landau_comparison(panel):
    """Read off the two shared pairs and the achieved error at the A2 start."""
    ratios = [pair["model"]["seconds"][i]/pair["full"]["seconds"][i]
              for pair in (panel["common"],panel["tight"]) for i in (0,1)]
    full_time = panel["tight"]["full"]["seconds"][0]
    full,model = (panel["groups"][k] for k in ("full","model"))
    point, = [full["rows"][k] for k in full["time"]["keys"] if full["rows"][k]["seconds"]==full_time]
    model_time = min(model["rows"][k]["seconds"] for k in model["time"]["keys"]
                     if model["rows"][k]["error"]<=point["error"])
    return min(ratios),max(ratios),point["error"],model_time,full_time


def overview(data):
    """Show measured times first. The interval plot summarizes separate fits."""
    families = sorted(data["plan"]["panels"].items(),key=lambda row: row[0] in ("vl","vt"))
    n = len(families)
    # The last two intervals are narrower than a marker on the full scale.
    # Give the kinetic panels an explicitly labelled, expanded factor axis.
    gap = .7
    step = .59/(n+gap)
    fig = plt.figure(figsize=(13.4,2.6+.75*(n+gap)))
    clock = fig.add_axes([.218,.197,.205,.59])
    growth = fig.add_axes([.581,.197+(2+gap)*step,.218,(n-2)*step])
    detail = fig.add_axes([.581,.197,.218,2*step])
    for ax in (clock,growth,detail):
        if ax is not detail:
            ax.set_xscale("log")
        ax.set_yticks([])
        ax.grid(axis="x",lw=.85,color="#dce5ed")
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=9)
    clock.set_ylim(-.5,n+gap-.5)
    growth.set_ylim(1.5+gap,n+gap-.5)
    detail.set_ylim(-.5,1.5)
    detail.set_xlim(1.2,1.6)
    detail.xaxis.set_major_locator(FixedLocator([1.2,1.3,1.4,1.5,1.6]))
    detail.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}×"))
    clock.set_xlim(2.5,1100)
    clock.xaxis.set_major_locator(FixedLocator([3,10,30,100,300,1000]))
    clock.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
    growth.set_xlim(1.,15.)
    growth.xaxis.set_major_locator(FixedLocator([1,1.5,2,3,5,8,12]))
    growth.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}×"))

    def text(x,y,s,**kwargs):
        fig.text(x,y,s,va="center",**kwargs)

    panels = data["panels"]
    pairs = [p["common"] for p in panels.values() if p["common"]["start"] is not None]
    full_wins = sum(p["full"]["seconds"][1]<p["model"]["seconds"][1] for p in pairs)
    text(.023,.946,f"Full solver faster at the tighter shared target in {full_wins} of {len(pairs)} comparisons",
         fontsize=16,weight="bold")
    text(.023,.885,"Measured time at the same error target",fontsize=12,weight="bold")
    text(.023,.837,"Median milliseconds per trajectory, including output fields",color=GREY)
    text(.581,.885,"Descriptive time factor for halving error",fontsize=12,weight="bold")
    text(.581,.837,"Each fit spans that solver’s own error range",color=GREY)
    text(.581,.197+2.15*step,"Vlasov   /   expanded factor scale",color=GREY,weight="bold",fontsize=9)
    fig.add_artist(Line2D([.554,.554],[.14,.904],transform=fig.transFigure,color="#cbd7e1",lw=1))
    for index,(key,cfg) in enumerate(families):
        kinetic = key in ("vl","vt")
        axis = detail if kinetic else growth
        y = n-1-index+(0 if kinetic else gap)
        mid = .197+step*(y+.5)
        p = panels[key]
        pair = p["common"]
        start = pair["start"]
        family = cfg["family"]
        if any(g["time"]["provisional"] for g in p["groups"].values()):
            family += " *"
        if key=="n3":
            family += " †"
        text(.023,mid+.014,family,fontsize=10.5,weight="bold")
        target = f"Target {50*start:.3g}%" if start else "No shared halving"
        text(.023,mid-.016,target,color=GREY,fontsize=9.5)
        if index:
            top = mid+step/2
            fig.add_artist(Line2D([.023,.975],[top,top],transform=fig.transFigure,color="#e3e9ef",lw=.8))
        if start:
            prices = [1000*pair[k]["seconds"][1] for k in ("model","full")]
            clock.plot(prices,[y,y],color="#9bacbd",lw=2)
        for i,(name,color,marker,delta) in enumerate((
                ("model",BLUE,"o",.17),("full",GOLD,"s",-.17))):
            row = mid+step*delta
            label = "Model" if not i else "Full"
            if start:
                clock.scatter(prices[i],y,s=51,marker=marker,color=color,zorder=3)
                text(.441,row,label,color=color,fontsize=9.5)
                text(.534,row,f"{prices[i]:.3g}",color=color,ha="right",weight="bold")
            t = p["groups"][name]["time"]["factor"]
            v,ci = t["point"],t["ci"]
            label_value = "Unsupported"
            if v is not None:
                label_value = f"{v:.3g}×"
                if ci:
                    # Offset the estimate above the capped range so even short
                    # kinetic intervals stay unobscured. Print both endpoints.
                    axis.hlines(y+delta,*ci,lw=1.8,color=color)
                    axis.vlines(ci,y+delta-.052,y+delta+.052,lw=1,color=color)
                    label_value += f"  [{ci[0]:.3g}, {ci[1]:.3g}]"
                axis.plot(v,y+delta+.11,marker="v",ms=4,color=color,mew=0)
            text(.817,row,label,color=color,fontsize=9.5)
            text(.868,row,label_value,color=color,fontsize=9.5)
    text(.023,.122,"* Burgers 3D is provisional. The full solver and model were timed on the same device within each family.",color=GREY,fontsize=9)
    missing = panels["n3"]["groups"]["model"]["time"]["factor"]["missing"]
    draws = data["plan"]["bootstrap"]
    text(.023,.082,f"† NS 3D barely spans a halving. Its model interval uses {draws-missing:,} of {draws:,} draws.",color=GREY,fontsize=9)
    text(.581,.122,"Triangles mark fitted factors. Capped lines and brackets",color=GREY,fontsize=9)
    text(.581,.082,"show the middle 95% of draws supporting a halving.",color=GREY,fontsize=9)
    low,high,e,tm,tf = landau_comparison(panels["vl"])
    text(.023,.034,f"Landau   /   Model time was {low:.3g}–{high:.3g}× full-solver time across both target pairs and {tm/tf:.3g}× at the intermediate {100*e:.5g}% point (descriptive).",
         color=INK,fontsize=9.5,weight="bold")
    f = BytesIO()
    fig.savefig(f,format="svg",metadata={"Date":None,"Title":"Shared-target times and descriptive time factors"})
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
