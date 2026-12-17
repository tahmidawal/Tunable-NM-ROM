"""Deterministic vector plots of the registered medians, without plotting dependencies."""
from html import escape
from math import log10,ceil,floor

INK, MUTED, RULE = "#142c40", "#456176", "#d9e3e9"
BLUE, GREEN, AMBER, RED = "#215aa0", "#047869", "#ba5910", "#a1374d"


def curves(F):
    p = F["plan"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="1140" viewBox="0 0 1120 1140" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">Original-family Navier–Stokes convergence and cost</title>',
           '<desc id="desc">Registered case medians for the six questions. Tables in the report give the intervals.</desc>',
           '<rect width="1120" height="1140" fill="white"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    def text(x,y,s,size=14,color=MUTED,anchor="start",weight=400):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')
    def line(x,y,u,v,color=RULE,width=1):
        out.append(f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" stroke="{color}" stroke-width="{width}"/>')
    def panel(i,title,xlabel,xs,traces,logy=True,logx=True,fmt=str):
        left = 32 + 550*(i%2)
        top = 98 + 340*(i//2)
        text(left,top+22,title,18,INK,weight=700)
        x0,x1,y0,y1=left+75,left+480,top+80,top+263
        xfn = log10 if logx else float
        yfn = log10 if logy else float
        a,b = xfn(min(xs)),xfn(max(xs))
        values = [yfn(t) for _,_,vals in traces for t in vals]
        lo,hi = min(values),max(values)
        raw = max((hi-lo)/4,1e-12)
        if logy:
            step = max(1,ceil(raw))
        else:
            mag = 10**floor(log10(raw))
            step = min(v*mag for v in (1,2,2.5,5,10) if v*mag>=raw)
        low,high = floor(lo/step)*step,ceil(hi/step)*step
        if low==high:
            high+=step
        X = lambda t:x0+(xfn(t)-a)/(b-a)*(x1-x0)
        Y = lambda v:y1-(v-low)/(high-low)*(y1-y0)
        for tick in range(round((high-low)/step)+1):
            v = low+tick*step
            line(x0,Y(v),x1,Y(v))
            label = f"1e{int(v)}" if logy and v!=0 else ("1" if logy else f"{v:.3g}%")
            text(x0-10,Y(v)+5,label,13,anchor="end")
        for x in xs:
            line(X(x),y1,X(x),y1+6,MUTED)
            text(X(x),y1+23,fmt(x),13,anchor="middle")
        text((x0+x1)/2,y1+49,xlabel,14,anchor="middle")
        cursor=left
        for name,col,vals in traces:
            line(cursor,top+48,cursor+19,top+48,col,3)
            text(cursor+25,top+53,name,14,col,weight=600)
            cursor+=49+len(name)*8.7
            coords = [(X(x),Y(yfn(t))) for x,t in zip(xs,vals,strict=True)]
            points = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
            out.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2.4"/>')
            for x,y in coords:
                out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.3" fill="{col}" stroke="white" stroke-width="1"/>')
    text(32,40,"Navier–Stokes on the periodic cube",27,INK,weight=700)
    text(32,69,"Original family    /    Development case medians    /    Primary measurements",16)
    line(32,85,1087,85)
    spatial = F["q1"]["space"]
    panel(0,"Q1    Spectral convergence","Largest retained frequency per axis",
          [r["cutoff"] for r in spatial],[("Relative error",BLUE,[r["median"] for r in spatial])],logx=False)
    panel(1,"Q2    Output resolution","Output points per axis · log scale",p["meshes"],
          [("Model error",GREEN,[100*x for x in F["q2"]["fit"]["median"]])],logy=False)
    q3 = [r for r in F["q3"] if r["level"]=="tight"]
    panel(2,"Q3    Time self-convergence","Steps in coarser rollout · log scale",p["steps"][:-1],
          [(f'Width {v["r"]}',c,v["median"]) for c,v in zip((BLUE,AMBER,GREEN),q3,strict=True)])
    panel(3,"Q4    Width floor","Bank width",p["widths"],
          [("Tight-solve error",GREEN,[100*x for x in F["q4"]["fit"]["median"]])],logy=False,logx=False)
    cost = {v["stage"]:v["median"] for v in F["q5"] if v["axis"]=="n" and v["method"]=="model"}
    panel(4,"Q5    Model time in milliseconds","Output points per axis · log scale",p["meshes"],
          [(s.capitalize(),c,[1000*x for x in cost[s]]) for s,c in (("query",BLUE),("decode",AMBER),("evolve",GREEN))])
    panel(5,"Q6    Shifted quadrature","Quadrature points · log scale",F["q6"]["fit"]["x"],
          [("Relative distance to finest",RED,F["q6"]["fit"]["median"])],fmt=lambda n:f"{n:,.0f}")
    text(32,1127,"Connecting lines guide the eye. Q3 shows relative distances. See tables for bootstrap intervals and checks.",14)
    out.append('</g></svg>')
    return "\n".join(out)+"\n"
