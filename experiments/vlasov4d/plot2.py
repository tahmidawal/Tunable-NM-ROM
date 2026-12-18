"""Two deterministic v2 figures based on the paired matching and scaling JSON."""
import math


def canvas(height):
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}">',
           '<rect width="100%" height="100%" fill="#fbfcfd"/>',
           '<g font-family="sans-serif" font-size="14" fill="#193044">']
    def text(x,y,value,anchor="middle",size=14,color="#193044",weight=400):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'fill="{color}" font-weight="{weight}">{value}</text>')
    def line(x,y,u,v,stroke="#d8e2ea",width=1):
        lines.append(f'<path d="M{x:.3f},{y:.3f} L{u:.3f},{v:.3f}" stroke="{stroke}" stroke-width="{width}"/>')
    def dot(x,y,color,r=4):
        lines.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="{color}" stroke="white"/>')
    def finish():
        return "\n".join(lines+["</g></svg>"])+"\n"
    return text,line,dot,finish


BLUE,RED,TEAL="#235aa4","#b74918","#007268"


def paired(a):
    text,line,dot,finish=canvas(440)
    text(30,31,"Classical time / model time at matched median and worst error","start",19,weight=700)
    for i,(key,color,title) in enumerate([('match',BLUE,'Registered'),('challenge',RED,'A3 challenge')]):
        x=738+143*i
        line(x,25,x+25,25,color,3)
        dot(x+12,25,color,5)
        text(x+30,30,title,"start",14,color,600)
    for left,k in [(92,"L"),(610,"T")]:
        X=lambda ratio:left+200*ratio
        text(left,70,a[k]["meta"]["family"],"start",17,weight=600)
        for x in [0,.5,1,1.5,2]:
            line(X(x),87,X(x),358,"#597081" if x==1 else "#d8e2ea",2 if x==1 else 1)
            text(X(x),381,f"{x:g}×")
        for i,w in enumerate(a["config"]["widths"]):
            y=114+54*i
            text(left-16,y+5,w,"end",15,weight=600)
            for key,dy,color in [("match",-8,BLUE),("challenge",8,RED)]:
                r=a[k][key]["rows"][i]
                assert r['width']==w
                m=r["matches"]["both"]
                if m["winner"] is None:
                    continue
                lo,hi=m["ci"]
                assert 0<=lo<=hi<=2
                line(X(lo),y+dy,X(hi),y+dy,color,3)
                for v in [lo,hi]:
                    line(X(v),y+dy-4,X(v),y+dy+4,color,1.6)
                dot(X(m["ratio"]),y+dy,color,5)
        text(left+100,413,"Classical faster",size=14)
        text(left+300,413,"Model faster",size=14)
        text(left-16,70,"Width","end",13)
    return finish()


def scaling(a):
    text,line,dot,finish=canvas(430)
    sizes=a["scale"]["N"]
    left=87
    text(left,33,"Landau query cost (ms)",'start',18,weight=700)
    text(612,33,"Distance to finest lattice (%)",'start',18,weight=700)
    def panel(x0,lo,hi,ticks,series,caption):
        X=lambda v:x0+403*math.log(v/ticks[0])/math.log(ticks[-1]/ticks[0])
        Y=lambda v:315-249*(math.log10(v)-lo)/(hi-lo)
        for tick in range(lo,hi+1):
            y=Y(10**tick)
            line(x0,y,x0+403,y)
            text(x0-9,y+4,f"{10**tick:g}","end",12)
        for tick in ticks:
            text(X(tick),339,tick,size=12)
        for j,(name,color,pairs) in enumerate(series):
            for (x,y),(u,v) in zip(pairs,pairs[1:]):
                line(X(x),Y(y),X(u),Y(v),color,2.4)
            for x,y in pairs:
                dot(X(x),Y(y),color,4.5)
            text(x0+403*j/(len(series)-1),405,name,
                 "start" if j==0 else "end" if j==len(series)-1 else "middle",14,color,600)
        text(x0+201,368,caption)
    panel(left,-1,4,sizes,[(name,color,list(zip(sizes,[1000*y for y in a["scale"]["paths"][k]["median"]])))
          for name,k,color in [("Spectral","fft",RED),("Complete model","model",BLUE),("Decode","decode",TEAL)]],
          "Nodes per axis")
    rules=a["config"]["rules"][:-1]
    panel(612,-2,2,rules,[(a[k]["meta"]["family"],color,
          [(r["order"],100*r["finest"]) for r in a[k]["quad"]["rows"] if "finest" in r])
          for k,color in [("L",BLUE),("T",TEAL)]],"Velocity nodes per axis")
    return finish()
