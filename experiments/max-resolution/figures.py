"""Render from verified records. All durations in a panel come from one job."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,LogLocator,NullLocator

from analyze import LABEL,ROLES,SNAPS,PLAN,ms,valid_split

INK='#172d42'
GREY='#4e6171'
PALE='#e2e9ef'
STAGES={'encode':'#7cc6c2','solve':'#087777','decode':'#f6bb5d'}
LINE=['#303858','#be3b37','#7852ae','#2470ad','#81452a']
plt.rcParams.update({'font.size':14,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':PALE,'axes.labelcolor':INK,'text.color':INK,
    'xtick.color':GREY,'ytick.color':GREY,'figure.facecolor':'white','savefig.facecolor':'white',
    'axes.facecolor':'white','axes.axisbelow':True,'axes.titleweight':'bold'})


def num(x):
    for scale,code in [(1e9,'B'),(1e6,'M'),(1e3,'k')]:
        if x>=scale:
            return f'{x/scale:.3g}{code}'
    return str(x)


def axis(ax,lo,hi):
    ax.set_yscale('log')
    ax.set_ylim(lo,hi)
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=14))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:,.5f}'.rstrip('0').rstrip('.')))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y',color=PALE,lw=1)
    ax.tick_params(length=0,pad=7)


def done(fig,folder,slug):
    fig.savefig(folder/(slug+'.png'),dpi=200,metadata={'Software':'Matplotlib'})
    plt.close(fig)


def title(fig,main,sub):
    fig.text(.055,.94,main,size=23,weight='bold',va='top')
    fig.text(.055,.873,sub,color=GREY,size=15,va='top')


def scale(p,role,folder):
    fig,ax=plt.subplots(figsize=(15,8.8))
    fig.subplots_adjust(left=.1,right=.965,bottom=.22,top=.73)
    title(fig,p.name+'   /   '+ROLES[role],
          'Median time for all returned fields on one H200. Dots on bars show independently timed totals.')
    rows=[r for r in p.test if r['accepted'] and (r['model'] or role in r['roles'])]
    sides=sorted({r['side'] for r in rows})
    if not sides:
        plt.close(fig)
        return
    y=[ms(r) for r in rows]+[ms(r,'encode') for r in rows if valid_split(r)]
    lo=10**np.floor(np.log10(min(y)*.7))
    hi=max(y)*2.2
    axis(ax,lo,hi)
    x=np.arange(len(sides))
    width=.55/len(p.models)
    handles=[Patch(facecolor=c,label=k.capitalize()) for k,c in STAGES.items()]
    for i,name in enumerate(p.models):
        for idx,n in enumerate(sides):
            r=p.index.get(('model',name,n))
            if not r or not r['accepted']:
                continue
            cx=idx+(i-(len(p.models)-1)/2)*width
            bottom=0.
            if valid_split(r):
                for key,c in STAGES.items():
                    value=ms(r,key)
                    ax.bar(cx,value,width*.95,bottom=bottom,color=c,edgecolor='white',lw=.45,zorder=2)
                    bottom+=value
            ax.scatter(cx,ms(r),s=64,marker='o' if r['qualifies'] else 'X',
                       c=INK if r['qualifies'] else '#aa213b',edgecolors='white',zorder=5)
    for i,name in enumerate(p.methods):
        vals=[p.index.get((role,name,n)) for n in sides]
        times=[ms(r) if r and r['accepted'] else np.nan for r in vals]
        if np.isfinite(times).any():
            line,=ax.plot(x,times,color=LINE[i],label=LABEL[name],lw=2.4,
                          marker=['D','s','^','v','P'][i],ms=8,mec='white',mew=.8,zorder=4)
            handles.append(line)
            for idx,r in enumerate(vals):
                if r and r['accepted'] and not r['qualifies']:
                    ax.scatter(idx,ms(r),s=90,marker='X',c='#aa213b',edgecolors='white',zorder=6)
    ax.set_xticks(x,[f'{p.side_label(n)}\n{num(n**p.d)}\n{num(p.frame_size(n))}' for n in sides])
    ax.set_xlim(-.58,len(x)-.42)
    ax.set_ylabel('Time per trajectory (ms, log scale)',labelpad=10)
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.015),frameon=False,
              ncol=len(handles),handlelength=1.6,handletextpad=.45,columnspacing=1.1,fontsize=13)
    fig.text(.53,.095,'Side n   /   total grid count   /   scalar values per returned field',ha='center',size=15,weight='bold')
    detail='Span left, head right. ' if len(p.models)>1 else ''
    fig.text(.055,.033,detail+f"Red × above {100*PLAN['target']:g}%. Gaps indicate unavailable or rejected runs. † No finer reference. See the table for both errors.",size=12.5,color=GREY)
    done(fig,folder,p.tag+'-'+role)


def snapshots(p,role,folder):
    names=p.models+p.methods
    sides=SNAPS['tiled' if p.cfg.get('tiled') else str(p.d)]
    fig,axs=plt.subplots(1,len(sides),figsize=(20 if len(sides)==3 else 16,8.3),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.72,wspace=.1)
    title(fig,p.name+'   /   '+ROLES[role],
          'Bars show median query time on one H200. Labels give the median peak error on the sampled reference grid.')
    lookup=lambda name,n:p.index.get(('model' if name in p.models else role,name,n))
    alltimes=[ms(r) for n in sides for name in names if (r:=lookup(name,n)) and r['accepted']]
    if not alltimes:
        plt.close(fig)
        return
    lo=min(alltimes)*.34
    hi=max(alltimes)*3
    for ax,n in zip(axs,sides):
        axis(ax,lo,hi)
        ax.set_title(f'n = {p.side_label(n)}    ·    {num(n**p.d)} points',pad=16,size=17)
        for i,name in enumerate(names):
            r=lookup(name,n)
            if r and r['accepted']:
                y=ms(r)
                color=STAGES['solve'] if r['model'] else LINE[p.methods.index(name)]
                ax.bar(i,y,color=color,width=.72)
                ax.annotate(f"{100*r['error']:.2g}%",(i,y),xytext=(0,7),textcoords='offset points',
                            ha='center',size=12 if p.d==3 or len(names)>5 else 14,weight='bold',
                            color=INK if r['qualifies'] else '#a12638')
            else:
                ax.text(i,.06,'rejected' if r else '—',transform=ax.get_xaxis_transform(),
                        ha='center',va='bottom',color=GREY,size=11,rotation=90 if r else 0)
        ax.set_xticks(range(len(names)),[LABEL[k] for k in names],rotation=30,ha='right',fontsize=13)
        ax.set_xlim(-.65,len(names)-.35)
    axs[0].set_ylabel('Time per trajectory (ms, log scale)',labelpad=10)
    fig.text(.055,.046,f"Red labels exceed {100*PLAN['target']:g}%. A dash means no measurement for this grid and schedule. Errors are provisional. † No finer reference.",color=GREY,size=13)
    done(fig,folder,p.tag+'-'+role+'-snapshots')


def overview(panels,folder):
    entries=[(p,k) for p in panels for k in p.models]
    cols=max(len(p.sides) for p in panels)
    fig,ax=plt.subplots(figsize=(17,9.4))
    fig.subplots_adjust(left=.255,right=.97,bottom=.14,top=.79)
    title(fig,'Which method reaches the target sooner?',
          'Each tile gives the output size per axis. Compare the model with the fastest qualifying coarse solver, including interpolation.')
    colors={'faster':'#086f6e','slower':'#f1bc77','tie':'#c8d6ec','model missed target':'#f4dce0',
            'no qualifying comparator':'#e4e9ef','model unavailable':'#f6f7f8'}
    ylabels=[]
    for row,(p,name) in enumerate(entries):
        ylabels.append(p.name.replace('Navier–Stokes','NS').replace('Vlasov–Poisson','VP')+
                       (' · '+LABEL[name] if len(p.models)>1 else ''))
        for col,pair in enumerate(p.pairs[name]):
            v=pair['verdict']
            ax.add_patch(Rectangle((col+.024,row+.038),.95,.92,color=colors[v],ec='none'))
            ax.text(col+.5,row+.5,str(pair['n']),ha='center',va='center',weight='bold',
                    color='white' if v=='faster' else GREY if v=='model unavailable' else INK,size=14)
    ax.set_yticks(np.arange(len(entries))+.5,ylabels,size=14)
    ax.tick_params(length=0,pad=12)
    ax.set_xticks([])
    ax.set_xlim(0,cols)
    ax.set_ylim(len(entries),0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    labels=['Model faster','Standard faster','Model above target','No eligible standard','No valid model']
    legend=[Patch(color=colors[k],label=l) for k,l in zip(
        ['faster','slower','model missed target','no qualifying comparator','model unavailable'],labels)]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.061),ncol=5,frameon=False,fontsize=13)
    fig.text(.055,.034,f"Both medians must be at most {100*PLAN['target']:g}% on the sampled fields. Each row compares times within one H200 job. VP means Vlasov–Poisson.",size=13,color=GREY)
    done(fig,folder,'overview')


def render(panels,folder):
    folder.mkdir(parents=True,exist_ok=True)
    for p in panels:
        for role in ROLES:
            if p.cfg.get("replication") and role!="coarse":
                continue
            scale(p,role,folder)
            snapshots(p,role,folder)
    overview(panels,folder)
