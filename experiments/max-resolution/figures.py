"""Render from verified records. All durations in a panel come from one job."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import FuncFormatter,LogLocator,NullLocator

from analyze import LABEL,ROLES,SNAPS,PLAN,ms,valid_split
from a4stats import MODES,Panel
from menu import A4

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


def caption(p):
    return p.name.replace('Navier–Stokes','NS').replace('Vlasov–Poisson','VP')


def key(p,mode,model):
    return '-'.join([p.tag,mode]+([model.lower()] if len(p.models)>1 and model else []))


def series(p,mode,model):
    if model:
        return [(model,mode)]+[(k,'restriction' if mode=='restriction' else 'transfer') for k in p.methods]
    return [(k,mode) for k in p.methods]


def fmt_error(r):
    if r is None:
        return '—'
    if not r['accepted']:
        return 'failed'
    return f"{100*r['error']:.3g}%"


def scale(p,mode,model,folder):
    order=series(p,mode,model)
    lookup=lambda k,r,n:p.index.get((r,k,n))
    sides=[n for n in p.sides if any(lookup(k,r,n) for k,r in order)]
    if not sides:
        return
    rows=[r for k,role in order for n in sides if (r:=lookup(k,role,n)) and r['accepted']]
    if not rows:
        return
    fig=plt.figure(figsize=(17,11.6))
    ax=fig.add_axes([.145,.415,.82,.38])
    colors={name:LINE[i] for i,name in enumerate(p.methods)}
    title0=MODES[mode] if model else ROLES[mode]+'  ·  original runs'
    suffix='  /  '+LABEL[model] if model and len(p.models)>1 else ''
    output=('Both sides pay for the same interpolation rule' if mode in ('transfer','restriction') else
            'Direct model versus coarse solvers with interpolation' if model else 'Historical standard solvers')
    title(fig,caption(p)+suffix+'  /  '+title0,'One H200  ·  median query time  ·  '+output)
    times=[ms(r) for r in rows]+[ms(r,k) for r in rows if model and valid_split(r) for k in STAGES]
    lo=min(times)*.40
    hi=max(times)*1.72
    if hi/lo<12:
        hi*=2
        lo/=2
    axis(ax,lo,hi)
    x=np.arange(len(sides))
    handles=[]
    if model:
        for idx,n in enumerate(sides):
            r=lookup(model,mode,n)
            if not r or not r['accepted']:
                continue
            if valid_split(r):
                for i,(k,c) in enumerate(STAGES.items()):
                    ax.bar(idx+(i-1)*.2,ms(r,k),.18,color=c,zorder=2)
            # Keep both markers visible even for an exact tie.
            offset=ScaledTranslation(-11/72,0,fig.dpi_scale_trans)
            ax.scatter(idx,ms(r),s=88,marker='o',c=INK,edgecolors='white',zorder=6,
                       transform=ax.transData+offset)
        handles=[Patch(color=c,label=k.capitalize()) for k,c in STAGES.items()]
        handles.append(Line2D([],[],linestyle='none',marker='o',color=INK,ms=9,label='Model total'))
    for i,k in enumerate(p.methods):
        role=dict(order)[k]
        vals=[ms(r) if (r:=lookup(k,role,n)) and r['accepted'] else np.nan for n in sides]
        if np.isfinite(vals).any():
            line,=ax.plot(x,vals,color=colors[k],label=LABEL[k],lw=2.3,
                          marker=['D','s','^','v','P'][i],ms=8,mec='white',mew=.8,zorder=4)
            handles.append(line)
    ax.set_xticks(x,[f'{p.side_label(n)}\n{num(n**p.d)}' for n in sides])
    ax.set_xlim(-.5,len(x)-.5)
    ax.set_ylabel('Time per query (ms, log scale)',labelpad=10)
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.018),frameon=False,
              ncol=len(handles),handlelength=1.45,handletextpad=.4,columnspacing=.9,fontsize=13)
    fig.text(.132,.393,'Side n\nGrid count',ha='right',va='center',size=13,weight='bold')
    fig.text(.035,.327,'Sampled median error',weight='bold',size=15)
    fig.text(.97,.327,f"Red exceeds {100*PLAN['target']:g}%. A dash means no measurement. Errors are provisional.",ha='right',size=13,color=GREY)
    tab=fig.add_axes([.145,.302-.037*len(order),.82,.037*len(order)])
    tab.set_axis_off()
    tab.set_xlim(-.5,len(x)-.5)
    tab.set_ylim(len(order),0)
    for i,(name,role) in enumerate(order):
        tab.axhspan(i,i+1,color='#f0f4f6' if i%2==0 else 'white',lw=0)
        tab.text(-.59,i+.5,LABEL[name],ha='right',va='center',size=13,
                 color=colors.get(name,STAGES['solve']),weight='bold')
        for idx,n in enumerate(sides):
            r=lookup(name,role,n)
            color='#b52331' if r and not r['qualifies'] else INK
            tab.text(idx,i+.5,fmt_error(r),ha='center',va='center',size=13,color=color)
    fig.text(.035,.035,'† No finer reference. '+('Errors check consistency on aligned and offset samples where available.' if model else
             'Original aligned samples only. These points do not determine the revised verdicts.'),size=13,color=GREY)
    done(fig,folder,key(p,mode,model))


def snapshots(p,mode,folder):
    current=isinstance(p,Panel)
    sides=([1024,4096,32768] if current and p.d==2 else
           p.sides[-3:] if current and p.d==3 else
           [64,160,288] if current and p.d==4 else SNAPS['tiled' if p.cfg.get('tiled') and not current else str(p.d)])
    order=([(k,mode,LABEL[k]) for k in p.models] if current else [])
    if current and p.tag.startswith('b'):
        order.extend([('Model','direct','Direct float64'),('Model','float32','Direct float32')])
    order+=[(name,mode,LABEL[name]) for name in p.methods]
    alltimes=[ms(r) for name,role,_ in order for n in sides if (r:=p.index.get((role,name,n))) and r['accepted']]
    if not alltimes:
        return
    fig,axs=plt.subplots(1,len(sides),figsize=(21 if len(sides)==3 else 16,8.8),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.26,top=.73,wspace=.08)
    title(fig,caption(p)+'   /   '+(MODES[mode] if current else ROLES[mode]+'  ·  original runs'),
          'Query time and sampled median error on one H200. Every label above a bar is a percentage.')
    lo,hi=min(alltimes)*.28,max(alltimes)*4
    for ax,n in zip(axs,sides):
        axis(ax,lo,hi)
        ax.set_title(f'n = {p.side_label(n)}    ·    {num(n**p.d)} points',pad=16,size=17)
        for i,(name,role,_) in enumerate(order):
            r=p.index.get((role,name,n))
            if r and r['accepted']:
                y=ms(r)
                color=('#087777' if role=='transfer' else '#3e8d93' if role=='direct' else '#75afb1') if r['model'] else LINE[p.methods.index(name)]
                ax.bar(i,y,color=color,width=.7)
                ax.annotate(fmt_error(r),(i,y),xytext=(0,7),textcoords='offset points',
                            ha='center',size=12 if len(order)>4 else 14,weight='bold',
                            color=INK if r['qualifies'] else '#a12638')
            else:
                ax.text(i,.06,'failed' if r else '—',transform=ax.get_xaxis_transform(),
                        ha='center',va='bottom',color=GREY,size=12,rotation=90 if r else 0)
        ax.set_xticks(range(len(order)),[s for _,_,s in order],rotation=30,ha='right',fontsize=14)
        ax.set_xlim(-.65,len(order)-.35)
    axs[0].set_ylabel('Time per query (ms, log scale)',labelpad=10)
    fig.text(.055,.055,f"Red labels exceed {100*PLAN['target']:g}%. A dash means no measurement. Errors are provisional. † No finer reference.",color=GREY,size=14)
    done(fig,folder,p.tag+'-'+mode+'-snapshots')


def overview(panels,mode,folder):
    entries=[(p,k) for p in panels for k in p.models]
    cols=max(len(p.sides) for p in panels)
    fig,ax=plt.subplots(figsize=(18,9.6))
    fig.subplots_adjust(left=.22,right=.97,bottom=.18,top=.775)
    title(fig,'Which method reaches the target sooner?' if mode=='transfer' else 'What if the bank is evaluated at every output point?',
          'Each tile shows the side length and the standard time divided by model time. Both methods must pass the median target.')
    colors={'model':'#086f6e','standard':'#eaaa61','tie':'#bfd4f0','model miss':'#f4dce0',
            'standard miss':'#e4e9ef','unavailable':'#f6f7f8'}
    ylabels=[]
    for row,(p,name) in enumerate(entries):
        ylabels.append(caption(p)+(' · '+LABEL[name] if len(p.models)>1 else ''))
        for col,n in enumerate(p.sides):
            a,b,q,v=p.pair(name,n,mode)
            label=(f'{q:.4f}×' if .97<q<1.03 else f'{q:.2f}×' if .01<=q<100 else f'{q:.3g}×') if q else {
                'model miss':'above','standard miss':'no match','unavailable':'—'}[v]
            color=colors[v]
            if q and v!='tie':
                strength=min(1.,.34+.48*abs(np.log10(q)))
                color=1-(1-np.array(matplotlib.colors.to_rgb(color)))*strength
            ax.add_patch(Rectangle((col+.018,row+.035),.964,.93,color=color,ec='none'))
            ink='white' if v=='model' and strength>.76 else INK
            ax.text(col+.5,row+.33,str(n)+(' · tie' if v=='tie' else ''),ha='center',va='center',color=ink,size=14)
            ax.text(col+.5,row+.69,label,ha='center',va='center',weight='bold',color=ink,size=14)
    ax.set_yticks(np.arange(len(entries))+.5,ylabels,size=14)
    ax.tick_params(length=0,pad=12)
    ax.set_xticks([])
    ax.set_xlim(0,cols)
    ax.set_ylim(len(entries),0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    labels=['Model faster','Standard faster','Timing tie','Model above target','No eligible standard','No eligible bank grid']
    legend=[Patch(color=c,label=l) for c,l in zip(colors.values(),labels)]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.085),ncol=6,frameon=False,fontsize=13)
    fig.text(.055,.046,f"Median target {100*PLAN['target']:g}% on sampled fields. Tie within a factor of {1+A4['tie']:g}. One H200 per row. Larger ratios favor the model.",size=14,color=GREY)
    done(fig,folder,'overview' if mode=='transfer' else 'direct-overview')


def render(panels,old,folder):
    folder.mkdir(parents=True,exist_ok=True)
    for p in panels:
        for mode in p.modes:
            for k in p.models:
                scale(p,mode,k,folder)
        snapshots(p,'transfer',folder)
    for p in old:
        if p.cfg.get('replication'):
            continue
        for mode in ('native','continuity'):
            scale(p,mode,None,folder)
            snapshots(p,mode,folder)
    for mode in ('transfer','direct'):
        overview(panels,mode,folder)
