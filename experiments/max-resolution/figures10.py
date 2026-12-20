"""Plots for the fresh comparison, with one H200 allocation in each row."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from figures import done,INK,GREY,PALE
from figures7 import COLORS,MODEL,STD,MISS
from sealedstats import A10,BATCHES,SELECTIONS,entries,ms,worst

PALETTE={**COLORS,'memory limit':'#e7e9ec'}
TITLES={'strict':'Median and worst','median':'Median only'}


def label(q):
    if q.q is None:
        return {'memory limit':'Memory','model only':'Model only','standard only':'Standard only','neither':'Neither'}[q.verdict]
    return {'tie':'Tie','model':'Model','standard':'Standard'}[q.verdict]


def overview(ps,rule,folder):
    items=entries(ps)
    fig=plt.figure(figsize=(17.2,10.0))
    ax=fig.add_axes([.214,.215,.75,.545])
    fig.text(.04,.93,'Which method is faster before returning the final grid?',fontsize=24,weight='bold')
    fig.text(.04,.869,f"{TITLES[rule]} ≤ {A10['target']*100:g}%   /   {A10['dev']} development and {A10['test']} evaluation cases   /   one H200 per comparison",
             fontsize=16,color=GREY)
    ax.set_xlim(0,6.25)
    ax.set_ylim(len(items),0)
    ax.set_axis_off()
    for s,sel in enumerate(SELECTIONS):
        base=s*3.25
        ax.text(base+1.5,-.84,['Blind choice','Oracle on the evaluation cases'][s],
                ha='center',size=17,weight='bold')
        for i,b in enumerate(BATCHES):
            ax.text(base+i+.5,-.20,'Single' if b==1 else f'Batch {b}',size=15,ha='center')
        for j,(p,k) in enumerate(items):
            if not s:
                ax.text(-.14,j+.5,p.name_for(k),va='center',ha='right',fontsize=15,weight='bold')
            for i,b in enumerate(BATCHES):
                v=p.compare(k,rule,sel,b)
                x=base+i
                ax.add_patch(Rectangle((x+.014,j+.03),.972,.94,facecolor=PALETTE[v.verdict]))
                ink='white' if v.verdict in ('model','standard') else INK
                ax.text(x+.5,j+(.33 if v.q else .5),label(v),ha='center',va='center',
                        fontsize=14 if v.q else 13.5,weight='bold',color=ink)
                if v.q:
                    ax.text(x+.5,j+.704,f'{v.q:.3f}×',ha='center',va='center',fontsize=14,color=ink)
    fig.text(.04,.146,'Each ratio divides standard time by model time per query. A timing tie uses the observed repeat spread.',size=14)
    fig.text(.04,.098,'“Only” names the sole method meeting the accuracy rule. “Neither” means both missed. No ratio is shown in these cases.',size=14,color=GREY)
    fig.text(.04,.050,'Batch sizes keep the single-query choices fixed. Memory marks a projected limit. Errors are sampled. Oracle choices are optimistic.',size=13.5,color=GREY)
    done(fig,folder,'a10-'+rule)


def detail(p,k,folder):
    fig=plt.figure(figsize=(18.8,10.4))
    base=p.compare(k)
    fig.text(.05,.929,base.label+'   /   How batching changes time per query',weight='bold',size=23)
    fig.text(.05,.868,f"Median and worst ≤ {A10['target']*100:g}%   /   {A10['dev']} development and {A10['test']} evaluation cases   /   common grid side {p.K}   /   requested side {p.n}   /   one H200",size=15,color=GREY)
    fig.text(.05,.79,'Time to the common grid',weight='bold',size=17)
    fig.text(.60,.79,'Milliseconds',weight='bold',size=15)
    fig.text(.72,.79,'Median / worst',weight='bold',size=15)
    fig.text(.90,.79,'Output ms',weight='bold',size=15)
    ax=fig.add_axes([.225,.19,.35,.56])
    info=fig.add_axes([.60,.19,.38,.56])
    info.set_axis_off()
    coords=[]
    for si,sel in enumerate(SELECTIONS):
        for i,B in enumerate(BATCHES):
            q=p.compare(k,'strict',sel,B)
            coords.append((si*3.35+i,sel,B,q))
    positive=[v for _,_,_,q in coords for v in q.t if v]
    lo=min(positive,default=.5)*.5
    hi=max(positive,default=2)*1.42
    ax.set_xscale('log')
    ax.set_xlim(lo,hi)
    ax.set_ylim(5.9,-.55)
    info.set_ylim(5.9,-.55)
    info.set_xlim(0,1)
    ax.set_xlabel('Milliseconds per query, log scale',labelpad=10)
    ax.set_yticks([])
    ax.grid(axis='x',color=PALE,which='both')
    ax.axhline(2.675,color=PALE)
    info.axhline(2.675,color=PALE)
    for y,sel,B,v in coords:
        ax.text(-.51,y,'Blind' if sel=='blind' else 'Oracle',transform=ax.get_yaxis_transform(),va='center',weight='bold',fontsize=14)
        ax.text(-.29,y,'Single' if B==1 else f'Batch {B}',transform=ax.get_yaxis_transform(),va='center',fontsize=14)
        for i,r in enumerate(v.rows):
            z=y+(.192 if i else -.192)
            color=STD if i else MODEL
            if not r:
                info.text(.0,z,v.reason(i),va='center',size=13,color=GREY)
                continue
            t=ms(r,'core')
            ax.barh(z,t-lo,left=lo,height=.31,color=color)
            info.text(0,z,f'{t:.4g}',va='center',size=14,color=color,weight='bold')
            e=f"{100*r['error']:.4g}% / {100*worst(r):.4g}%" if r['accepted'] else 'rejected'
            info.text(.32,z,e,va='center',size=13,color=INK if v.ok[i] else MISS)
            info.text(.80,z,f"{ms(r,'output'):.4g}" if B==1 else '—',va='center',size=13,color=GREY)
    fig.legend(handles=[Patch(color=MODEL,label='Model'),Patch(color=STD,label='Standard solver')],loc='lower left',
               bbox_to_anchor=(.041,.067),frameon=False,ncol=2,fontsize=14)
    fig.text(.41,.092,'Red marks an accuracy miss. The oracle selects on evaluation data.',fontsize=14,color=GREY)
    fig.text(.05,.037,'Output is the identical final interpolation, timed separately on single queries. Batched fields are scored after the same operation outside the batch clock.',size=13.5,color=GREY)
    done(fig,folder,'a10-'+p.tag+'-'+k.lower())


def render(panels,folder):
    folder.mkdir(exist_ok=True,parents=True)
    for rule in TITLES:
        overview(panels,rule,folder)
    for p,k in entries(panels):
        detail(p,k,folder)
