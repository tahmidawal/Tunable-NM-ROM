"""A7 plots. Each time comparison uses the same job and GPU."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
import numpy as np
from figures import done,num,axis,INK,GREY,PALE
from freshstats import A7,RULES,RULE,LABEL,entries,ms,worst
from analyze import valid_split

MODEL='#006f73'
STD='#b35020'
BLUE='#255da0'
MISS='#a52b41'
COLORS={'model':'#08716d','standard':'#b65526','tie':'#ccdef4',
        'model only':'#d6edeb','standard only':'#f9e0ca','neither':'#efe7ed'}


def tag(p,k,rule,fb):
    prefix=[] if p.study=='A7' else [p.study.lower()]
    return '-'.join(prefix+[p.tag,k.lower(),rule,'fallback' if fb else 'blind'])


def note(pair):
    return ' ‡' if any(pair.replaced) else ''


def tile(ax,x,y,w,h,pair,s,leading=False):
    color=COLORS[pair.result]
    ink='white' if pair.result in ('model','standard') else INK
    ax.add_patch(Rectangle((x+.014,y+.03),w-.028,h-.06,facecolor=color))
    flag={'neither':'neither','model only':'M only','standard only':'S only'}
    value=f'{pair.q:.3f}×' if pair.q else flag[pair.result]
    ax.text(x+w/2,y+.31*h,s,va='center',ha='center',color=ink,fontsize=13)
    ax.text(x+w/2,y+.69*h,value,va='center',ha='center',color=ink,weight='bold',
            fontsize=16 if leading else 14)


def overview(panels,rule,fb,folder):
    items=entries(panels)
    cols=max(len(p.sides) for p in panels)
    fig=plt.figure(figsize=(19,10.4))
    ax=fig.add_axes([.195,.205,.785,.545])
    ax.set_xlim(0,cols+1.85)
    ax.set_ylim(len(items),0)
    ax.set_axis_off()
    title='Which method reaches the common grid sooner?'
    fig.text(.04,.93,title,weight='bold',size=24)
    prefix='Optimistic replacements' if fb else f"Historical A7 · {A7['dev']} development cases"
    fig.text(.04,.871,f"{prefix}   /   Target {RULE[rule].lower()} ≤ {100*A7['target']:g}%   /   standard time divided by model time   /   one H200 per comparison",color=GREY,size=16)
    for i,(p,k) in enumerate(items):
        a=p.pair(k,rule,fb)
        ax.text(-.12,i+.5,a.label,ha='right',va='center',size=15,weight='bold')
        tile(ax,0,i,1.55,1,a,f'K = {p.K}',True)
        for j,pair in enumerate(p.ladder(k,rule,fb)):
            tile(ax,1.85+j,i,1,1,pair,p.label(pair.n))
    ax.text(.77,-.22,'Before output',ha='center',size=15,weight='bold')
    ax.text(1.88,-.22,'Full time by requested side n   ·   repeated deliveries of the same selected settings',size=15,weight='bold')
    ax.axvline(1.70,color=PALE,lw=2)
    labels=['Model faster','Standard faster','Timing tie','Only model passes','Only standard passes','Neither passes']
    fig.legend(handles=[Patch(color=b,label=s) for s,b in zip(labels,COLORS.values())],loc='center',
               bbox_to_anchor=(.5,.14),ncol=6,frameon=False,fontsize=14)
    fig.text(.04,.074,'Ratios require both methods to pass. Ties use the measured spread of repeated queries. Errors are sampled.',size=14,color=GREY)
    fig.text(.04,.035,'† No finer reference.   ! Reference disagreement above the warning threshold.   ‡ Choice changed after evaluation.',size=13,color=GREY)
    done(fig,folder,('overview' if rule=='median' else 'strict-overview')+('-fallback' if fb else ''))


def err(r):
    if not r:
        return '—'
    if not r['accepted']:
        return 'failed'
    return f"{100*r['error']:.3g}% / {100*worst(r):.3g}%"


def scale(p,k,rule,fb,folder):
    base=p.pair(k,rule,fb)
    ladder=p.ladder(k,rule,fb)
    x=np.arange(len(ladder))
    fig=plt.figure(figsize=(19.5,11.6))
    ax=fig.add_axes([.079,.41,.258,.365])
    bx=fig.add_axes([.427,.41,.55,.365])
    state='Optimistic replacement' if fb else 'Blind evaluation'
    if p.study!='A7':
        state=p.study+' menu check   /   '+('Optimistic replacement' if fb else 'Development choice')
    fig.text(.05,.932,base.label+'   /   '+state+'   /   Target '+RULE[rule].lower()+f" ≤ {100*A7['target']:g}%",size=24,weight='bold')
    fig.text(.05,.878,f"Historical {p.study}   ·   {A7['dev']} development cases   ·   one H200   ·   median ms per query   ·   both methods pay for the same output operation from side {p.K}",size=15,color=GREY)
    fig.text(.055,.824,'Work before output',size=17,weight='bold')
    fig.text(.40,.824,'How much time goes to returning the requested grid?',size=17,weight='bold')
    a,b=base.a,base.b
    flags=[' ‡' if v else '' for v in base.replaced]
    labels=['Encode','Solve','Bank','Convert','Solve','Convert']
    vals=[ms(a,s) if a and valid_split(a) else None for s in ('encode','solve','bank')]+[
          ms(a,'convert'),ms(b,'native'),ms(b,'convert')]
    pos=np.array([0,1,2,3,4.55,5.55])
    positive=[v for v in vals if v and v>0]
    axis(ax,min(positive)*.41,max(positive)*2.2)
    for i,(u,t) in enumerate(zip(pos,vals)):
        color=MODEL if i<4 else STD
        if t:
            ax.bar(u,t,.76,color=color)
            ax.annotate(f'{t:.3g}',(u,t),xytext=(0,6),textcoords='offset points',ha='center',size=12)
        else:
            ax.text(u,.08,'same' if t==0 else '—',ha='center',transform=ax.get_xaxis_transform(),size=11)
    ax.set_xticks(pos,labels,rotation=34,ha='right',fontsize=12)
    ax.set_ylabel('Stage time (ms, log scale)')
    ax.text(.302,-.244,'Model'+flags[0],color=MODEL,ha='center',transform=ax.transAxes,weight='bold')
    std=LABEL[b['method']] if b else 'Standard'
    ax.text(.816,-.244,std+flags[1],color=STD,ha='center',transform=ax.transAxes,weight='bold')
    ax.text(.5,-.343,f'Measured at n = {p.anchor}',color=GREY,ha='center',transform=ax.transAxes,size=13)
    times=[ms(r,s) for q in ladder for r in (q.a,q.b) if r and r['accepted']
           for s in ('total','output','core') if ms(r,s)]
    if times:
        axis(bx,min(times)*.43,max(times)*2.1)
    for i,(attr,label,color,light) in enumerate([('a','Model','#005c5d','#64bbb6'),('b','Standard','#a24a20','#eeae74')]):
        rows=[getattr(q,attr) for q in ladder]
        def v(s):
            return [ms(r,s) if r and r['accepted'] and ms(r,s) else np.nan for r in rows]
        shift=(2*i-1)*.12
        bx.bar(x+shift,v('output'),.21,color=light,label=label+' output')
        bx.plot(x+shift,v('core'),'--',color=color,lw=1.8,label=label+' before output')
        bx.plot(x+shift,v('total'),color=color,marker='o' if not i else 'D',lw=2.25,ms=8,
                mec='white',mew=.8,label=label+' total')
    bx.set_xticks(x,[p.label(n)+'\n'+num(n**p.d) for n in p.sides],fontsize=12)
    bx.set_xlim(-.5,len(x)-.5)
    bx.set_ylabel('Time (ms, log scale)')
    bx.legend(loc='upper center',ncol=3,frameon=False,fontsize=12,bbox_to_anchor=(.5,-.152),columnspacing=1.1)
    fig.text(.415,.387,'Side n\nGrid count',ha='right',va='center',size=11)
    tab=fig.add_axes([.205,.104,.772,.106])
    tab.set_axis_off()
    tab.set_xlim(-.5,len(x)-.5)
    tab.set_ylim(3,0)
    fig.text(.046,.223,'Sampled error, median / worst',size=15,weight='bold')
    for i in range(3):
        tab.axhspan(i,i+1,color='#eff4f6' if i!=1 else 'white')
        tab.text(-.59,i+.5,['Output side','Model'+flags[0],std+flags[1]][i],ha='right',va='center',weight='bold',size=13)
        for j,q in enumerate(ladder):
            value=[p.label(q.n),err(q.a),err(q.b)][i]
            ok=[True,q.a_ok,q.b_ok][i]
            tab.text(j,i+.5,value,ha='center',va='center',size=12.3,color=INK if ok else MISS)
    fig.text(.045,.055,'Convert includes work to reach the common grid. Same means no conversion. Red means the active gate failed. ‡ Evaluation-informed replacement.',color=GREY,size=13)
    fig.text(.045,.023,'† No finer reference.   ! Large reference disagreement.   Sampled errors are provisional. Zero-cost output identities have no bar.',color=GREY,size=13)
    done(fig,folder,tag(p,k,rule,fb))


def snapshots(p,folder):
    names=p.models+['Standard']
    sides=p.sides[-3:] if p.d==3 else [64,160,288] if p.d==4 else [1024,4096,32768]
    fig,axs=plt.subplots(1,3,figsize=(19,9.3))
    fig.subplots_adjust(left=.072,right=.975,bottom=.17,top=.744,wspace=.225)
    fig.text(.05,.913,p.name+'   /   blind median selection',size=23,weight='bold')
    fig.text(.05,.842,f"Historical {p.study}   ·   {A7['dev']} development cases   ·   total query time on one H200. Labels show median / worst error. Each panel uses its own linear scale.",color=GREY,size=15)
    for ax,n in zip(axs,sides):
        ax.set_title('n = '+p.label(n)+'   ·   '+num(n**p.d)+' points',size=16,pad=13)
        heights=[]
        labels=[]
        for i,k in enumerate(names):
            r=p.row(k,'median',False,n)
            labels.append(LABEL[r['method']] if r else k)
            if not r or not r['accepted']:
                continue
            core=ms(r,'core')
            total=ms(r)
            heights.append(total)
            ax.bar(i,core,.64,color=STD if k=='Standard' else MODEL)
            ax.bar(i,total-core,.64,bottom=core,color='#bdd1df')
            ax.annotate(err(r).replace(' / ','\n'),(i,total),ha='center',xytext=(0,8),textcoords='offset points',
                        size=13,weight='bold',color=INK if r['qualifies'] and p.rank[k]['median']['order'] else MISS)
        ax.set_ylim(0,max(heights,default=1)*1.28)
        ax.set_xticks(range(len(names)),labels)
        ax.grid(axis='y',color=PALE)
        ax.set_ylabel('Time (ms)')
    fig.text(.05,.055,'Dark bars show work before output. The light segment is the remainder of the median total. † No finer reference. Red indicates a median miss.',color=GREY,size=13)
    done(fig,folder,p.tag+'-snapshots')


def render7(panels,folder):
    folder.mkdir(exist_ok=True,parents=True)
    for rule in RULES:
        for fb in [False,True]:
            overview(panels,rule,fb,folder)
            for p,k in entries(panels):
                if not fb or p.distinguish(k,rule,True):
                    scale(p,k,rule,fb,folder)
    for p in panels:
        snapshots(p,folder)
