"""Inference from a single H200 within each row. No absolute cross-job ratios."""
from figures import save,plt
from report import read
import numpy as np
from matplotlib.ticker import FuncFormatter

def plot():
    cells=read('checks/sites_stats.json')['cells']
    fig,(left,mid,right)=plt.subplots(1,3,figsize=(16.2,10.3),gridspec_kw={'width_ratios':[1,1.25,1.25]})
    fig.subplots_adjust(left=.112,right=.98,wspace=.14,top=.815,bottom=.18)
    fig.suptitle('Does sampling fewer positions speed up dense output?',fontsize=23,y=.976,fontweight='bold')
    fig.text(.51,.896,'H200   •   Ratios compare passing solvers in the same job   •   Above 1× favors the factor model',ha='center',fontsize=15)
    labels=[]
    for i,(k,z) in enumerate(cells.items()):
        fresh=k.startswith('R')
        k=k[-3:]
        p=int(k[0])
        labels.append(f"{2*p}"+("R" if fresh else "D")+f"   n={k[1:]}")
        r=read(('runs/yRT' if fresh else 'runs/yT')+k+'/output/result.json')
        src=r['mesh'][0]**p
        d=z['dense']
        sampled=next((q[0][3]**p for q in r['freeze']['picks'] if q[0][0]=='Sample'),None)
        if sampled is not None:
            left.barh(i,1,color='#dae5ed',height=.53)
            left.barh(i,sampled/src,color='#11766c',height=.53)
            left.text(.02,i,f'{sampled:,} / {src:,}',ha='left',va='center',fontsize=13,color='#183852',fontweight='bold',bbox=dict(fc='white',alpha=.93,ec='none',pad=2))
        for ax,g in ((mid,d['1']),(right,d['0'])):
            for kind,c,dy in [('Full','#315685',-.17),('Sample','#007268',.17)]:
                if kind not in g or 'ratio' not in g[kind]:
                    miss=min((q['peak'] for q in r['times'].values() if q['spec'][0]==kind and q['mode']=='dense'),default=None)
                    ax.text(.05,i+dy,f'Miss · {miss:.2%}' if miss else 'Miss',transform=ax.get_yaxis_transform(),color=c,va='center',fontsize=11)
                    continue
                q=g[kind];y=i+dy;x=q['ratio']
                ax.plot(q['ci'],[y,y],lw=2.6,c=c)
                ax.scatter([x],[y],color=c,s=52,marker='o' if kind=='Full' else 'D',zorder=4)
                ax.annotate(f"{x:.2f}×  ·  {q['peak']:.2%}",(max(x,q['ci'][1]),y),xytext=(9,0),textcoords='offset points',ha='left',va='center',fontsize=11.6,color=c,fontweight='bold')
    for ax,t in zip((left,mid,right),['Nonlinear sites used','Single-query speedup','Best throughput speedup']):
        ax.set_title(t,fontsize=16)
        ax.set_ylim(len(labels)-.5,-.5)
        ax.set_yticks(range(len(labels)),labels if ax==left else ['']*len(labels))
        for i in range(1,len(labels)):
            ax.axhline(i-.5,color='#c9d4db',lw=1.7 if labels[i][:2]!=labels[i-1][:2] else .45)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=10)
        if ax==left:
            ax.set_xlim(0,1)
            ax.set_xticks([0,.5,1],['0%','50%','100%'])
            ax.set_xlabel('Fraction of training positions')
        else:
            ax.set_xscale('log')
            low,high=ax.get_xlim()
            low=min(.82,low)
            ax.set_xlim(low,high*(high/low)**.6)
            ax.axvline(1,color='#8193a0',linestyle='--',zorder=0)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}×'))
            ax.set_xlabel('Grid time / factor time')
            ax.grid(axis='x',alpha=.12)
    fig.text(.18,.066,'●  All sites',color='#315685',weight='bold')
    fig.text(.305,.066,'◆  Sampled',color='#007268',weight='bold')
    fig.text(.45,.066,'Worst error and 95% intervals   •   R = separate repeat',fontsize=13)
    save(fig,'sites')

if __name__=='__main__':plot()
