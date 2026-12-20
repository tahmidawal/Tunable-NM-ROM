"""Paired nonlinear services, one checked H200 allocation per chart."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from figures import save
from report_warm import LABELS,TITLES
from match_warm import COSTS

PALETTE={'FFT':'#a63b19','Delta':'#426629','Real':'#843b90','Rank':'#087484','RankHi':'#ae6c00'}
STAGES={'Init':'#c6d8e4','Advance':'#6094bd','Output':'#66b8a5','Bank total':'#15354c'}


def draw(n,panels,target):
    fig=plt.figure(figsize=(16.4,10.4))
    grid=fig.add_gridspec(2,2,left=.113,right=.985,top=.785,bottom=.025,
                          height_ratios=[1.63,1],wspace=.28,hspace=.30)
    fig.suptitle(f'Nonlinear counterstreams at {n} points per axis',y=.99,fontsize=23,weight='bold')
    x=np.arange(len(panels),dtype=float)
    labels=[d+'D' for d in panels]
    series=list(panels.values())
    bank=[p['cells'][p['banks']['Tensor']] for p in series]
    handles={}
    present=set()
    for col,cost in enumerate(COSTS):
        ax=fig.add_subplot(grid[0,col])
        notes=fig.add_subplot(grid[1,col])
        notes.set_axis_off()
        stages=[1,2]+([3] if cost=='dense' else [])+[0]
        values=np.array([z[cost] for z in bank])
        for j,i in enumerate(stages):
            title={0:'Bank total',1:'Init',2:'Advance',3:'Output'}[i]
            handles[title]=ax.bar(x+.139*(j-(len(stages)-1)/2),values[:,i],width=.119,
                                  color=STAGES[title],label=title,zorder=2)
        error=[('Tensor bank',STAGES['Bank total'],bank)]
        low,high=values[:,stages].min(),values[:,stages].max()
        for k,(arm,c) in enumerate(PALETTE.items()):
            cells=[]
            for panel in series:
                entry=panel['matches'][cost].get(arm+'_all')
                cells.append(panel['cells'].get(entry['key']) if entry else None)
            y=np.array([z[cost][0] if z else np.nan for z in cells])
            if np.isnan(y).all(): continue
            low=min(low,np.nanmin(y))
            high=max(high,np.nanmax(y))
            shown=LABELS[arm]
            present.add(arm)
            handles[shown],=ax.plot(x+{'Delta':.031,'FFT':-.031}.get(arm,0),y,linestyle='--' if arm=='Delta' else '-',marker=['o','s','^','D','P'][k],lw=2.7,markersize=9,c=c,
                                    markeredgecolor='white',markeredgewidth=1,label=shown,zorder=4)
            error.append((shown,c,cells))
        ax.set_title(TITLES[cost],fontsize=18)
        ax.set_yscale('log')
        ax.set_xlim(-.5,x[-1]+.5)
        ax.set_ylim(.5*low,2.2*high)
        ax.set_xticks(x,labels,fontsize=15)
        ax.set_ylabel('Milliseconds  ·  log scale',fontsize=14)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda u,_:f'{u:g}'))
        ax.grid(axis='y',alpha=.24)
        notes.set(xlim=ax.get_xlim(),ylim=(-.6,6.8))
        notes.text(-.49,6.49,'Worst test error',weight='bold',ha='left',fontsize=13)
        for j,title in enumerate(labels):
            notes.text(j,5.56,title,fontsize=13,weight='bold',ha='center')
        for i,(name,color,cells) in enumerate(error):
            notes.text(-.315,4.62-i*.96,name,color=color,fontsize=12,ha='right',va='center',weight='bold')
            for j,z in enumerate(cells):
                notes.text(j,4.62-i*.96,f"{z['worst']:.3%}" if z else '—',fontsize=13,
                           ha='center',va='center',color=color)
    order=list(STAGES)+[LABELS[m] for m in PALETTE if m in present]
    fig.legend([handles[k] for k in order],order,ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,.952),
               fontsize=14,columnspacing=1.6,handlelength=1.7)
    fig.text(.5,.005,f"Only passing points are plotted. Each line selects its fastest source under {target:.0%} worst error. "
             "H200, same cases across services.",fontsize=13,ha='center',color='#3d4651')
    save(fig,'warm-'+str(n))


if __name__=='__main__' and Path('checks/warm.json').exists():
    doc=json.loads(Path('checks/warm.json').read_text())
    for side,data in doc['panels'].items(): draw(side,data,doc['target'])
