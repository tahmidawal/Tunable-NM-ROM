"""Regenerate the slide figures using the audited JSON only."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from report import names

plt.rcParams.update({'font.size':14,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlepad':16,'figure.facecolor':'white',
                     'savefig.facecolor':'white','axes.facecolor':'white'})
OUT=Path('figures')
OUT.mkdir(exist_ok=True)
colors=['#e19a27','#23588c','#68b8af']
palette=dict(FD8='#9d3d71',FFT='#b34725',Delta='#4c502e',Lin2='#7143ad',Lin4='#1a202c')
labels=dict(FD8='Finite differences',FFT='Spectral',Delta='Perturbation FFT',Lin2='Linear, order 2',Lin4='Linear, order 4')


def save(fig,key):
    fig.savefig(OUT/(key+'.png'),dpi=200,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


def accuracy():
    fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
    for k,c in zip(names,['#205987','#b04e28','#057565']):
        data=json.loads(Path('checks/a'+k+'.json').read_text())['summary']['grids']
        x=[int(n) for n in data]
        ax.plot(x,[100*g['worst'][0] for g in data.values()],marker='o',lw=3,color=c,label=names[k])
    target=json.loads(Path('report_config.json').read_text())['target']*100
    ax.axhline(target,ls='--',color='#8a2638',lw=2)
    ax.text(x[-1],target+.024,f'{target:g}% target',ha='right',color='#8a2638')
    ax.set(xticks=x,ylim=(0,target*1.14),xlabel='Points per axis',ylabel='Worst perturbation error (%)',
           title='All three families stay below the error target')
    ax.legend(ncols=3,loc='center',frameon=False)
    ax.grid(axis='y',alpha=.17)
    save(fig,'accuracy')


def steps(ax,x,ms):
    base=np.zeros(len(x))
    for i,(c,label) in enumerate(zip(colors,['Encode','Solve','Decode'])):
        ax.bar(x,ms[:,i+1],bottom=base,color=c,label=label,width=.66)
        base+=ms[:,i+1]


def comparisons():
    panels=json.loads(Path('checks/matched.json').read_text())['panels']
    for k,items in panels.items():
        fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
        x=np.arange(len(items))
        stages=np.array([v['cells'][v['bank']]['ms'] for v in items.values()])
        steps(ax,x,stages)
        for method,c in palette.items():
            key=method+'_all'
            if key not in next(iter(items.values()))['matches']: continue
            y=[v['cells'].get(v['matches'][key]['winner'],{'ms':[np.nan]})['ms'][0] for v in items.values()]
            if np.any(np.isfinite(y)):
                ax.plot(x,y,color=c,lw=2.4,marker='o',ms=6,label=labels[method])
        ax.set(xticks=x,xticklabels=list(items),xlabel='Points per output axis',ylabel='Complete query (ms)',
               title=names[k]+'  ·  Cost of returning all frames within the error target',ylim=(0,None))
        ax.grid(axis='y',alpha=.15)
        ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
        save(fig,'match'+k)


if __name__=='__main__':
    accuracy()
    if Path('checks/matched.json').exists(): comparisons()
