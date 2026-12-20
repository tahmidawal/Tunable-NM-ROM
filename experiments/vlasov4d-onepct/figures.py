"""Regenerate the slide figures using the audited JSON only."""
import json
from pathlib import Path
from io import BytesIO
import sys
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
labels=dict(FD8='FFT stencil',FFT='Spectral',Delta='Perturbation FFT',Lin2='Linear, order 2',Lin4='Linear, order 4')


def save(fig,key):
    target=OUT/(key+'.png')
    data=BytesIO()
    fig.savefig(data,format='png',dpi=200,bbox_inches='tight',pad_inches=.16)
    if '--check' in sys.argv:
        assert target.read_bytes()==data.getvalue(), target
    else:
        target.write_bytes(data.getvalue())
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



def snapshots():
    panels=json.loads(Path('checks/matched.json').read_text())['panels']
    for k,items in panels.items():
        n=list(items)[-1]
        p=items[n]
        fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
        for i,method in enumerate(['Bank']+list(palette)):
            if method=='Bank':
                tag=p['bank']
            else:
                tag=p['matches'].get(method+'_all',{}).get('winner')
            if not tag: continue
            cell=p['cells'][tag]
            ms=cell['ms'][0]
            ax.barh(method,ms,color=palette.get(method,colors[1]),height=.62)
            ax.annotate(f" {ms:.3g} ms  ·  {100*cell['worst']:.3g}%",(ms,method),va='center')
        ax.set_xlim(0,ax.get_xlim()[1]*1.44)
        ax.set(title=f"{names[k]} at {n} per axis  ·  Time and worst error",xlabel='Complete query for qualifying methods (ms)')
        save(fig,'fixed'+k)


def dimension():
    data=json.loads(Path('checks/cL.json').read_text())['summary']
    if not all(x['qualified'] for x in data.values()): return
    dims=list(data)
    sizes=list(data[dims[0]]['grids'])
    for flip in (False,True):
        row,col=(dims,sizes) if flip else (sizes,dims)
        fig,axes=plt.subplots(1,len(row),figsize=(15,5.7),layout='constrained',sharey=True)
        x=np.arange(len(col))
        handles={}
        for ax,v in zip(axes,row):
            cells=[data[v]['grids'][w] if flip else data[w]['grids'][v] for w in col]
            steps(ax,x,np.array([p['cells'][p['bank']]['ms'] for p in cells]))
            for method,c in palette.items():
                y=[p['cells'].get(p['matches'][method+'_all']['winner'],{'ms':[np.nan]})['ms'][0] for p in cells]
                if np.any(np.isfinite(y)): ax.plot(x,y,marker='o',color=c,lw=2.4,ms=7,label=labels[method])
            handles.update({label:artist for artist,label in zip(*ax.get_legend_handles_labels())})
            ax.set(xticks=x,xticklabels=col,title=f'{v} dimensions' if flip else f'{v} points per axis',
                   xlabel='Points per axis' if flip else 'Dimensions',yscale='log')
            ax.grid(axis='y',alpha=.2)
            ax.set_ylim(bottom=.05)
        axes[0].set_ylabel('Query time (ms, log scale)')
        axes[-1].legend(handles.values(),handles.keys(),loc='center left',bbox_to_anchor=(1,.5),frameon=False,fontsize=12)
        fig.suptitle('Landau waves  ·  Time at the shared accuracy target',weight='bold')
        save(fig,'side' if flip else 'dimension')


if __name__=='__main__':
    accuracy()
    if Path('checks/matched.json').exists():
        comparisons()
        snapshots()
    if Path('checks/cL.json').exists(): dimension()
