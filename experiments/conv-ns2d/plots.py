"""Deterministic small multiples of the six measured ladders. Inputs from fits.json only."""
from io import BytesIO
from pathlib import Path
import os

import numpy as np
os.environ['MPLCONFIGDIR'] = str(Path(__file__).resolve().parent/'.mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator,FuncFormatter


def chart(F):
    C = F['config']
    widths = C['widths']
    ink,slate = '#102d43','#476474'
    colors = ['#00766c','#b34618','#345fab','#8d508d']
    fig,axes = plt.subplots(3,2,figsize=(12,11.6),dpi=130)
    fig.subplots_adjust(left=.095,right=.967,top=.93,bottom=.075,hspace=.78,wspace=.28)
    fig.patch.set_facecolor('white')
    def panel(i,title,xlabel,ylabel,x,series,factor=1,logx=True):
        ax = axes.flat[i-1]
        ax.set_yscale('log')
        if logx:
            ax.set_xscale('log')
        for idx,(label,rec) in enumerate(series):
            if not rec['median']:
                continue
            y = factor*np.array(rec['median'])
            low,high = factor*np.array(rec['median_ci'])
            assert len(y)==len(x) and (y>0).all()
            ax.fill_between(x,low,high,color=colors[idx],alpha=.11,lw=0)
            ax.plot(x,y,label=label,color=colors[idx],lw=2,marker=['o','s','^','D'][idx],ms=5,
                    markeredgecolor='white',markeredgewidth=.6)
            if i==3:
                bad = ~np.array(rec['used'])
                ax.scatter(np.asarray(x)[bad],y[bad],color='white',edgecolor=colors[idx],s=24,zorder=8)
        ax.set_title(f'Q{i}   {title}',fontsize=13,weight='bold',loc='left',color=ink,pad=32)
        ax.set_xlabel(xlabel,color=slate)
        ax.set_ylabel(ylabel,color=slate)
        ax.set_xticks(x,labels=[str(v) for v in x])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis='both',labelsize=9,colors=slate,length=0,pad=6)
        ax.grid(which='major',color='#dbe4e8',lw=.65)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.margins(x=.06,y=.15)
        lo,hi = ax.get_ylim()
        step = max(1,int(np.ceil(np.log10(hi/lo)/5)))
        ticks = [10.**p for p in range(int(np.ceil(np.log10(lo))),int(np.floor(np.log10(hi)))+1,step)]
        if len(ticks)<3:
            ticks = [v*10.**p for p in range(-20,10) for v in [1,2,5] if lo<v*10.**p<hi]
        if len(ticks)<2:
            ticks = np.geomspace(lo,hi,4)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:.3g}'))
        ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.0),ncol=len(series),frameon=False,fontsize=9,
                  columnspacing=1.,handlelength=1.6,handletextpad=.45,labelcolor=ink,borderaxespad=0)
    panel(1,'Spectral decay','Largest retained frequency per axis','Relative error',F['q1']['space']['cutoff'],
          [('CN/AB',F['q1']['space'])],logx=False)
    panel(2,'Output mesh','Nodes per side','Relative error (%)',C['meshes'],
          [(f'LSPG {r}',F['q2'][f'{r}/LSPG']) for r in widths],100)
    panel(3,'Time refinement','Steps in coarser rollout','Self-distance',C['steps'][:-1],
          [(f'{m} {widths[-1]} tight',F['q3'][f'{widths[-1]}/{m}/tight']) for m in ['GAL','LSPG']])
    panel(4,'Width floor','Bank width','Relative error (%)',widths,
          [(m,F['q4'][m]) for m in ['GAL','LSPG']],100)
    costs = F['q5']
    panel(5,'Warm queries','Nodes per side','Time (ms)',C['meshes'],
          [('Spectral',costs['PS/mesh']['stages']['total'])]+
          [(label,costs['model/mesh']['stages'][key]) for label,key in
           [('Model','total'),('Evolve','evolve'),('Decode','decode')]],1000)
    panel(6,'Off-mesh integration','Quadrature points','Distance to finest',[q*q for q in F['quadrature'][:-1]],
          [(f'LSPG {r}',F['q6'][str(r)]) for r in widths])
    fig.text(.095,.017,'Medians with case-bootstrap intervals. Hollow time-refinement markers indicate unqualified pairs.',
             color=slate,fontsize=10)
    buf = BytesIO()
    fig.savefig(buf,format='png',metadata={'Software':'conv-ns2d'})
    plt.close(fig)
    return buf.getvalue()
