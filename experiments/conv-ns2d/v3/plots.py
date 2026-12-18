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
    c = F['config']
    w = c['widths']
    navy,teal,gold,lilac = '#14365A','#007F78','#B85614','#82549C'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#cfdae2',
                        'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
                        'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':11,
                        'axes.spines.right':False,'axes.spines.top':False})
    fig,grid = plt.subplots(2,3,figsize=(13.5,7.1),dpi=145)
    fig.subplots_adjust(left=.067,right=.984,bottom=.1,top=.828,wspace=.31,hspace=.53)
    fig.text(.07,.95,'Double shear layer   /   accuracy and computational cost',fontsize=16,weight='bold')
    fig.text(.07,.906,'Case medians with paired bootstrap intervals. Filled dots on timing curves mark the fitted throughput range.',fontsize=10)
    def series(ax,x,a,name,color,scale=1.):
        if not a['median']: return
        y = np.asarray(a['median'])*scale
        lo,hi = np.asarray(a['median_ci'])*scale
        ax.plot(x,y,'o-',color=color,label=name,lw=1.7,ms=4)
        ax.fill_between(x,lo,hi,color=color,alpha=.12,lw=0)
    def ticks(ax,x):
        ax.set_xticks(x,labels=list(map(str,x)))
        ax.xaxis.set_minor_locator(NullLocator())
    axes = grid.ravel()
    labels = [('A   Spectral decay','Retained cutoff','Relative error'),('B   Reduced time refinement','Steps before time refinement','Trajectory distance'),
              ('C   Error by bank width','Width','Tight error (%)'),('D   Grid scaling','Side length','Query time (ms)'),
              ('E   Accuracy-matched cost','Width','Classical / model time'),('F   Off-mesh quadrature','Transverse points','Distance to finest rule')]
    for ax,(title,x,y) in zip(axes,labels):
        ax.set(title=title,xlabel=x,ylabel=y)
        ax.grid(True,axis='y',color='#e0e7eb',lw=.7)
        ax.set_axisbelow(True)
        ax.set_yscale('log')
    d = F['q1']['space']
    series(axes[0],d['cutoff'],d,'PS',navy)
    ticks(axes[0],[d["cutoff"][i] for i in (0,1,2,5,6,7,8,9)])
    for m,color in [('GAL',teal),('LSPG',gold)]:
        series(axes[1],c['steps'][:-1],F['q3'][f"{c['cost_width']}/{m}/tight"],m,color)
        series(axes[2],w,F['q4'][m],m,color,100)
    axes[1].set_title(f"B   Time refinement, width {c['cost_width']}")
    axes[1].set_xscale('log')
    ticks(axes[1],c['steps'][:-1])
    series(axes[2],w,F['extension']['projection'],'Best projection',lilac,100)
    axes[2].set_yscale('linear')
    ticks(axes[2],w)
    ax=axes[3]
    ax.set_xscale('log')
    for kind,stage,label,color in [('PS','total','Spectral',navy),('model','total','Model',gold),('model','decode','Decode',teal)]:
        p=F['q5'][kind+'/mesh']
        a=p['stages'][stage]
        x=np.array(p['grid'])
        y=np.array(a['median'])*1000
        ax.plot(x,y,'o-',label=label,color=color,ms=4,lw=1.6,mfc='white')
        sel=np.isin(x,a['region']) if a['fit'] else np.zeros_like(x,dtype=bool)
        ax.scatter(x[sel],y[sel],s=17,color=color,zorder=4)
        ax.fill_between(x,*(np.asarray(a['median_ci'])*1000),color=color,alpha=.12,lw=0)
    ticks(ax,[v for v in c['scale'] if v&(v-1)==0])
    ax=axes[4]
    ax.set_title('E   Dense-time matches')
    ax.set_yscale('linear')
    ax.axhline(1.,ls='--',color=navy,lw=1.)
    for offset,(stat,color) in enumerate([('median',teal),('worst',gold)]):
        first=True
        for r in w:
            d=F['match']['dense'][str(r)]['choices'].get(stat)
            if not d or not d['winner']: continue
            x=r+(offset-.5)*(w[1]-w[0])*.14
            ax.vlines(x,*d['ci'],color=color,alpha=.8,lw=1.5)
            ax.scatter([x],[d['speedup']],label=stat.title() if first else None,color=color,s=25)
            first=False
    ticks(ax,w)
    ax=axes[5]
    for r,color in zip(w,[navy,teal,gold,lilac]):
        series(ax,c['quadrature'][:-1],F['q6'][str(r)],str(r),color)
    ticks(ax,c['quadrature'][:-1])
    for ax in axes[1:]:
        ax.legend(frameon=False,fontsize=8,loc='best',ncol=2 if ax is axes[5] else 1)
    buf = BytesIO()
    fig.savefig(buf,format='png',metadata={'Software':'conv-ns2d-v3'})
    plt.close(fig)
    return buf.getvalue()
