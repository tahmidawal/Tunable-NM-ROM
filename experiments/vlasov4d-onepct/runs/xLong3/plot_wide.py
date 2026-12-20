"""Measured online cost and test errors for the frozen wider family."""
from pathlib import Path
import numpy as np
from figures import plt, save
from report import read


def draw(cfg,service,title):
    ds=sorted(map(int,cfg['panels']))
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.6),sharey=True)
    fig.subplots_adjust(left=.093,right=.977,bottom=.322,top=.79,wspace=.12)
    fig.suptitle(title,fontsize=21,fontweight='bold',y=.975)
    colors=['#176a83','#bb501e']
    names=['Product solver','Fastest eligible grid']
    for ax,regime in zip(axes,['single','batch']):
        panels=[cfg['panels'][str(d)][service+'_'+regime] for d in ds]
        ax.set_yscale('log')
        for i,(label,marker) in enumerate(zip(names,['o','s'])):
            keys=[p['banks']['Tensor'] if i==0 else p['matches']['Grid']['key'] for p in panels]
            data=[p['points'][k] for p,k in zip(panels,keys)]
            y=[q['ms'] if q['miss']==0 else np.nan for q in data]
            ax.plot(ds,y,label=label,color=colors[i],marker=marker,ms=9,lw=3)
            for x,z in zip(ds,data):
                fail='× ' if z['miss'] else ''
                batch=f" · {z['batch']}" if regime=='batch' else ''
                ax.text(x,-.26-.105*i,f"{fail}{100*z['peak']:.3f}%{batch}",
                        transform=ax.get_xaxis_transform(),color=colors[i],ha='center',
                        va='center',fontsize=13,fontweight='bold')
        ax.set_title('One query' if regime=='single' else 'Batched queries',fontsize=17,pad=9)
        ax.set_xticks(ds,[str(d)+'D' for d in ds])
        ax.set_xlim(min(ds)-.85,max(ds)+.85)
        ax.grid(axis='y',alpha=.22)
        ax.text(.5,-.161,'Worst test error'+(' · batch size' if regime=='batch' else ''),
                transform=ax.transAxes,ha='center',fontsize=12)
    axes[0].set_ylabel('Milliseconds per query, log scale')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.922),
               frameon=False,ncol=2,fontsize=14)
    steps=int(panels[0]['banks']['Tensor'].split('_')[4])*read('wide_config.json')['frames']
    fig.text(.5,.033,f'H200   ·   Historical product solver at {steps} untuned RK4 steps in float64   ·   grids tuned in both precisions',
             fontsize=12,color='#3f4a59',ha='center')
    save(fig,'wide_'+service)


if __name__=='__main__' and Path('checks/wide_matched.json').exists():
    z=read('checks/wide_matched.json')
    draw(z,'common','Cost to return charge density and electric energy')
    draw(z,'dense','Cost to reconstruct the full distribution')
    draw(z,'state','Cost to advance to the final solver state')
