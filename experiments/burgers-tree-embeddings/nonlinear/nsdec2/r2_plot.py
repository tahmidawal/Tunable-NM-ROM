"""Static scientific figure from the complete final same-job sweep."""
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import common as C
from r2_report import read_comparisons,caps,qualification


def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args()
    rows=[i for i in read_comparisons()[0] if i['job']==a.job];assert rows
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':180})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    palette={'dec':'#d55e00','pod':'#009e73','poly':'#0072b2','polyhp':'#332288','poly7':'#56b4e9','spectral':'#202020','released':'#999999'}
    markers={'fft':'o','tree':'s','uniform':'^','uniformgal':'v','released':'D'}
    labels={};failed=[]
    for row_index,(case,cap) in enumerate(caps().items()):
        group=[i for i in rows if i['row']['case']==case]
        bad=sum('warm_seconds' not in i['row'] for i in group);failed.append(f'{case}: {bad} settings without warm measurements')
        outside=sum('worst_evolved' in i['row'] and not 1e-4<=100*i['row']['worst_evolved']<=100 for i in group)
        for col,metric in enumerate(('mean_unknowns','warm_seconds_median')):
            ax=axes[row_index,col]
            for i in group:
                r=i['row']
                if 'warm_seconds' not in r:continue
                form='tree' if r['backend'].startswith('tree') else r['backend']
                method=r['method'];label=f"{form} / {method}"
                x=100*r['worst_evolved'];y=r[metric]
                if not np.isfinite([x,y]).all() or x<=0 or y<=0:continue
                color=palette[method];qualified=qualification(i,True)=='qualified'
                if col==1:
                    lo=min(r['warm_seconds']);hi=max(r['warm_seconds'])
                    ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='none',ecolor=color,alpha=.3,lw=.7)
                artist=ax.scatter(x,y,c=color,marker=markers[form],s=36 if qualified else 22,
                                  alpha=.9 if qualified else .4,edgecolor='white',linewidth=.3,zorder=3)
                labels.setdefault(label,Line2D([],[],linestyle='none',marker=markers[form],markerfacecolor=color,markeredgecolor='white',markersize=6))
            ax.axvline(100*cap,color='#cc3377',ls='--',lw=1.2,label='frozen error ceiling')
            ax.set(xscale='log',yscale='log',xlabel='Worst output velocity error (%)',
                   ylabel='Mean evolved real coordinates' if col==0 else 'Warm solve seconds',
                   title=f"{case}: {'state size' if col==0 else 'runtime'}",xlim=(1e-4,100))
            ax.text(.02,.98,f'{outside} finite points outside error view',transform=ax.transAxes,va='top',fontsize=8)
    fig.suptitle('Complete same-A100 sweep: Fourier coupling, native tree, and classical controls',fontsize=14)
    fig.legend(list(labels.values()),list(labels),loc='outside lower center',ncols=5,frameon=False,
        title='Brighter: qualified field checks. Whiskers: five warm times. Full sweeps in SUMMARY.md.\n'+'; '.join(failed),title_fontsize=8)
    path=C.HERE/'out/r2_tradeoffs.png';fig.savefig(path,bbox_inches='tight');plt.close(fig)
    C.save(C.HERE/'out/r2_plot_source.json',dict(job=a.job,files=sorted({i['file'] for i in rows}),
        source_sha256={f:C.sha(C.HERE/f) for f in sorted({i['file'] for i in rows})},
        figure=str(path.relative_to(C.HERE)),figure_sha256=C.sha(path)))
    print(path)

if __name__=='__main__':main()
