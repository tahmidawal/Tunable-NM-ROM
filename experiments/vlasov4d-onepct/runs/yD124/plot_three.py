"""Three equal-batch panels on one GPU. Inline errors are worst over distinct inputs."""
from figures import save,plt
from report import read
from stats_three import ARMS,MODES
from pathlib import Path
import numpy as np

COLORS=['#2A6097','#028073','#91612E','#444B58']
METHOD=['Product','Factor','Global','Grid']


def plot(doc,p):
    z=doc['panels'][p]['2']
    fig,axs=plt.subplots(1,3,figsize=(15.7,6.0))
    fig.subplots_adjust(left=.093,right=.982,wspace=.18,top=.758,bottom=.185)
    fig.suptitle(f'{2*int(p)}D    /    Cost per query at equal batch size',fontsize=23,fontweight='bold',y=.985)
    gpu=read('checks/xTime.json')['job']['gpu']
    fig.text(.53,.833,f'{gpu}   ·   Two inputs per call   ·   Labels give time, worst error and online unknowns',ha='center',fontsize=14)
    for idx,(ax,mode,title) in enumerate(zip(axs,MODES,['Final state','Charge and energy','Full distribution'])):
        points=[z[mode].get(m) for m in METHOD]
        ticks=np.arange(len(points))
        top=max(v['ms'] for v in points if v and v['ok'])
        for i,(a,color) in enumerate(zip(points,COLORS)):
            if a and a['ok']:
                ax.barh(i,a['ms'],color=color,height=.38)
                label=f"{a['ms']:.3g} ms  ·  {100*a['peak']:.3f}%  ·  {a['unknowns']:,}"
            elif a:label=f"Missed on test · {100*a['peak']:.3g}%"
            else:label='No joint development pass'
            ax.text(0,i+.36,label,va='center',ha='left',color=color,fontsize=12,fontweight='bold')
        ax.set_yticks(ticks,METHOD if idx==0 else ['']*len(points))
        ax.set_ylim(len(points)-.22,-.45)
        ax.set_xlim(0,top*1.09)
        ax.set_title(title,fontsize=16,pad=10)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.tick_params(axis='x',labelsize=12)
        ax.locator_params(axis='x',nbins=4)
        ax.set_xlabel('Milliseconds per query',fontsize=12)
    footer='Separate time scales per output. Bars require every test case to meet the target.'
    if 'Global' not in z['state']:footer='Only models passing every development output enter this job. A final-only global fit was timed separately.'
    fig.text(.53,.022,footer,ha='center',fontsize=12)
    save(fig,f'three_{2*int(p)}d')


if __name__=='__main__':
    doc=read('checks/three_matched.json')
    for p in doc['panels']:plot(doc,p)
