"""Registered sample counts on the development cohort vs eligible grid cells."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,LogLocator
from figures import save
from report import read,pct
from stats_empirical import BATCH

def figdata(doc):
    target=next(iter(doc['levels']))
    batch=str(BATCH[2])
    d=sorted(doc['points'])
    pos={k:[doc['points'][p][target].get(k,{}).get('points',np.nan) for p in d]
         for k in ['Tensor','EQ','DEIM','JointEQ','JointDEIM']}
    pos['Grid']=[doc['cells'][p][target]['state'][batch]['Grid']['cells'] for p in d]
    return doc['levels'][target],2*np.array(d,int),pos

def draw(doc):
    target,d,y=figdata(doc)
    fig,axes=plt.subplots(1,2,figsize=(13.2,6.4))
    fig.subplots_adjust(left=.09,bottom=.20,top=.73,right=.97,wspace=.31)
    fig.text(.045,.92,'Points selected for the '+pct(target)+' target',weight='bold',fontsize=23)
    fig.text(.045,.854,'Development rollout gate for sampled rules  ·  Fastest eligible final-state grid at batch '+str(BATCH[2]),fontsize=14)
    for j,(ax,tags) in enumerate(zip(axes,[('Tensor','EQ','DEIM'),('Grid','JointEQ','JointDEIM')])):
        ax.set_yscale('log')
        ax.set_title(['Position sites','Phase pairs and grid cells'][j],loc='left',fontsize=16,pad=12)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=9))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t,_: f'{t:,.0f}'))
        ax.grid(axis='y',color='#dfe6ea')
        for i,(k,color,marker) in enumerate(zip(tags,['#2b3947','#b44e19','#007d79'],['s','o','^'])):
            label=k.replace('Joint','').replace('DEIM','Q-DEIM')
            shift=(i-1)*.105
            Y=np.array(y[k])
            ax.plot(d+shift,Y,color=color,marker=marker,mec='white',markersize=10,lw=2.4,label=label)
        ax.set_xticks(d,[f'{x}D' for x in d])
        ax.set_xlim(min(d)-.52,max(d)+.52)
        ax.margins(y=.13)
        ax.tick_params(labelsize=12)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.104),frameon=False,ncol=3,fontsize=12,columnspacing=1)
    fig.text(.045,.023,f'Log counts   •   EQ keeps all positions in {d[0]}D. The {d[-1]}D tensor rule misses the trajectory target on fresh cases.',fontsize=12)
    save(fig,'empirical')
if __name__=='__main__':draw(read('checks/empirical_stats.json'))
