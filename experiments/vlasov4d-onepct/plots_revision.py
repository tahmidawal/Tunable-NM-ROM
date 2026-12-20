"""Single-allocation plots with a column of case-maximum errors at each tick."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from figures import save,steps,palette,labels,names

COLOR=dict(palette,Real='#006f76',Marg='#b97406')
LABEL=dict(labels,Real='Local stencil',Marg='Marginal FFT')
ORDER=('FFT','Delta','FD8','Real','Lin2','Lin4','Marg')


def read(f):
    return json.loads(Path(f).read_text())


def chart(groups,title,axis_name,tag):
    methods=[m for m in ORDER if any(m+'_all' in p['matches'] for _,rows,_ in groups for p in rows)]
    fig=plt.figure(figsize=(7.8+3.8*(len(groups)-1),8.3),facecolor='white')
    grid=fig.add_gridspec(2,len(groups),height_ratios=[1.8,1.15],left=.145 if len(groups)>1 else .24,
                          right=.985,top=.80,bottom=.04,wspace=.16,hspace=.34)
    all_axes=[]
    handles={}
    low,high=[],[]
    for i,(subtitle,series,ticks) in enumerate(groups):
        ax=fig.add_subplot(grid[0,i])
        table=fig.add_subplot(grid[1,i])
        all_axes.append(ax)
        x=np.arange(len(series))
        bank=[p['cells'][p['bank']] for p in series]
        times=np.array([z['ms'] for z in bank])
        steps(ax,x,times)
        low.extend(times[:,2])
        high.extend(times[:,0])
        points=[('Bank','#174b73',bank)]
        for m in methods:
            data=[p['cells'].get(p['solo'][m+'_all'] if 'solo' in p else p['matches'].get(m+'_all',{}).get('winner')) for p in series]
            points.append((LABEL[m],COLOR[m],data))
            y=np.array([z['ms'][0] if z else np.nan for z in data])
            if not np.any(np.isfinite(y)): continue
            low.extend(y[np.isfinite(y)])
            high.extend(y[np.isfinite(y)])
            ax.plot(x,y,color=COLOR[m],lw=2.35,marker=['o','s','D','^','v','X','P'][ORDER.index(m)],
                    markeredgecolor='white',markeredgewidth=.6,ms=8,label=LABEL[m])
        handles.update({name:obj for obj,name in zip(*ax.get_legend_handles_labels())})
        ax.set(xticks=x,xticklabels=ticks,xlabel=axis_name,xlim=(-.5,len(x)-.5),title=subtitle)
        ax.grid(axis='y',alpha=.16)
        if i: ax.tick_params(axis='y',labelleft=False)
        table.axis('off')
        table.set(xlim=ax.get_xlim(),ylim=(-.52,len(points)+.62))
        if not i: table.text(-.61,len(points),'Worst error',ha='right',va='center',weight='bold',size=12)
        for ix,v in enumerate(ticks): table.text(ix,len(points),str(v),ha='center',va='center',size=12,weight='bold')
        for j,(label,color,values) in enumerate(points):
            y=len(points)-1-j
            if j%2==0: table.axhspan(y-.47,y+.47,color='#f1f5f9')
            if not i: table.text(-.61,y,label,ha='right',va='center',color=color,weight='bold',size=11.5)
            for ix,z in enumerate(values):
                note=f"{100*z['worst']:.3g}%" if z else '—'
                table.text(ix,y,note,color=color,ha='center',va='center',size=11)
    knee=max(.0001,min(low)*.45)
    log=max(high)/min(low)>25
    for ax in all_axes:
        if log:
            ax.set_yscale('symlog',linthresh=knee,linscale=.55)
            ax.set_ylim(0,max(high)*2.1)
            ticks=10.**np.arange(int(np.ceil(np.log10(knee))),int(np.floor(np.log10(max(high)*2)))+1)
            ax.set_yticks([0,*ticks])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'))
        else: ax.set_ylim(0,max(high)*1.15)
    all_axes[0].set_ylabel('Query time (ms, symlog)' if log else 'Query time (ms)')
    fig.suptitle(title,fontsize=17,weight='bold',y=.992)
    fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.54,.947),frameon=False,
               ncol=5 if len(groups)>1 else 4,fontsize=11.4,handlelength=1.55,columnspacing=1.1)
    save(fig,tag)


def paired(data,tag,name):
    dims=list(data)
    sizes=list(data[dims[0]]['grids'])
    for flip in (False,True):
        row,col=(dims,sizes) if flip else (sizes,dims)
        groups=[]
        for key in row:
            panels=[data[key]['grids'][v] if flip else data[v]['grids'][key] for v in col]
            groups.append((f'{key} dimensions' if flip else f'{key} points per axis',panels,col))
        x='Points per output axis' if flip else 'Dimensions'
        chart(groups,name+'  ·  '+('Grid size' if flip else 'Dimension')+' and complete query time',
              x,tag+('-side' if flip else '-dimension'))


def draw():
    if Path('checks/revised.json').is_file():
        revised=read('checks/revised.json')
        for k,panels in [*revised['panels'].items(),('N',revised['focus'])]:
            for tag in set(p['tag'] for p in panels.values()):
                sides=sorted([n for n,p in panels.items() if p['tag']==tag],key=int)
                data=[panels[n] for n in sides]
                assert len({(z['gpu'],z['job']) for z in data})==1
                label=data[0]['gpu']
                chart([(label,data,sides)],names[k]+'  ·  Complete query time','Points per output axis',tag)
    for tag,name in [('obtest','Oblique waves, initial test'),('moretest','Oblique waves, replication'),('sym','Additive waves')]:
        if Path('checks/'+tag+'.json').is_file():
            paired(read(f'checks/{tag}.json')['summary'],tag,name)


if __name__=='__main__': draw()
