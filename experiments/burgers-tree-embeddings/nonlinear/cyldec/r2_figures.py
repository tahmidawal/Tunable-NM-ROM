"""Static scientific figures from explicitly indexed retained replacement runs."""
import common as C
import json,os
os.environ.setdefault('MPLCONFIGDIR',str(C.HERE/'out/mplcache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

COLORS=dict(trained='#b43b46',pod='#3d70a3',bubble='#b07928',poly='#4f8d6d',natural='#323844')

def main():
    destination=C.HERE/'figures';destination.mkdir(exist_ok=True)
    index_file=C.HERE/'evidence/r2-target-index.json'
    index=json.loads(index_file.read_text());sources={'r2_figures.py':C.sha(__file__),'evidence/r2-target-index.json':C.sha(index_file)};points={};generated=[]
    for entry in index['jobs']:
        path=C.HERE/f"evidence/{entry['name']}-r2.json"
        if not path.exists():continue
        data=json.loads(path.read_text());assert data['evidence_audit']['accepted'];sources[str(path.relative_to(C.HERE))]=C.sha(path)
        for row in data['rows']:
            cfg=row['invocation_config'];panel=row.get('panel','')
            if cfg['re']!=100. or row['repeat']!=0 or row['status']!='ok' or 'half' in panel or 'tight_cg' in panel:continue
            errors=row.get('single_cycle_errors')
            if not errors or any(x is None for x in errors.values()):continue
            kind=row.get('kind','natural');key=(kind,row['setting'])
            points.setdefault(key,row)
    retained=C.HERE/'evidence/r2-retained-native-sweep.json'
    if retained.exists():
        data=json.loads(retained.read_text());sources[str(retained.relative_to(C.HERE))]=C.sha(retained)
        for row in data['rows']:points.setdefault(('natural',row['setting']),row)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for kind,color in COLORS.items():
        rows=sorted((row for (method,_),row in points.items() if method==kind),key=lambda row:row['mean_unknowns'])
        if not rows:continue
        x=[r['mean_unknowns']/1000 for r in rows];y=[100*max(r['single_cycle_errors'].values()) for r in rows]
        axes[0].plot(x,y,'-',color=color,alpha=.65,label=kind)
        for row,xx,yy in zip(rows,x,y):
            axes[0].scatter(xx,yy,color=color,facecolors=color if row.get('joint_force_admitted') else 'none',s=45)
            qualified=row.get('joint_force_admitted')
            offset=({'trained':(0,20),'pod':(10,-10),'bubble':(38,-33),'poly':(8,8),'natural':(12,8)}[kind]
                    if qualified else {'trained':(-35,-12),'pod':(8,10),'bubble':(10,-25)}.get(kind,(4,4)) if yy<1. else (4,4))
            label=(kind+' ' if qualified else '')+row['setting'].split(':')[1]
            axes[0].annotate(label,(xx,yy),xytext=offset,textcoords='offset points',fontsize=8,color=color,
                arrowprops=dict(arrowstyle='-',color=color,lw=.6) if qualified else None)
        if kind=='trained':
            axes[1].plot(x,[100*r.get('learned_coordinate_fraction',0.) for r in rows],'o-',color=color,label='Full state')
            axes[1].plot(x,[100*r.get('wake_reduced_coordinate_fraction',0.) for r in rows],'s--',color=color,label='Interior wake state')
    axes[0].axhline(1.,color='black',linestyle=':',label='1% tier');axes[0].set(yscale='log',xlabel='Mean evolved unknowns (thousands)',ylabel='Largest literal-period force error (%)',title='Re100 complete threshold observations')
    axes[0].scatter([],[],color='black',s=45,label='Joint force/cycle pass')
    axes[0].scatter([],[],facecolors='none',edgecolors='black',s=45,label='Fails joint gate')
    axes[0].margins(x=.1);axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    axes[1].axhline(50.,color='black',linestyle=':');axes[1].set(xlabel='Mean evolved unknowns (thousands)',ylabel='Learned coordinate fraction (%)',ylim=(0,100),title='Counted trained state; all wake levels included')
    if axes[1].get_legend_handles_labels()[0]:axes[1].legend()
    axes[1].grid(alpha=.2)
    fig.savefig(destination/'r2-frontier.png',dpi=180);plt.close(fig);generated.append(destination/'r2-frontier.png')
    comp=C.HERE/'evidence/r2-comparison.json'
    if comp.exists():
        data=json.loads(comp.read_text());sources[str(comp.relative_to(C.HERE))]=C.sha(comp)
        fig,axes=plt.subplots(1,len(data['panels']),figsize=(6*len(data['panels']),4.5),squeeze=False,constrained_layout=True)
        for ax,panel in zip(axes[0],data['panels']):
            labels=[]
            for i,(kind,row) in enumerate(panel['methods'].items()):
                warm=row.get('warm_whole');cold=row['cold']
                labels.append(kind+('' if row['all_force_admitted'] else '\nforce fail'))
                if warm:
                    ax.bar(i,warm['median'],color=COLORS[kind],alpha=.65,hatch=None if row['all_force_admitted'] else '//')
                    ax.scatter(np.full(len(warm['values']),i),warm['values'],color='black',s=18,zorder=3)
                if cold['status']=='ok':ax.scatter(i,cold['seconds_per_time'],facecolors='none',edgecolors='black',s=55,zorder=4)
            ax.set(xticks=range(len(panel['methods'])),xticklabels=labels,ylabel='Whole-startup seconds / simulated unit',title=f"Re{panel['reynolds']:g}: {panel['job']}");ax.grid(axis='y',alpha=.2)
        fig.legend(handles=[Patch(facecolor='grey',alpha=.65,label='Warm median'),Line2D([],[],linestyle='none',marker='o',color='black',label='Each warm repetition'),Line2D([],[],linestyle='none',marker='o',markerfacecolor='none',color='black',label='Cold'),Patch(facecolor='white',edgecolor='grey',hatch='//',label='Fails force screen')],loc='lower center',bbox_to_anchor=(.5,-.08),ncol=4,fontsize=9)
        fig.savefig(destination/'r2-repeated-timings.png',dpi=180,bbox_inches='tight');plt.close(fig);generated.append(destination/'r2-repeated-timings.png')
        for panel in data['panels']:
            row=panel['methods']['trained']['cold']
            if row['status']!='ok':continue
            history=C.HERE/row['history_path'];state=history.with_name(row['key']+'_state.npz');coordinates=history.with_name(row['key']+'_coordinates.npz')
            with np.load(state) as data:lev=data['lev'];idx=data['idx'];u=data['u']
            with np.load(coordinates) as data:
                reduced=data['reduced'];assert np.array_equal(lev,data['lev']) and np.array_equal(idx,data['idx'])
            h=2.**-lev[:,None]*(np.array([2.2,.41])/np.array([16,3]))[None];lo=idx*h;hi=lo+h
            rect=np.stack([lo,np.stack([hi[:,0],lo[:,1]],axis=1),hi,np.stack([lo[:,0],hi[:,1]],axis=1)],axis=1)
            fig,axes=plt.subplots(2,1,figsize=(12,5),constrained_layout=True)
            axes[0].add_collection(PolyCollection(rect,facecolors=np.where(reduced[:,None],np.array([.71,.23,.27,1.]),np.array([.91,.92,.94,1.])),edgecolors=(.2,.2,.2,.18),linewidths=.2))
            q=u.shape[-1];x=(np.arange(3)+.5)/3;B=np.polynomial.legendre.legvander(2*x-1,q-1)*np.sqrt(2*np.arange(q)+1)[None]
            derivative=np.polynomial.legendre.legder(np.eye(q),axis=0)
            dB=2*(np.polynomial.legendre.legvander(2*x-1,q-2)@derivative)*np.sqrt(2*np.arange(q)+1)[None]
            omega=np.einsum('nij,ai,bj->nab',u[:,1],dB,B)/h[:,0,None,None]-np.einsum('nij,ai,bj->nab',u[:,0],B,dB)/h[:,1,None,None]
            polygons=[];values=[]
            for i in range(3):
                for j in range(3):
                    left=lo+h*np.array([i,j])/3;right=left+h/3
                    polygons.append(np.stack([left,np.stack([right[:,0],left[:,1]],axis=1),right,np.stack([left[:,0],right[:,1]],axis=1)],axis=1));values.append(omega[:,i,j])
            picture=PolyCollection(np.concatenate(polygons),array=np.concatenate(values),cmap='RdBu_r',clim=(-40,40),edgecolors='none');axes[1].add_collection(picture);fig.colorbar(picture,ax=axes[1],label='Vorticity (clipped to ±40)')
            for ax in axes:
                ax.add_patch(plt.Circle((.2,.2),.05,color='black'));ax.set(xlim=(0,2.2),ylim=(0,.41),aspect='equal',xlabel='x',ylabel='y')
            axes[0].set_title(f"Re{panel['reynolds']:g} trained terminal post-regrid tree: red = trained leaf, grey = native")
            axes[1].set_title('Reconstructed terminal field; diagnostic only, no uniform-grid solve')
            picture_path=destination/f"r2-tree-re{panel['reynolds']:g}.png"
            fig.savefig(picture_path,dpi=180);plt.close(fig);generated.append(picture_path)
    C.save(C.HERE/'evidence/r2-figure-inputs.json',dict(sources=sources,
        outputs={str(p.relative_to(C.HERE)):C.sha(p) for p in generated},
        note='Static figures generated from retained JSON/history/final-state files. Open force markers fail at least one joint gate. Failed trajectories have no invented error/count point; they remain in the report tables. Terminal field is after its final regrid. Timing dots retain every warm observation; hollow circle is cold.'))
if __name__=='__main__':main()
