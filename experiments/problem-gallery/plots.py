"""Field sheets from saved arrays only. Coordinates are physical, no smoothing."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as Map, Normalize
from matplotlib.ticker import MaxNLocator,LogLocator
from signal_check import energy
from audit import background

D=Path(__file__).resolve().parent
F=D/'figures'
F.mkdir(exist_ok=True)
navy='#152e46'
blue='#1c6088'
teal='#007c72'
red='#bb4126'
muted='#455b6e'
colors=[blue,teal,red]
roles=['Easy','Middle','Worst']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelcolor':navy,
 'axes.edgecolor':'#92a5b3','axes.titleweight':'bold','axes.titlecolor':navy,
 'text.color':navy,'xtick.color':muted,'ytick.color':muted,'figure.facecolor':'white',
 'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
 'savefig.dpi':200,'axes.formatter.use_mathtext':True,'mathtext.default':'regular'})
div=Map.from_list('signed',['#193b75','#2979b9','#9ecde3','#fbfbfa','#f3af88','#d04931','#7f172c'],257)
pos=Map.from_list('positive',['#fbfcf7','#c6ebd6','#53bfa6','#197e89','#214477','#241441'])
names={'b2':'Burgers on the square','b3':'Burgers in the cube','easy':'Co-rotating vortices',
       'shear':'Double shear layer','hard':'Interacting vortices in 3D',
       'landau':'Landau damping','stream':'Two-stream instability','beam':'Cold beams'}
def finish(fig,name):
    fig.savefig(F/f'{name}.png',facecolor='white',dpi=200)
    plt.close(fig)
def scale(a,positive=False):
    x=np.max(np.abs(a))
    return mpl.cm.ScalarMappable(norm=Normalize(0 if positive else -x,x),cmap=pos if positive else div)
def key(fig,sm,x,y,w,title,size=13):
    ax=fig.add_axes([x,y,w,.014])
    v=sm.norm.vmax
    ticks=[sm.norm.vmin,0,v] if sm.norm.vmin<0 else [sm.norm.vmin,(sm.norm.vmin+v)/2,v]
    cb=fig.colorbar(sm,cax=ax,orientation='horizontal',ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels([f'{a:.5g}' if sm.norm.vmin>0 else f'{a:.2g}' for a in ticks],fontsize=size)
    ax.tick_params(length=2,pad=3)
    ax.set_title(title,fontsize=size+1,pad=7)
def tile(fig,box,Z,sm,domain,xlabels,ylabels,xname=None,yname=None):
    ax=fig.add_axes(box)
    x,y=domain
    ax.imshow(Z.T,origin='lower',interpolation='nearest',norm=sm.norm,cmap=sm.cmap,
              extent=(*x,*y),aspect='auto')
    ax.set_xticks(x,xlabels,fontsize=11) if xname else ax.set_xticks([])
    ax.set_yticks(y,ylabels,fontsize=11) if yname else ax.set_yticks([])
    if xname:
        ax.get_xticklabels()[0].set_ha('left')
        ax.get_xticklabels()[-1].set_ha('right')
        ax.set_xlabel(xname,fontsize=13)
        ax.xaxis.set_label_coords(.5,-.042)
    if yname:
        ax.set_ylabel(yname,fontsize=13)
        ax.yaxis.set_label_coords(-.08,.5)
    ax.spines[['top','right']].set_visible(True)
    ax.tick_params(length=2,pad=1)
    return ax
def header(fig,title,detail):
    fig.text(.035,.964,title,fontsize=22,weight='bold',va='top')
    fig.text(.035,.913,detail,fontsize=14,color=muted,va='top')
def spatial(tag,c,obj,i,z,mode=''):
    u,v=z['ref'],z['model']
    what='Scalar field u'
    if tag in ('hard','easy','shear'):
        component=1 if mode=='vertical' else 0
        u,v=u[:,component],v[:,component]
        what='Vertical velocity' if component else 'First velocity component'
    if c['d']==3:
        idx=u.shape[-1]//2 if not mode else np.unravel_index(np.argmax(abs(u[0])),u[0].shape)[2]
        u,v=u[...,idx],v[...,idx]
        what+=f' at z = {idx/c["score"]:.4g}'
    h=scale([u,v],tag.startswith('b') and v.min()>=-1e-10)
    diff=scale(v-u)
    fig=plt.figure(figsize=(16,10.6))
    title=names[tag]+f'   /   Case {i}'
    lattice=f"   ·   {u.shape[-1]}³ scoring nodes" if c['d']==3 else '   ·   unit square'
    header(fig,title,what+lattice)
    key(fig,h,.583,.916,.155,'Shared field scale')
    key(fig,diff,.798,.916,.155,'Model − reference')
    for row,t in enumerate(np.linspace(0,c['T'],6)):
        col=row//3
        y=.592-.272*(row%3)
        x=.081+.494*col
        fig.text(x-.031,y+.115,('Initial' if row==0 else f't = {t:g}'),rotation=90,ha='right',va='center',weight='bold',size=15)
        for a,(lab,arr,sm) in enumerate([('Reference',u,h),('Model',v,h),('Difference',v-u,diff)]):
            x0=x+a*.14
            if row%3==0:fig.text(x0+.066,.828,lab,ha='center',weight='bold',size=15)
            tile(fig,[x0,y,.132,.216],arr[row],sm,((0,1),(0,1)),['0','1'],['0','1'],'x' if row%3==2 else None,'y' if a==0 else None)
    finish(fig,f'{tag}-{i}'+('-'+mode if mode else ''))
    if c['d']==3 and not mode:
        # A fixed line through the strongest initial feature in the central plane.
        iy=np.unravel_index(np.argmax(abs(u[0])),u[0].shape)[1]
        axis=np.arange(u.shape[1])/c['score']
        fig,axs=plt.subplots(2,3,figsize=(14,7.5),sharex=True)
        header(fig,title,f'{what}   ·   fixed line at y = {iy/c["score"]:.4g}'+lattice)
        for q,(ax,t) in enumerate(zip(axs.flat,np.linspace(0,c['T'],6))):
            ax.plot(axis,u[q,:,iy],lw=2.6,c=blue,label='Reference')
            ax.plot(axis,v[q,:,iy],ls='--',lw=1.9,c=red,marker='o',ms=4,markevery=4,mfc='white',label='Model')
            ax.set_title('Initial' if q==0 else f't = {t:g}',fontsize=14)
            ax.grid(color='#e1e7eb')
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if q>=3:ax.set_xlabel('x')
            if q%3==0:ax.set_ylabel('u' if tag=='b3' else 'Velocity')
        fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='upper right',frameon=False,ncol=2,bbox_to_anchor=(.98,.975))
        fig.subplots_adjust(left=.09,right=.98,bottom=.10,top=.79,wspace=.26,hspace=.33)
        finish(fig,f'{tag}-{i}-cut')

def stream_ripple(i,u,vv,detail,c):
    """A common symmetric range for the three fields at each time, separate error limits."""
    fig=plt.figure(figsize=(17,13.5))
    header(fig,f'Two-stream instability   /   Case {i}   /   Departure from equilibrium',detail)
    fig.text(.035,.853,'Each row shares one field scale. Each difference has its own scale.',
             fontsize=15,weight='bold')
    bar=fig.add_axes([.038,.802,.265,.016])
    cb=fig.colorbar(scale(np.array([1.])),cax=bar,orientation='horizontal',ticks=[-1,0,1])
    cb.outline.set_visible(False)
    bar.set_xticklabels(['−limit','0','+limit'],fontsize=13)
    fig.text(.346,.802,'Limits are printed above each tile. Differences are model − reference.',
             fontsize=13,color=muted)
    def draw(x,y,w,h,Z,sm,left,bottom):
        tile(fig,[x,y,w,h],Z,sm,((0,1),(-6,6)),['0','1'],['−6','6'],
             'x₁ / period' if bottom else None,'v₁' if left else None)
        fig.text(x+w*.5,y+h+.006,f'±{sm.norm.vmax:.3g}',ha='center',va='bottom',
                 color=muted,fontsize=13)
    fig.text(.779,.897,'Initial',rotation=90,ha='center',va='center',size=14,weight='bold')
    draw(.818,.844,.144,.114,u[0],scale(u[0]),True,True)
    xs=[.091,.272,.453,.634,.815]
    heads=['Reference',f"{c['steps']:,} steps",'Difference',f"{c['accurate_steps']:,} steps",'Difference']
    for x,lab in zip(xs,heads):
        fig.text(x+.079,.731,lab,ha='center',weight='bold',size=16)
    for j,t in enumerate(np.linspace(0,c['T'],len(u))[1:]):
        y=.542-.164*j
        fig.text(.039,y+.062,f't = {t:g}',rotation=90,ha='center',va='center',weight='bold',size=15)
        ref=u[j+1]
        common=scale([ref,*[v[j] for v in vv]])
        fields=[(ref,common)]
        for v in vv:
            err=v[j]-ref
            fields.extend([(v[j],common),(err,scale(err))])
        for k,(Z,sm) in enumerate(fields):
            draw(xs[k],y,.158,.124,Z,sm,k==0,j==len(u)-2)
    finish(fig,f'stream-{i}-ripple')


def phase(tag,c,obj,i,z,view):
    beam=tag=='beam'
    rho=view in ('charge','density')
    arms=['accuracy'] if beam else ['timed','accuracy']
    if rho:
        u=1-z['density']
        vv=[1-z[a+'_rho'] for a in arms]
        title='Net charge density'
        if view=='density':
            u=z['density']
            vv=[z[a+'_rho'] for a in arms]
            title='Electron density'
        span=(0,1)
        ylab=['0','1']
        detail='Position x₁ right, x₂ up, each as a fraction of its period'
    else:
        u=z['ref']
        vv=[z[a] for a in arms]
        title='Electron distribution'
        m=u.shape[-1]
        if view=='ripple':
            title='Departure from equilibrium'
            bg=background(tag,m)[:,int(z['slice_index'])]
            u=u-bg
            vv=[v-bg for v in vv]
        if view=='zoom':
            title='Positive beam detail'
            s=slice(11*m//16,13*m//16)
            u=u[...,s]
            vv=[v[...,s] for v in vv]
            span=(2.25,3.75)
        else:span=(-6,6)
        ylab=[f'{v:g}' for v in span]
        detail=f'x₁ / period right, velocity v₁ up   ·   x₂ = 0, v₂ = {obj["items"][i]["v2"]:g}'
    if tag=='stream' and view=='ripple':
        return stream_ripple(i,u,vv,detail,c)
    h=scale(np.concatenate([u,*vv]),view in ('field','zoom'))
    if view=='density':
        delta=np.max(abs(np.concatenate([u,*vv])-1))
        h=mpl.cm.ScalarMappable(norm=Normalize(1-delta,1+delta),cmap=div)
    errs=[v-u[1:] for v in vv]
    ds=[scale(f) for f in errs]
    fig=plt.figure(figsize=(16,12.5))
    fig.text(.045,.966,names[tag]+f'   /   Case {i}   /   '+title,weight='bold',fontsize=22,va='top')
    fig.text(.045,.921,detail,fontsize=15,color=muted,va='top')
    def pane(box,Z,sm,bottom=True,left=True):
        tile(fig,box,Z,sm,((0,1),span),['0','1'],ylab,
             'x₁ / period' if bottom else None,('x₂ / period' if rho else 'v₁') if left else None)
    pane([.826,.868,.137,.103],u[0],h)
    fig.text(.782,.917,'Initial',rotation=90,ha='center',va='center',weight='bold',size=14)
    key(fig,h,.058,.828,.18,'Shared field scale')
    for j,sm in enumerate(ds):
        key(fig,sm,.321+j*.256,.828,.18,'Difference' if beam else f'Difference · {(64,2048)[j]} steps')
    v=vv[0]
    if beam:
        heads=['Reference','Model','Difference']*2
        xs=[.085,.224,.363,.57,.709,.848]
        width=.125
    else:
        heads=['Reference','64 steps','Difference','2,048 steps','Difference']
        xs=[.105,.283,.461,.639,.817]
        width=.156
    for x,lab in zip(xs,heads):fig.text(x+width/2,.75,lab,weight='bold',ha='center',size=15)
    for j,t in enumerate(np.linspace(0,c['T'],len(u))[1:]):
        y=.569-.17*(j%4)
        col=3*(j//4)
        fig.text(xs[col]-.044,y+.075,f't = {t:g}',rotation=90,weight='bold',ha='center',va='center',size=14)
        fields=[(u[j+1],h)]
        for a,v in enumerate(vv):fields.extend([(v[j],h),(errs[a][j],ds[a])])
        for k,(val,sm) in enumerate(fields):pane([xs[col+k],y,width,.152],val,sm,j%4==3,k==0)
    finish(fig,f'{tag}-{i}-{view}')

def curves(tag,c,obj):
    fig,ax=plt.subplots(figsize=(11,5.8))
    header(fig,names[tag]+'   /   Error through time','')
    weak=tag in ['landau','stream']
    for label,color,i in zip(roles,colors,c['gallery']):
        item=obj['items'][i]
        y=np.array(item['scores'])*100
        t=np.arange(1,len(y)+1)*c['T']/len(y)
        if weak:
            ax.plot(t,np.array(item['timed'])*100,ls='--',c=color,lw=2,marker='s',mfc='white')
        if 'ic' in item:t=np.r_[0,t]; y=np.r_[item['ic']*100,y]
        ax.plot(t,y,c=color,label=f'{label} · {i}',lw=2.5,marker='o',ms=6)
    ax.set_xticks(t, [f'{v:g}' for v in t],fontsize=12)
    ax.set_ylabel('Error relative to ripple (%)' if c['d']==4 else 'Error relative to initial field (%)')
    ax.set_xlabel('Time (simulation units)')
    ax.grid(which='major',color='#dee6ea')
    if weak or tag in ["b2","b3"]:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v,p:f"{v:g}"))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    else:ax.set_ylim(bottom=0)
    ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.01,1.0))
    if weak:fig.text(.975,.84,'Dashed 64 steps   ·   Solid 2,048',ha='right',color=muted,size=13)
    fig.subplots_adjust(left=.125,right=.96,bottom=.16,top=.77)
    finish(fig,tag+'-errors')

def electric(tag,c,obj):
    fig,axs=plt.subplots(1,3,figsize=(16,6.6))
    beam=tag=='beam'
    header(fig,names[tag]+'   /   Electric field energy','')
    for ax,role,i in zip(axs,roles,c['gallery']):
        with np.load(D/obj['folder']/f'case{i}.npz') as z:
            item=obj['items'][i]
            k=json.loads((D/obj['folder']/'result.json').read_text())['parameters'][i][1]/(13 if beam else 1)
            y=energy(z['density'] if beam else np.concatenate([z['density'][:1],z['ref_dense']]),k)
            t=np.linspace(0,c['T'],len(y))
            ax.semilogy(t,y,color=navy,lw=2.5,label='Reference',marker='o' if beam else None)
            if not beam:
                ax.semilogy(t[1:],energy(z['timed_dense'],k),color=red,lw=1.8,ls='--',label='64 steps')
                rate=item['rates']['ref']['theory']
                use=t>=(3 if tag=='landau' else 8)
                y0=np.max(y[use]*np.exp(-2*rate*t[use]))
                ax.semilogy(t[use],y0*np.exp(2*rate*t[use]),color='#7f5395',lw=2,ls=':',label='Linear theory slope')
            ax.semilogy(t[1:],energy(z['accuracy_rho' if beam else 'accuracy_dense'],k),
                        marker='o',ms=6 if beam else 4,mfc='white',mew=1.4,c=teal,ls='--' if beam else 'none',
                        label='48 steps' if beam else '2,048 steps')
            ax.set_title(f'{role} · case {i}',size=15)
            ax.grid(color='#dee6ea')
            ax.set_xlabel('Time (simulation units)')
            if not beam:ax.set_xticks([0,4,8,12,16])
            else:
                lo,hi=ax.get_ylim()
                ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(np.geomspace(lo,hi,6)))
                ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
                ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda f,pos:f'{f:.5f}'))
            if ax==axs[0]:ax.set_ylabel('Mean field energy (log scale)')
    fig.legend(*axs[0].get_legend_handles_labels(),bbox_to_anchor=(.5,.90),loc='upper center',ncol=4,frameon=False)
    fig.subplots_adjust(left=.08,right=.98,bottom=.15,top=.72,wspace=.29)
    finish(fig,tag+'-energy')

def draw(tag,c,obj):
    for i in c['gallery']:
        with np.load(D/obj['folder']/f'case{i}.npz') as z:
            if c['d']==4:
                for view in ['field','charge','density','zoom' if tag=='beam' else 'ripple']:phase(tag,c,obj,i,z,view)
            else:
                spatial(tag,c,obj,i,z)
                if tag=='hard':spatial(tag,c,obj,i,z,'core')
                if tag in ('easy','shear'):spatial(tag,c,obj,i,z,'vertical')
    curves(tag,c,obj)
    if c['d']==4:electric(tag,c,obj)
if __name__=='__main__':
    cfg=json.loads((D/'plan.json').read_text())
    a=D/'checks/audit.json'
    data=json.loads(a.read_text())['panels']
    for k in sys.argv[1:] or list(data):
        draw(k,cfg[k],data[k])
        print('plotted',k,flush=True)
