"""CPU-only field and active learned-leaf inspection from an audited invocation."""
import common as C
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from solenoidal import table

def raster(lev,idx,coef,nx=1320,ny=246):
    lengths=np.array([2.2,.41]);h=lengths[None]/[16,3]*2.**-lev[:,None]
    lo=idx*h;x=(np.arange(nx)+.5)*lengths[0]/nx;y=(np.arange(ny)+.5)*lengths[1]/ny
    speed=np.full((ny,nx),np.nan);omega=speed.copy();q=coef.shape[-1]
    for n in range(len(lev)):
        first=np.ceil(lo[n]/lengths*[nx,ny]-.5-1e-9).astype(int)
        stop=np.ceil((lo[n]+h[n])/lengths*[nx,ny]-.5-1e-9).astype(int)
        ix=np.arange(max(0,first[0]),min(nx,stop[0]));iy=np.arange(max(0,first[1]),min(ny,stop[1]))
        if not len(ix) or not len(iy):continue
        xx=(x[ix]-lo[n,0])/h[n,0];yy=(y[iy]-lo[n,1])/h[n,1]
        bx=table(xx,q);by=table(yy,q);dx=table(xx,q,True)/h[n,0];dy=table(yy,q,True)/h[n,1]
        v=np.einsum('xa,cab,yb->cyx',bx,coef[n],by,optimize=True)
        vort=np.einsum('xa,ab,yb->yx',dx,coef[n,1],by,optimize=True)-np.einsum('xa,ab,yb->yx',bx,coef[n,0],dy,optimize=True)
        speed[np.ix_(iy,ix)]=np.sqrt((v*v).sum(0));omega[np.ix_(iy,ix)]=vort
    assert np.isfinite(speed).all() and np.isfinite(omega).all()
    return speed,omega,lo,h

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',required=True);ap.add_argument('--key',required=True)
    ap.add_argument('--panel',required=True);ap.add_argument('--name',required=True);a=ap.parse_args()
    evidence=Path(a.evidence);r=json.loads(evidence.read_text());assert r['evidence_audit']['accepted']
    row=next(v for v in r['rows'] if v['key']==a.key and v['panel']==a.panel)
    assert row['kind']=='trained' and row['status']=='ok'
    history=C.HERE/row['history_path'];directory=history.parent
    state=directory/f'{row["key"]}_state.npz';coords=directory/f'{row["key"]}_coordinates.npz'
    with np.load(state) as v:lev=v['lev'];idx=v['idx'];coef=v['u']
    with np.load(coords) as v:
        assert np.array_equal(v['lev'],lev) and np.array_equal(v['idx'],idx)
        reduced=v['reduced'];latent=v['latent']
    speed,omega,lo,h=raster(lev,idx,coef)
    fig,axs=plt.subplots(2,1,figsize=(12,5.5),constrained_layout=True)
    for ax,field,title,clim,cmap in zip(axs,(speed,omega),('Velocity magnitude','Vorticity and active trained-leaf boundaries'),((0,1.8),(-35,35)),('viridis','RdBu_r')):
        im=ax.imshow(field,origin='lower',extent=(0,2.2,0,.41),aspect='equal',vmin=clim[0],vmax=clim[1],cmap=cmap)
        ax.add_patch(Circle((.2,.2),.05,fc='white',ec='black',lw=.8,zorder=5))
        ax.set(xlabel='Channel x',ylabel='Channel y',title=title,xlim=(0,1.85),ylim=(0,.41))
        fig.colorbar(im,ax=ax,shrink=.75,pad=.01)
    lines=[]
    for ll,hh in zip(lo[reduced],h[reduced]):
        x,y=ll;hx,hy=hh;lines.append([(x,y),(x+hx,y),(x+hx,y+hy),(x,y+hy),(x,y)])
    axs[1].add_collection(LineCollection(lines,colors='#00d98b',linewidths=.5))
    re=row['invocation_config']['re'];tol=row['setting'].split(':')[1]
    fig.suptitle(f'Trained cylinder leaves: Reynolds {re:g}, threshold {tol}, final developed state')
    target=C.HERE/'figures'/f'{a.name}.png';target.parent.mkdir(exist_ok=True);fig.savefig(target,dpi=180);plt.close(fig)
    eligible=(lo[:,0]>=.26)&((lo+h)[:,0]<=1.8)&(lo[:,1]>0)&((lo+h)[:,1]<.41)&(lev<=2)
    assert np.all(eligible[reduced])
    record=dict(evidence_sha256=C.sha(evidence),state_sha256=C.sha(state),coordinates_sha256=C.sha(coords),
                model_sha256=row['model_sha256'],force_admitted=row['force_admitted'],
                final_leaves=len(lev),final_trained_leaves=int(reduced.sum()),
                final_trained_by_level={str(int(l)):int(np.sum(reduced&(lev==l))) for l in np.unique(lev[reduced])},
                trained_latent_norm=float(np.linalg.norm(latent[reduced])),all_trained_in_declared_wake_region=True,
                figure_sha256=C.sha(target),note='Final-state visualization only; mean evolved counts and cost use the complete invocation, not this snapshot.')
    C.save(C.HERE/'evidence'/f'{a.name}.json',record);print(record)
if __name__=='__main__':main()
