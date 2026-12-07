"""Read one explicitly named owned checkpoint; pure NumPy field diagnostics/plot."""
import common as C
import argparse,json
from pathlib import Path
import numpy as np
from solenoidal import table
from bench import cylinder_case as CY

def apply(x,mats):
    for k,m in enumerate(mats):x=np.moveaxis(np.tensordot(x,m,axes=[[x.ndim-2+k],[1]]),-1,x.ndim-2+k)
    return x

def grid(l,idx,coef,roots,n=64):
    out=np.zeros((roots[0]*n,roots[1]*n));q=coef.shape[-1]
    for level in np.unique(l):
        stride=n>>int(level)
        if not stride:raise ValueError('render resolution below finest leaf')
        take=l==level;B=table((np.arange(stride)+.5)/stride,q);v=apply(coef[take],[B,B])
        view=out.reshape(roots[0]*2**int(level),stride,roots[1]*2**int(level),stride).transpose(0,2,1,3)
        view[idx[take,0],idx[take,1]]=v
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('checkpoint');ap.add_argument('--out',required=True);ap.add_argument('--lmax',type=int,required=True)
    ap.add_argument('--smooth',type=float,default=.15);ap.add_argument('--inset',type=float,default=2.);ap.add_argument('--eta',type=float,default=5e-5);a=ap.parse_args()
    path=Path(a.checkpoint);assert not path.name.lower().startswith('test');out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with np.load(path) as v:l=v['lev'];idx=v['idx'];u=v['u'];p=v['p'];t=float(v['t'])
    roots=np.array(CY.ROOTS);lengths=np.array(CY.LENGTHS);h=2.**-l[:,None]*(lengths/roots)[None];q=u.shape[-1]
    x,w=np.polynomial.legendre.leggauss(2*q);x=(x+1)/2;w=w/2;B=table(x,q);D=table(x,q,True)
    points=np.stack([(idx[:,i,None,None]+(x[:,None] if i==0 else x[None,:]))*h[:,i,None,None]+np.zeros((len(l),len(x),len(x))) for i in (0,1)],-1)
    hf=(lengths/roots).min()/2**a.lmax;delta=a.smooth*hf
    chi=.5*(1-np.tanh((CY.distance(points)+a.inset*delta)/delta));vol=h.prod(1);w2=np.outer(w,w)
    uv=apply(u,[B,B]);dx=apply(u,[D,B])/h[:,0,None,None,None];dy=apply(u,[B,D])/h[:,1,None,None,None]
    div=dx[:,0]+dy[:,1];omega=dx[:,1]-dy[:,0]
    weight=vol[:,None,None]*w2[None]*(1-chi)
    force=(uv*chi[:,None]*w2[None,None]*vol[:,None,None,None]).sum((0,2,3))/a.eta*20
    rec=dict(checkpoint=str(path),sha256=C.sha(path),t=t,leaves=len(l),coefficient_max=float(abs(u).max()),velocity_max=float(abs(uv).max()),
             divergence_fluid_rms=float(np.sqrt(np.sum(weight*div**2)/weight.sum())),vorticity_fluid_rms=float(np.sqrt(np.sum(weight*omega**2)/weight.sum())),
             cd=float(force[0]),cl=float(force[1]),note='Single startup checkpoint, not developed force statistics.')
    C.save(out/'diagnostics.json',rec);print(rec)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n=max(64,2**int(l.max()));ux=grid(l,idx,u[:,0],roots,n);uy=grid(l,idx,u[:,1],roots,n);pr=grid(l,idx,p,roots,n)
    om=np.gradient(uy,lengths[0]/ux.shape[0],axis=0)-np.gradient(ux,lengths[1]/ux.shape[1],axis=1)
    fig,axs=plt.subplots(3,1,figsize=(12,7),constrained_layout=True)
    for ax,field,title,cm in zip(axs,[ux,om,pr],['Streamwise velocity','Vorticity (render derivative)','Pressure'],['viridis','RdBu_r','viridis']):
        kwargs={}
        if title.startswith('Vorticity'):lim=np.percentile(abs(field),99);kwargs=dict(vmin=-lim,vmax=lim)
        im=ax.imshow(field.T,origin='lower',extent=[0,*lengths[:1],0,lengths[1]],aspect='equal',cmap=cm,**kwargs)
        ax.add_patch(plt.Circle(CY.CENTER,CY.RADIUS,color='white',ec='black'));ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle(f'Polynomial cylinder startup, t={t:g}; not a developed-flow result')
    fig.savefig(out/'field.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
