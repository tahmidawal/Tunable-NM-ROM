"""Same-allocation rerun of the released weakly compressible cylinder method.

Geometry, boundary data and solver call are copied from released
scripts/run_cylinder.py. Additional work is measurement and raw retention.
No changes are made to the released source or its time integrator.
"""
import common as C
import argparse,time,traceback
from pathlib import Path
import numpy as np
import jax
from bench import cylinder_case as CY
from atree import dg,solver as S
from job_poly import burn
from measure import Observer,assess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--plan',default='3:.01:5:.1')
    ap.add_argument('--re',type=float,default=100.);ap.add_argument('--end',type=float,default=8.);ap.add_argument('--repeat',type=int,default=4)
    ap.add_argument('--smooth',type=float,default=.15);ap.add_argument('--inset',type=float,default=2.);ap.add_argument('--eta',type=float,default=5e-5)
    ap.add_argument('--clear-cache',action='store_true');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    result=dict(meta=C.metadata(),config=vars(a),status='running',rows=[]);C.save(out/'result.json',result)
    L=np.asarray(CY.LENGTHS);R=np.asarray(CY.ROOTS)
    for spec in a.plan.split(';'):
        constructed=time.perf_counter();p,tol,lmax,mach=spec.split(':');p=int(p);tol=float(tol);lmax=int(lmax);mach=float(mach)
        c=CY.UMAX/mach;hf=(L/R).min()/2**lmax;delta=a.smooth*hf
        solid=lambda pts:.5*(1-np.tanh((CY.distance(pts)+a.inset*delta)/delta))
        def mask(pts):
            s=np.clip((pts[:,0]-(L[0]-.4))/.4,0.,1.)
            return np.stack([solid(pts),6.*c/.4*s*s])
        def keep(lev,idx):
            h=(L/R)[None]*2.**-lev[:,None];lo=idx*h;hi=lo+h;cx=np.asarray(CY.CENTER)[None]
            near=np.hypot(*np.maximum(np.maximum(lo-cx,cx-hi),0.).T);far=np.hypot(*np.maximum(abs(lo-cx),abs(hi-cx)).T)
            return (near<=CY.RADIUS+1.5*hf)&(far>=CY.RADIUS-1.5*hf)
        wall=np.asarray([0,1,1]);zero=lambda pts:np.zeros((3,len(pts)))
        bc={(0,0):(np.asarray([0,2,2]),lambda pts:np.stack([0*pts[:,1],CY.inflow(pts[:,1]),0*pts[:,1]])),
            (0,1):(np.asarray([2,0,0]),lambda pts:np.stack([1+0*pts[:,1],0*pts[:,1],0*pts[:,1]])),(1,0):(wall,zero),(1,1):(wall,zero)}
        def initial(pts):
            x,y=pts[:,0],pts[:,1];f=1-solid(pts);kick=.2*np.exp(-((x-.35)**2+(y-.2)**2)/.05**2)*np.sin(np.pi*y/L[1])
            return np.stack([1+0*x,f*CY.inflow(y),f*kick])
        ref=dg.Ref(p);w=np.outer(ref.w,ref.w);hist=[];weighted=[0.,0.];observer=None;last=[0.]
        def monitor(t,lev,idx,coef,mesh):
            m=dg.napply(coef[:,1:3],[ref.B]*2);f=((mesh.chi_np[:,0]*w[None])[:,None]*m).sum((2,3))
            force=(f*mesh.h.prod(1)[:,None]).sum(0)/a.eta*20
            pr=c*c*(dg.evaluate(ref,2,lev,idx,coef[:,:1],[CY.FRONT,CY.BACK],R,L)[0]-1)
            hist.append([float(t),float(force[0]),float(force[1]),float(pr[0]-pr[1]),len(lev)])
            weighted[1]+=(t-weighted[0])*len(lev);weighted[0]=t;observer.sample(t)
            if t-last[0]>=.5-1e-12:
                observer.history=hist;observer.checkpoint(out/f'{key}_partial_history.npz');last[0]=t
        sv=S.weakly_compressible(2,p,.1/a.re,c,eta=a.eta,periodic=False,lmax=lmax,lmin=0,tol=tol,buffer=1,regrid_every=16,cfl=.7,
             scale=[1.,CY.UMAX,CY.UMAX],roots=CY.ROOTS,lengths=CY.LENGTHS,bc=bc,mask=mask,keep_fine=keep,monitor=monitor)
        configuration_seconds=time.perf_counter()-constructed
        outputs=[float(t) for t in np.arange(.5,a.end,.5)]+[a.end]
        for rep in range(a.repeat):
            key=f'released_p{p}_tol{tol:g}_L{lmax}_Ma{mach:g}_rep{rep}'
            row=dict(key=key,kind='released',scheme='weakly_compressible',setting=spec,repeat=rep,status='running');result['rows'].append(row);C.save(out/'result.json',result)
            hist.clear();weighted[:]=[0.,0.];last[0]=0.
            try:
                if rep==0 and a.clear_cache:jax.clear_caches()
                burn();observer=Observer(configuration_seconds if rep==0 else 0.);saved,info=sv.run(initial,outputs,log=key)
                h=np.asarray(hist);np.savez_compressed(out/f'{key}_history.npz',t=h[:,0],cd=h[:,1],cl=h[:,2],dp=h[:,3],leaves=h[:,4])
                lev,idx,coef=saved[a.end];np.savez_compressed(out/f'{key}_state.npz',lev=lev,idx=idx,conserved=coef)
                assessment=assess(h,CY.REFERENCE if a.re==100. else None)
                info['solve_wall_seconds']=info.pop('wall_seconds');info['original_batch_mean_leaves']=info['mean_leaves'];info['original_batch_mean_unknowns']=info['mean_unknowns']
                info['mean_leaves']=weighted[1]/a.end;info['mean_unknowns']=3*(p+1)**2*info['mean_leaves']
                row.update(status='ok',**assessment,**observer.finish(a.end),**info)
            except Exception as exc:
                traceback.print_exc();row.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
                if observer is not None and hist:observer.history=hist;observer.checkpoint(out/f'{key}_partial_history.npz')
            C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
