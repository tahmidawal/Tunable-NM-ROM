"""Small numerical fixtures; execute locally only through jaxrun."""
import common as C
import argparse,time
import numpy as np
from atree import dg,tree as T
import pressure as P
import jax,jax.numpy as jnp

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(C.HERE/'out/check_projection'));a=ap.parse_args()
    start=time.perf_counter();results=[]
    for mixed in (False,True):
        roots=np.array([3,2]);lengths=np.array([2.2,.41]);ref=dg.Ref(3,8)
        l,ii=T.uniform(0,2,roots)
        if mixed:
            mark=np.zeros(len(l),bool);mark[2]=True;l,ii,*_=T.regrid(l,ii,mark,np.zeros(len(l),bool),False,roots)
        pref,g,info=P.geometry(ref,l,ii,roots,lengths,lambda y:np.ones_like(y))
        n=len(l);vsize=2*ref.P**2;npad=dg.bucket(n)
        u=np.zeros((npad,2,ref.P,ref.P));u[:n,0,0,0]=1
        constant=float(jnp.linalg.norm(g['D']@jnp.asarray(u.ravel())+g['bc']))
        pp=dg.project(pref,2,l,ii,lambda p:(p[:,0]-lengths[0])[None],1,roots,lengths)
        p=np.zeros(npad*pref.P**2);p[:pp.size]=pp.ravel()
        grad=np.asarray(g['imass']*(g['DT']@jnp.asarray(p))).reshape(u.shape)
        graderr=float(np.max(np.abs(grad+u)))
        rng=np.random.default_rng(2026120701);v=jnp.asarray(rng.normal(size=u.size));x=jnp.asarray(rng.normal(size=len(p)))
        adj=float(abs(jnp.dot(x,g['D']@v)-jnp.dot(g['DT']@x,v)))
        solve=P.make_solver(1e-11);rhs=g['D']@v+g['bc'];z,it,res=solve(rhs,jnp.zeros_like(rhs),g)
        corrected=v-g['imass']*(g['DT']@z)
        after=float(jnp.linalg.norm(g['D']@corrected+g['bc'])/jnp.linalg.norm(rhs))
        rec=dict(mixed=mixed,constant_flux_residual=constant,linear_pressure_gradient_max_error=graderr,
                 adjoint_gap=adj,iterations=int(it),poisson_residual=float(res),projected_relative_divergence=after,**info)
        print(rec,flush=True);results.append(rec)
        assert constant<1e-12 and graderr<1e-10 and adj<1e-11 and after<2e-11
    C.save(C.Path(a.out)/'result.json',dict(meta=C.metadata(),checks=results,elapsed_seconds=time.perf_counter()-start))
if __name__=='__main__':main()
