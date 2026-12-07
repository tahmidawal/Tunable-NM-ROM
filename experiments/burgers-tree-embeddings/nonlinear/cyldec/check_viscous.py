"""Compare implicit sparse operator against the released weak LDG action."""
import common as C
import numpy as np
import jax,jax.numpy as jnp
from atree import dg,tree as T
from solver import Solver
import viscous as V

def main():
    rows=[]
    for mixed in (False,True):
        sv=Solver(p=3,lmax=2);ref=sv.ref;l,ii=T.uniform(0,2,sv.roots)
        if mixed:
            mark=np.zeros(len(l),bool);mark[4]=True;l,ii,*_=T.regrid(l,ii,mark,np.zeros(len(l),bool),False,sv.roots)
        mesh=dg.Mesh(ref,l,ii,2,False,sv.roots,sv.lengths,sv.bc,sv.mask,2)
        K,f,m=V.assemble(ref,l,ii,sv.roots,sv.lengths,sv.bc,sv.mask,sv.nu,sv.eta)
        Bt=jnp.asarray(ref.Bt)
        def source(U,u,chi):
            target=jnp.stack([chi[:,2],jnp.zeros_like(chi[:,2])],1)
            return dg.apply(-chi[:,:1]/sv.eta*u-chi[:,1:2]*(u-target),[Bt,Bt])
        rhs,_=dg.make_rhs(ref,2,2,lambda u:jnp.zeros((2,)+u.shape),lambda u,k:jnp.zeros(u.shape[:1]+u.shape[2:]),sv.nu,1.,source,sv.bc)
        rng=np.random.default_rng(2026120701);u=rng.normal(size=(mesh.Lp,2,ref.P,ref.P));u[len(l):]=0
        expected=np.asarray(rhs(jnp.asarray(u),mesh.invh,mesh.geo,mesh.chi))[:len(l)]
        x=u[:len(l)].transpose(0,2,3,1).reshape(-1,2)
        actual=((-K@x+f)/m[:,None]).reshape(len(l),ref.P,ref.P,2).transpose(0,3,1,2)
        err=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected));sym=float(np.max(abs((K-K.T).data))) if (K-K.T).nnz else 0.
        g=V.device(K,f,m,ref.P**2);b=jnp.asarray(np.pad(x,((0,g['mass'].size-len(x)),(0,0))))
        solve=V.make_solve();xx,it,res=solve(b,jnp.zeros_like(b),.001,1.5,g)
        rec=dict(mixed=mixed,relative_action_gap=err,symmetry_max=sym,helmholtz_iterations=int(it),helmholtz_residual=float(res));rows.append(rec);print(rec,flush=True)
        assert err<1e-12 and float(res)<2e-10
    C.save(C.HERE/'evidence/viscous.json',dict(meta=C.metadata(),checks=rows))
if __name__=='__main__':main()
