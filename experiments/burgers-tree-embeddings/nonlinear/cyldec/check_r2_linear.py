"""Small mixed-face pressure and full weak-operator equivalence fixture."""
import common as C
import numpy as np
import jax,jax.numpy as jnp
from atree import dg,tree as T
from bench import cylinder_case as CY
from solver import Solver
from r2_basis import basis
import r2_linear as L
import hp_flux

def main():
    result=dict(meta=C.metadata(),status='running');target=C.HERE/'evidence/r2-linear-fixture.json';C.save(target,result)
    roots=np.array(CY.ROOTS);lengths=np.array(CY.LENGTHS);ref=dg.Ref(5,12);F,E,proof=basis(6)
    lev,idx=T.uniform(0,2,roots);mark=np.all(idx==[3,1],axis=1)
    lev,idx,_,_=T.regrid(lev,idx,mark,np.zeros(len(lev),bool),False,roots)
    reduced=((lev==1)&(idx[:,0]>=6)&(idx[:,0]<=7))|((lev==0)&np.all(idx==[4,1],axis=1))
    assert reduced.any() and L.finer_neighbor_guard(lev,idx,reduced,roots).any()
    bad=np.all(idx==[4,1],axis=1)&(lev==0)
    assert L.finer_neighbor_guard(lev,idx,bad,roots).any()
    solver=Solver(p=2,lmax=1,re=80.);pref,g,info,B=L.geometry(ref,lev,idx,reduced,F,E,roots,lengths,CY.inflow)
    K,f,vol=L.diffusion(ref,lev,idx,reduced,B,roots,lengths,solver.bc,solver.mask,solver.nu,solver.eta)
    rng=np.random.default_rng(2026120801);b=rng.normal(size=(len(lev),18))*.01;count=np.asarray(g['fixed_count'])[:len(lev)];b[np.arange(18)[None,:]>=count[:,None]]=0.
    fields=np.einsum('nvd,nd->nv',B,b).reshape(-1,2,6,6)
    mesh=dg.Mesh(ref,lev,idx,2,False,roots,lengths,solver.bc,solver.mask,2)
    full=jnp.zeros((mesh.Lp,2,6,6)).at[:len(lev)].set(fields)
    active=np.zeros((mesh.Lp,1,6,6));active[:len(lev),:,:3,:3]=1.;active[:len(lev)][reduced]=1.
    Bt=jnp.asarray(ref.Bt)
    def source(U,u,chi):
        target=jnp.stack([chi[:,2],jnp.zeros_like(chi[:,2])],axis=1)
        return dg.apply(-chi[:,:1]/solver.eta*u-chi[:,1:2]*(u-target),[Bt,Bt])
    rhs=hp_flux.make_rhs(ref,2,2,lambda u:jnp.zeros((2,)+u.shape),lambda u,k:jnp.zeros_like(u[:,k]),solver.nu,1.,source,solver.bc)
    rate=np.asarray(rhs(full,mesh.invh,mesh.geo,mesh.chi,jnp.asarray(active)))[:len(lev)]
    projected=np.einsum('nvd,nv->nd',B,rate.reshape(len(lev),-1))
    assembled=((-K@b.ravel()+f)/np.repeat(vol,18)).reshape(-1,18)
    gap=float(np.linalg.norm(projected-assembled)/np.linalg.norm(projected));assert gap<2e-11,gap
    padded=jnp.asarray(np.pad(b,((0,mesh.Lp-len(lev)),(0,0)))).ravel()
    load=g['D']@padded+g['bc'];phi,_,res=__import__('direct_pressure').make_solver()(load,jnp.zeros_like(load),g)
    corrected=padded-g['imass']*(g['DT']@phi)
    div=float(jnp.linalg.norm(g['D']@corrected+g['bc']));assert div<1e-11,div
    vg=L.device(K,f,vol,reduced,count);vrhs=jnp.asarray(np.r_[np.repeat(vol,18)*b.ravel(),np.zeros((mesh.Lp-len(lev))*18)])
    v,iterations,vres=L.make_velocity_solver()(vrhs,padded,1e-4,1.,vg)
    unused=np.arange(18)[None,:]>=count[reduced,None]
    inactive=np.asarray(v).reshape(-1,18)[:len(lev)][reduced][unused]
    assert np.max(abs(inactive),initial=0.)==0.
    assert float(vres)<1e-9
    result.update(status='passed',basis=proof,pressure=info,weak_diffusion_relative_gap=gap,
        pressure_residual=float(res),projected_weak_divergence=div,
        velocity_residual=float(vres),velocity_iterations=int(iterations),
        inactive_coordinate_max=float(np.max(abs(inactive),initial=0.)),
        reduced_leaves=int(np.sum(reduced)),coarse_fine_interface_extension_active=True,
        note='Synthetic field correctness only; not trained-flow accuracy or comparative timing.')
    C.save(target,result);print({k:v for k,v in result.items() if k!='meta'})
if __name__=='__main__':main()
