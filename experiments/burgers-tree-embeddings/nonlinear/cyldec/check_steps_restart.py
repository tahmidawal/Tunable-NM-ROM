"""Short local CFL stress from an owned state; no benchmark/admission claim."""
import common as C
import argparse,time
import numpy as np
import jax,jax.numpy as jnp
from implicit import Solver
from atree import dg

def main():
    a=argparse.ArgumentParser();a.add_argument('checkpoint');v=a.parse_args();start=time.perf_counter()
    from pathlib import Path
    path=Path(v.checkpoint).resolve();assert path.is_relative_to(C.HERE/'out') and not path.name.startswith('test')
    with np.load(path) as f:l=f['lev'];idx=f['idx'];u0=f['u'];p0=f['p'];initial_time=float(f['t'])
    sv=Solver(p=u0.shape[-1]-1,lmax=int(l.max()),poisson_tol=1e-9)
    mesh,pref,g,info,u,p=sv.setup(l,idx,u0);p=p.at[:p0.size].set(p0.ravel());vg=sv.viscous(l,idx)
    records=[];small=None;small_force=None
    for factor in (.4,.8,1.6,3.2,6.4):
        sv.dt_factor=factor;end=.004;n=int(np.ceil(end/sv.timestep(mesh,u)));dt=end/n
        new,old,pp,phi,dto,ip,iv,ep,ev,tent=sv.advance_im(u,u,p,jnp.zeros_like(p),jnp.array(0.),mesh.invh,mesh.geo,g,vg,dt,n)
        new.block_until_ready();nu=np.asarray(new);hist=sv.diagnostics(end,l,idx,new,pp,pref,mesh,g)
        if small is None:small=nu.copy();small_force=np.array(hist[1:4])
        gap=np.linalg.norm(nu-small)/np.linalg.norm(small)
        record=dict(factor=factor,steps=n,dt=dt,finite=bool(np.isfinite(nu).all()),max_coefficient=float(abs(nu).max()),
                    unweighted_coefficient_gap=float(gap),final_cd=hist[1],final_cl=hist[2],final_dp=hist[3],
                    force_gap_to_smallest=(np.array(hist[1:4])-small_force).tolist(),weak_divergence=hist[5],poisson_residual=float(ep),velocity_residual=float(ev))
        records.append(record);print(record,flush=True)
    C.save(C.HERE/'evidence/steps_restart.json',dict(meta=C.metadata(),checkpoint_sha256=C.sha(path),initial_time=initial_time,
           simulated_time=end,rows=records,local_elapsed_seconds=time.perf_counter()-start,
           note='Local restart stress only, not full-trajectory accuracy or table timing. Independent complete-run cluster step sweep still required.'))
if __name__=='__main__':main()
