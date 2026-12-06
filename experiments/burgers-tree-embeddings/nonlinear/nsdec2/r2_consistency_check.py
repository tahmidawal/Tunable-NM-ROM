"""Initial native weak-rate consistency against independent analytic derivatives.

This is a local numerical fixture, never a benchmark time. Uniform mesh
refinement isolates the spatial action from the adaptive indicator.
"""
import argparse,time
import numpy as np
import common as C
import jax.numpy as jnp
from atree import dg,tree as T
from treeops import geometry,make_poisson,make_action
from bench import ns_cases as NS


def physical_rate(points,case):
    x,y=points[...,0],points[...,1];rho=case['rho'];delta=case['delta'];k=2*np.pi
    low=y<=.5;sgn=np.where(low,1.,-1.);arg=np.where(low,rho*(y-.25),rho*(.75-y));t=np.tanh(arg);s=1/np.cosh(arg)**2
    u,v=NS.velocity(x,y,case);wx=-delta*k*k*np.sin(k*x);wy=2*rho*rho*s*t
    wxx=-delta*k**3*np.cos(k*x);wyy=2*sgn*rho**3*s*(1-3*t*t)
    return -u*wx-v*wy+case['nu']*(wxx+wyy)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--q',type=int,choices=[4,8],default=4);ap.add_argument('--levels',default='4,5,6');a=ap.parse_args()
    ref=dg.Ref(a.q-1,2*a.q);pr=dg.Ref(5,2*a.q);truthref=dg.Ref(a.q-1,32)
    psi_ids=np.array([i*6+j for i in range(min(a.q,6)) for j in range(min(a.q,6))])
    omega_ids=np.array([i*a.q+j for i in range(min(a.q,6)) for j in range(min(a.q,6))])
    poisson,_=make_poisson(1e-9,800);action=make_action(ref,NS.CASES[1]['nu'],pr);advection=make_action(ref,0.,pr);rows=[];started=time.perf_counter()
    for level in map(int,a.levels.split(',')):
        lev,idx=T.uniform(level,2);mesh,g=geometry(pr,lev,idx)
        points=dg.points(ref,2,lev,idx);w=NS.vorticity(points[...,0],points[...,1],NS.CASES[1]);coeff=dg.napply(w,[ref.Bt]*2)
        raw=np.zeros((mesh.Lp,a.q,a.q));raw[:mesh.L]=coeff
        load=np.zeros((mesh.Lp,36));load[:,psi_ids]=raw.reshape(-1,a.q*a.q)[:,omega_ids]
        psi,it,res=poisson(jnp.asarray(load),jnp.zeros_like(jnp.asarray(load)),g)
        rate=np.asarray(action(jnp.asarray(raw),psi.reshape(-1,6,6),mesh.invh,mesh.geo))[:mesh.L]
        adv=np.asarray(advection(jnp.asarray(raw),psi.reshape(-1,6,6),mesh.invh,mesh.geo))[:mesh.L]
        truthpoints=dg.points(truthref,2,lev,idx);target=dg.napply(physical_rate(truthpoints,NS.CASES[1]),[truthref.Bt]*2)
        ta=dg.napply(physical_rate(truthpoints,dict(NS.CASES[1],nu=0.)),[truthref.Bt]*2)
        pc=np.asarray(psi)[:mesh.L].reshape(-1,6,6);pb=pr.phi(truthref.x);pd=pr.dphi(truthref.x)
        uv=(dg.napply(pc,[pb,pd])*2**level,-dg.napply(pc,[pd,pb])*2**level);exact=NS.velocity(truthpoints[...,0],truthpoints[...,1],NS.CASES[1])
        weights=truthref.w[:,None]*truthref.w[None,:]
        ve=float(np.sqrt(sum(np.sum((u-v)**2*weights) for u,v in zip(uv,exact))/sum(np.sum(v*v*weights) for v in exact)))
        error=float(np.linalg.norm(rate-target)/np.linalg.norm(target));mass=float(abs(np.sum(rate[:,0,0])*4.**-level))
        row=dict(level=level,relative_weak_rate_error=error,advection_error=float(np.linalg.norm(adv-ta)/np.linalg.norm(ta)),diffusion_error=float(np.linalg.norm(rate-adv-target+ta)/np.linalg.norm(target-ta)),velocity_error=ve,circulation_rate=mass,poisson_residual=float(res),iterations=int(it));rows.append(row);print(row,flush=True)
        C.save(C.HERE/f'out/r2_consistency_q{a.q}.json',dict(case=NS.CASES[1],q=a.q,psi_q=6,rows=rows,diagnostic='analytic initial weak-rate consistency; not an evolved benchmark',status='in progress'))
        assert np.isfinite(error) and mass<1e-9 and float(res)<2e-8
        if time.perf_counter()-started>45:break
    converged=rows[-1]['relative_weak_rate_error']<rows[0]['relative_weak_rate_error']/2
    C.save(C.HERE/f'out/r2_consistency_q{a.q}.json',dict(case=NS.CASES[1],q=a.q,psi_q=6,rows=rows,diagnostic='analytic initial weak-rate consistency; not an evolved benchmark',converged=converged))
    assert converged

if __name__=='__main__':main()
