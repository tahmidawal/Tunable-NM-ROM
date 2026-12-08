"""Polynomial verification driver; raw histories and every attempt retained."""
import common as C
from step_schedule import Schedule
import argparse,time,traceback,itertools
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
from solver import Solver
from bench import cylinder_case as CY
from measure import Observer,assess
import r2_freeze as freeze
import json

def burn(seconds=2.):
    a=jnp.ones((512,512),dtype=jnp.float64);f=jax.jit(lambda x:jnp.sin(x@x/512))
    end=time.perf_counter()+seconds
    while time.perf_counter()<end:a=f(a);a.block_until_ready()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--pressure-backend',choices=['cg','direct'],default='cg');ap.add_argument('--startup-factor',type=float,default=.8);ap.add_argument('--startup-until',type=float,default=0.);ap.add_argument('--clear-cache',action='store_true',help='Clear JAX caches before each setting first repeat; retain fresh warm repeats afterwards');ap.add_argument('--plan',default='3:.01:3');ap.add_argument('--end',type=float,default=1.)
    ap.add_argument('--re',type=float,default=100.);ap.add_argument('--eta',type=float,default=5e-5);ap.add_argument('--smooth',type=float,default=.15)
    ap.add_argument('--inset',type=float,default=2.);ap.add_argument('--dt-factor',type=float,default=.8);ap.add_argument('--poisson-tol',type=float,default=1e-8)
    ap.add_argument('--regrid-time',type=float,default=.025);ap.add_argument('--sample',type=float,default=.002);ap.add_argument('--window',type=float,default=2.)
    ap.add_argument('--repeat',type=int,default=1);ap.add_argument('--no-body',action='store_true');ap.add_argument('--pressure-degree',type=int)
    ap.add_argument('--scheme',choices=['explicit','implicit','both'],default='explicit')
    ap.add_argument('--reference-statistics');ap.add_argument('--frozen-protocol')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    reference=CY.REFERENCE if a.re==100. else None;reference_hash=None;freeze_hash=None
    if a.reference_statistics:
        assert a.re!=100.;file=Path(a.reference_statistics);value=json.loads(file.read_text())
        assert value['reynolds']==a.re and value['qualified_reference'];reference=value['statistics'];reference_hash=C.sha(file)
        freeze_hash=freeze.validate(vars(a),None)
    result=dict(meta=C.metadata(),config=vars(a),reference=reference,reference_sha256=reference_hash,
                frozen_protocol_sha256=freeze_hash,status='running',rows=[]);C.save(out/'result.json',result)
    schemes=['explicit','implicit'] if a.scheme=='both' else [a.scheme]
    for scheme,spec in itertools.product(schemes,a.plan.split(';')):
        if scheme=='implicit':
            if a.pressure_backend=='direct':from direct_implicit import Solver as FlowSolver
            else:from implicit import Solver as FlowSolver
        else:
            assert a.pressure_backend=='cg';FlowSolver=Solver
        p,tol,lmax=spec.split(':');constructed=time.perf_counter();sv=FlowSolver(p=int(p),tol=float(tol),lmax=int(lmax),re=a.re,eta=a.eta,smooth=a.smooth,inset=a.inset,
            dt_factor=a.dt_factor,poisson_tol=a.poisson_tol,regrid_time=a.regrid_time,body=not a.no_body,pressure_degree=a.pressure_degree)
        configuration_seconds=time.perf_counter()-constructed
        for rep in range(a.repeat):
            key=f'{scheme}_p{p}_tol{tol}_L{lmax}_rep{rep}';rec=dict(key=key,scheme=scheme,setting=spec,repeat=rep,status='running')
            result['rows'].append(rec);C.save(out/'result.json',result)
            observer=None;schedule=Schedule(sv,a.dt_factor,a.startup_factor,a.startup_until)
            try:
                last_checkpoint=[0.]
                def checkpoint(t,lev,idx,u,pressure):
                    schedule.update(t);observer.sample(t)
                    if t-last_checkpoint[0]<.5-1e-12:return
                    last_checkpoint[0]=t
                    np.savez_compressed(out/f'{key}_checkpoint.npz',t=t,lev=lev,idx=idx,u=u,p=pressure)
                    observer.checkpoint(out/f'{key}_partial_history.npz')
                    rec['progress_time']=t;C.save(out/'result.json',result)
                if a.clear_cache and rep==0:jax.clear_caches()
                burn();observer=Observer(configuration_seconds if rep==0 else 0.);unwatch=observer.watch(sv);state,info=sv.run(a.end,a.sample,log=key,snapshot=checkpoint);hist=np.asarray(info.pop('history'))
                np.savez_compressed(out/f'{key}_history.npz',t=hist[:,0],cd=hist[:,1],cl=hist[:,2],dp=hist[:,3],leaves=hist[:,4],divergence=hist[:,5])
                np.savez_compressed(out/f'{key}_state.npz',lev=state[0],idx=state[1],u=state[2],p=state[3])
                assessment=assess(hist,reference,a.window)
                info['solve_wall_seconds']=info.pop('wall_seconds')
                measured=observer.finish(a.end,a.window)
                info['mean_pressure_coefficients']=info['mean_leaves']*(sv.pressure_degree+1 if sv.pressure_degree is not None else sv.ref.p)**2
                rec.update(status='ok',time_step_schedule=schedule.events,**assessment,**measured,**info)
                if a.no_body:
                    exact=sv.q0;u0=__import__('atree').dg.project(sv.ref,2,state[0],state[1],exact,2,sv.roots,sv.lengths)
                    rec['poiseuille_coefficient_max_error']=float(np.max(abs(state[2]-u0)))
                print(key,rec.get('statistics'),rec.get('seconds_per_time'),flush=True)
            except Exception as exc:
                traceback.print_exc();rec.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
                if observer is not None and observer.history:
                    observer.checkpoint(out/f'{key}_partial_history.npz');rec['last_observed_time']=observer.history[-1][0]
            if 'unwatch' in locals():unwatch();del unwatch
            C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
