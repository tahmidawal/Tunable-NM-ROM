"""Complete cold/warm threshold invocations of the replacement-state solver."""
import common as C
import argparse,json,pickle,time,traceback
from pathlib import Path
import numpy as np
import jax
from r2_nested_solver import Solver
from job_poly import burn
from step_schedule import Schedule
from measure import Observer,assess
from bench import cylinder_case as CY
import r2_freeze

class Watch(Observer):
    def watch(self,solver):
        original=solver.diagnostics_r2
        def wrapped(*args,**kwargs):
            value=original(*args,**kwargs)
            if not self.history or value[0]>self.history[-1][0]:self.history.append(value)
            return value
        solver.diagnostics_r2=wrapped
        return lambda:setattr(solver,'diagnostics_r2',original)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--model',required=True)
    ap.add_argument('--kinds',default='trained,pod,bubble,poly');ap.add_argument('--tolerances',default='.03,.01,.003,.001')
    ap.add_argument('--lmax',type=int,default=5);ap.add_argument('--reduced-max-level',type=int,default=3)
    ap.add_argument('--end',type=float,default=8.);ap.add_argument('--re',type=float,default=100.);ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--dt-factor',type=float,default=1.6);ap.add_argument('--startup-factor',type=float,default=.8);ap.add_argument('--startup-until',type=float,default=.5)
    ap.add_argument('--native-step-factor',type=float,default=1.6,help='Additional unchanged native-cell advection cap during reduced-step experiments')
    ap.add_argument('--poisson-tol',type=float,default=1e-7);ap.add_argument('--pressure-backend',choices=['direct','cg'],default='direct')
    ap.add_argument('--regrid-time',type=float,default=.05);ap.add_argument('--sample',type=float,default=.002);ap.add_argument('--clear-cache',action='store_true')
    ap.add_argument('--reference-statistics');ap.add_argument('--frozen-protocol');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter();model=Path(a.model)
    assert not model.name.lower().startswith('test')
    with model.open('rb') as f:artifact=pickle.load(f)
    assert artifact.get('hierarchical') is True
    assert artifact['round']==2 and artifact['fixed_moments']==8 and set(artifact['training_reynolds'])=={90.,110.}
    assert artifact['k']>artifact['fixed_moments'],'The learned state must be the majority on every reduced leaf'
    if a.re in (95.,100.):assert artifact.get('interface_control_optimal') is True,'Validate the interface-aware model and optimal POD before target scoring'
    model_hash=C.sha(model);model_seconds=time.perf_counter()-started
    reference=CY.REFERENCE if a.re==100. else None;reference_hash=None
    if a.reference_statistics:
        assert a.re!=100.;file=Path(a.reference_statistics);r=json.loads(file.read_text())
        assert r['reynolds']==a.re and r['qualified_reference'];reference=r['statistics'];reference_hash=C.sha(file)
    freeze_hash=r2_freeze.validate(vars(a),model_hash)
    result=dict(meta=C.metadata(),round=2,config=vars(a),model_sha256=model_hash,reference=reference,
                reference_sha256=reference_hash,frozen_protocol_sha256=freeze_hash,status='running',rows=[],
                model_storage=dict(scalar_bytes=8,trained_parameters=sum(v.size for v in jax.tree_util.tree_leaves(artifact['params'])),
                    pod_parameters=sum(v.size for v in artifact.get('pod_pattern',artifact['pod']).values()),fixed_moments=8,latent_dimension=artifact['k'],
                    note='Weights, fixed matrices, pressure, padding and time-history work arrays are auxiliary; every active fixed/learned coefficient is counted.'))
    C.save(out/'result.json',result)
    for kind in a.kinds.split(','):
        assert kind in ('trained','pod','bubble','poly');constructed=time.perf_counter()
        solver=Solver(artifact,kind=kind,lmax=a.lmax,tol=.01,re=a.re,dt_factor=a.dt_factor,
            poisson_tol=a.poisson_tol,regrid_time=a.regrid_time,reduced_max_level=a.reduced_max_level,pressure_backend=a.pressure_backend,native_step_factor=a.native_step_factor)
        configuration=time.perf_counter()-constructed+model_seconds;first=True
        for tol in map(float,a.tolerances.split(',')):
            solver.tol=tol
            for repeat in range(a.repeat):
                key=f'{kind}_tol{tol:g}_rep{repeat}'
                row=dict(key=key,kind=kind,scheme='nested_replacement',setting=f'2:{tol:g}:{a.lmax}',repeat=repeat,status='running',
                    replacement_state=True,leaf_native_coefficients=18,minimum_leaf_fixed_reduced_coordinates=8,
                    fixed_coordinates_vary_with_finer_faces=True,adaptive_rank=True,rank_options=solver.space.rank_options.tolist() if kind in ('trained','pod') else None,leaf_reduced_dimension=solver.space.k,leaf_output_order=solver.space.q)
                result['rows'].append(row);C.save(out/'result.json',result);observer=None;unwatch=None
                schedule=Schedule(solver,a.dt_factor,a.startup_factor,a.startup_until)
                try:
                    last=[0.]
                    def checkpoint(t,lev,idx,u,p):
                        schedule.update(t);observer.sample(t)
                        if t-last[0]<.5-1e-12:return
                        last[0]=t;tmp=out/f'{key}_checkpoint.tmp.npz'
                        np.savez_compressed(tmp,t=t,lev=lev,idx=idx,u=u,p=p);tmp.replace(out/f'{key}_checkpoint.npz')
                        observer.checkpoint(out/f'{key}_partial_history.npz');row['progress_time']=t;C.save(out/'result.json',result)
                    if a.clear_cache and repeat==0:jax.clear_caches()
                    burn();observer=Watch(configuration if first else 0.);first=False;unwatch=observer.watch(solver)
                    state,info=solver.run(a.end,a.sample,log=key,snapshot=checkpoint)
                    hist=np.asarray(info.pop('history'));np.savez_compressed(out/f'{key}_history.npz',t=hist[:,0],cd=hist[:,1],cl=hist[:,2],dp=hist[:,3],leaves=hist[:,4],divergence=hist[:,5])
                    np.savez_compressed(out/f'{key}_state.npz',lev=state[0],idx=state[1],u=state[2],p=state[3])
                    np.savez_compressed(out/f'{key}_coordinates.npz',**solver.last_coordinates)
                    coords=solver.last_coordinates;rr=coords['reduced']
                    unused=np.arange(18)[None,:]>=coords['fixed_count'][rr,None]
                    assert np.max(abs(coords['backbone'][rr][unused]),initial=0.)==0.,'Hidden evolved polynomial coordinates on reduced leaves'
                    assert np.max(abs(coords['latent'][~rr]),initial=0.)==0.,'Hidden latent state on native leaves'
                    if kind in ('trained','pod'):
                        assert np.all(coords['rank'][rr]>coords['fixed_count'][rr])
                        inactive=np.arange(solver.space.k)[None,:]>=coords['rank'][rr,None]
                        assert np.max(abs(coords['latent'][rr][inactive]),initial=0.)==0.,'Hidden evolved coordinates above the selected rank'
                    if kind=='bubble':
                        free=solver.space.bank_np['free_count'][coords['pattern'][rr]]
                        unused=np.arange(solver.space.k)[None,:]>=free[:,None]
                        assert np.max(abs(coords['latent'][rr][unused]),initial=0.)==0.
                    assessment=assess(hist,reference,max_error=.01);info['solve_wall_seconds']=info.pop('wall_seconds')
                    info['mean_pressure_coefficients']=4*info['mean_leaves']
                    row.update(status='ok',time_step_schedule=schedule.events,**assessment,**observer.finish(a.end),**info,
                        trained_flow_model=kind=='trained',final_latent_norm=float(np.linalg.norm(coords['latent'][rr])),
                        final_reduced_leaves=int(rr.sum()),inactive_fixed_max=0.,inactive_latent_max=0.)
                except Exception as exc:
                    traceback.print_exc();row.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
                    if observer is not None and observer.history:
                        observer.checkpoint(out/f'{key}_partial_history.npz');row['last_observed_time']=observer.history[-1][0]
                finally:
                    if unwatch is not None:unwatch()
                C.save(out/'result.json',result)
    result['status']='complete' if all(r['status']=='ok' for r in result['rows']) else 'complete_with_failures'
    C.save(out/'result.json',result)
if __name__=='__main__':main()
