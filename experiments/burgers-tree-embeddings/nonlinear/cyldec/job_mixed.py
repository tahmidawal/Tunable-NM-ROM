"""Complete-run threshold ladder for trained, POD and matched polynomial leaves."""
import common as C
from step_schedule import Schedule
import argparse,json,pickle,time,traceback
from pathlib import Path
import numpy as np
import jax
from mixed import Solver
from bench import cylinder_case as CY
from job_poly import burn
from measure import Observer,assess
import freeze

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--pressure-backend',choices=['cg','direct'],default='cg');ap.add_argument('--startup-factor',type=float,default=.8);ap.add_argument('--startup-until',type=float,default=0.);ap.add_argument('--clear-cache',action='store_true',help='Clear JAX caches before each setting first repeat; retain fresh warm repeats afterwards');ap.add_argument('--model');ap.add_argument('--kinds',default='poly,trained,pod')
    ap.add_argument('--tolerances',default='.03,.01,.003,.001');ap.add_argument('--lmax',type=int,default=5);ap.add_argument('--reduced-max-level',type=int,default=2)
    ap.add_argument('--end',type=float,default=8.);ap.add_argument('--re',type=float,default=100.);ap.add_argument('--repeat',type=int,default=1)
    ap.add_argument('--dt-factor',type=float,default=.8);ap.add_argument('--poisson-tol',type=float,default=1e-7);ap.add_argument('--regrid-time',type=float,default=.05)
    ap.add_argument('--reference-statistics');ap.add_argument('--frozen-protocol')
    ap.add_argument('--q',type=int,default=8);ap.add_argument('--base',type=int,default=4)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.pressure_backend=='direct':
        from direct_mixed import Solver as FlowSolver
    else:FlowSolver=Solver
    model_started=time.perf_counter();artifact=None;model_hash=None
    if a.model:
        model_path=Path(a.model);assert not model_path.name.lower().startswith('test')
        with model_path.open('rb') as f:artifact=pickle.load(f)
        assert artifact.get('training_reynolds') and not set(artifact['training_reynolds'])&{95.,100.};model_hash=C.sha(model_path)
        a.q=int(artifact['q']);a.base=int(artifact['base'])
    model_seconds=time.perf_counter()-model_started
    assert artifact is not None or a.kinds in ('poly','bubble'),'trained and POD rows require an independently trained artifact'
    reference=CY.REFERENCE if a.re==100. else None;reference_hash=None
    if a.reference_statistics:
        assert a.re!=100.,'Re100 always uses the fixed published benchmark'
        file=Path(a.reference_statistics);r=json.loads(file.read_text());assert r['reynolds']==a.re and r['qualified_reference']
        reference=r['statistics'];reference_hash=C.sha(file)
    freeze_hash=freeze.validate(vars(a),model_hash)
    storage=None if artifact is None else dict(
        trained_parameters=sum(v.size for v in jax.tree_util.tree_leaves(artifact['params'])),
        pod_parameters=sum(v.size for v in artifact['pod'].values()),
        scalar_bytes=8,latent_dimension=int(artifact['k']),
        note='Stored model parameters are auxiliary; polynomial controls load the artifact only to use the identical representation orders.')
    result=dict(meta=C.metadata(),config=vars(a),model_sha256=model_hash,model_storage=storage,reference=reference,reference_sha256=reference_hash,frozen_protocol_sha256=freeze_hash,status='running',rows=[])
    C.save(out/'result.json',result)
    for kind in a.kinds.split(','):
        assert kind in ('poly','trained','pod','bubble')
        constructed=time.perf_counter();sv=FlowSolver(artifact=artifact,kind=kind,q=a.q,base=a.base,lmax=a.lmax,tol=.01,re=a.re,dt_factor=a.dt_factor,poisson_tol=a.poisson_tol,
                  regrid_time=a.regrid_time,reduced_max_level=a.reduced_max_level)
        configuration_seconds=time.perf_counter()-constructed+model_seconds;first=True
        for tol in map(float,a.tolerances.split(',')):
            sv.tol=tol
            for rep in range(a.repeat):
                key=f'{kind}_tol{tol:g}_rep{rep}';row=dict(key=key,kind=kind,setting=f'{sv.ref.p}:{tol:g}:{a.lmax}',repeat=rep,status='running',
                    leaf_enrichment_dimension=sv.space.k,leaf_low_velocity_coefficients=2*sv.ref.P**2,leaf_output_order=sv.space.q,
                    enrichment_description='Full untrained polynomial solenoidal complement' if kind=='bubble' else kind)
                result['rows'].append(row);C.save(out/'result.json',result)
                observer=None;schedule=Schedule(sv,a.dt_factor,a.startup_factor,a.startup_until)
                try:
                    last=[0.]
                    def checkpoint(t,lev,idx,u,p):
                        schedule.update(t);observer.sample(t)
                        if t-last[0]<.5-1e-12:return
                        last[0]=t;tmp=out/f'{key}_checkpoint.tmp.npz';np.savez_compressed(tmp,t=t,lev=lev,idx=idx,u=u,p=p);tmp.replace(out/f'{key}_checkpoint.npz')
                        observer.checkpoint(out/f'{key}_partial_history.npz')
                        row['progress_time']=t;C.save(out/'result.json',result)
                    if a.clear_cache and rep==0:jax.clear_caches()
                    burn();observer=Observer(configuration_seconds if first else 0.);first=False;unwatch=observer.watch(sv);state,info=sv.run(a.end,.002,log=key,snapshot=checkpoint)
                    hist=np.asarray(info.pop('history'));np.savez_compressed(out/f'{key}_history.npz',t=hist[:,0],cd=hist[:,1],cl=hist[:,2],dp=hist[:,3],leaves=hist[:,4],divergence=hist[:,5])
                    np.savez_compressed(out/f'{key}_state.npz',lev=state[0],idx=state[1],u=state[2],p=state[3]);np.savez_compressed(out/f'{key}_coordinates.npz',**sv.last_coordinates)
                    assessment=assess(hist,reference)
                    info['solve_wall_seconds']=info.pop('wall_seconds');measured=observer.finish(a.end)
                    info['mean_pressure_coefficients']=info['mean_leaves']*(sv.pressure_degree+1 if sv.pressure_degree is not None else sv.ref.p)**2
                    row.update(status='ok',time_step_schedule=schedule.events,**assessment,**measured,trained_flow_model=kind=='trained',
                               mean_trained_leaves=info['mean_reduced_leaves'] if kind=='trained' else 0,
                               mean_latent_unknowns=sv.space.k*info['mean_reduced_leaves'] if kind in ('trained','pod') else 0,
                               mean_polynomial_bubble_unknowns=sv.space.k*info['mean_reduced_leaves'] if kind=='bubble' else 0,
                               mean_low_velocity_unknowns=2*sv.ref.P**2*info['mean_leaves'],**info)
                except Exception as exc:
                    traceback.print_exc();row.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
                    if observer is not None and observer.history:
                        observer.checkpoint(out/f'{key}_partial_history.npz');row['last_observed_time']=observer.history[-1][0]
                if 'unwatch' in locals():unwatch();del unwatch
                C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
