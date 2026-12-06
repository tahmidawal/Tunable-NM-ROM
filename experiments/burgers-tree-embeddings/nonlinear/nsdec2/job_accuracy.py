"""Time-step sensitivity of complete adaptive trajectories, including field gaps.

This is an accuracy diagnostic. Its solve durations are recorded for accounting
but never used as warm benchmark timings. Each mode has the same physical PDE,
quadrature, tree rule, initial state and output times as job_solve.py.
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import common as C
import jax.numpy as jnp
from solver import Solver
import spectral
from bench import ns_cases as NS
from job_solve import references, relative, Contention


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--settings',default='nsA_thick:0.003;nsB_thin:0.001',
                    help='case:threshold entries; optional :mode restricts an entry to one method')
    ap.add_argument('--modes',default='dec,pod,poly')
    ap.add_argument('--factors',default='1,0.5,0.25')
    ap.add_argument('--grid',type=int,default=256)
    ap.add_argument('--lmax',type=int,default=6)
    ap.add_argument('--sensor-mode',default='euler',choices=['euler','tangent'])
    ap.add_argument('--leaf-policy',default='economical',choices=['enrich','economical'])
    ap.add_argument('--fit-iters',type=int,default=8)
    ap.add_argument('--base-p',type=int,default=0)
    ap.add_argument('--check-dt',type=float,default=.025)
    ap.add_argument('--predictor',type=float,default=.025)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    path=C.SHARED/'models'/f'model_{a.model}.pkl'
    with path.open('rb') as f:model=pickle.load(f)
    result=dict(meta=C.metadata(),config=vars(a),model_sha256=C.sha(path),status='running',rows=[])
    factors=list(map(float,a.factors.split(',')))
    assert all(x>0 for x in factors) and len(set(factors))==len(factors)
    for item in a.settings.split(';'):
        parts=item.split(':');assert len(parts) in (2,3),item
        name,tol=parts[:2];tol=float(tol)
        modes=parts[2:] if len(parts)==3 else a.modes.split(',')
        assert all(mode in ('dec','pod','poly') for mode in modes),item
        assert name in ('nsA_thick','nsB_thin')
        case=next(c for c in NS.CASES if c['case']==name)
        ref,_,refhash=references(case)
        x=(np.arange(a.grid)+.5)/a.grid;X,Y=np.meshgrid(x,x,indexing='ij')
        initial=NS.vorticity(X,Y,case)
        _,velocity=spectral.operators(1024,case['nu'],False)
        for mode in modes:
            fields=[];rows=[]
            for factor in factors:
                row=dict(case=name,method=mode,tol=tol,dt_factor=factor,reference_sha256=refhash)
                try:
                    sv=Solver(case['nu'],N=a.grid,p=3,model=model if mode!='poly' else None,
                              leaf=mode,tol=tol,lmin=2,lmax=a.lmax,check_dt=a.check_dt,
                              predictor=a.predictor,sensor_mode=a.sensor_mode,leaf_policy=a.leaf_policy,
                              fit_iters=a.fit_iters,base_p=a.base_p)
                    sv.dt*=factor
                    with Contention() as check:saved,info=sv.run(initial,NS.OUTPUTS)
                    uv=[tuple(np.asarray(v) for v in velocity(jnp.asarray(sv.render_numpy(st,1024)))) for st in saved]
                    errors=[relative(u,r) for u,r in zip(uv,ref)]
                    row.update(status='ok',errors=errors,worst_evolved=max(errors[1:]),
                               info=info,contention=check.records,
                               circulation=[float(sv.render_numpy(st).mean()) for st in saved],
                               output_tree_signature=[[(g['level'],g['kind'],g['ids'].tolist()) for g in st] for st in saved])
                    fields.append(uv)
                except Exception as ex:
                    import traceback
                    row.update(status='failed',exception=repr(ex),traceback=traceback.format_exc())
                    fields.append(None)
                rows.append(row)
                print({k:v for k,v in row.items() if k not in ('info','contention','output_tree_signature')},flush=True)
            for i,row in enumerate(rows):
                row['field_gaps_to_other_steps']=[]
                if fields[i] is not None:
                    for j in range(i+1,len(rows)):
                        if fields[j] is None:continue
                        gap=[relative(u,v) for u,v in zip(fields[i],fields[j])]
                        row['field_gaps_to_other_steps'].append(dict(other_dt_factor=factors[j],
                                                                   relative_velocity_gaps=gap,
                                                                   worst_evolved_gap=max(gap[1:]),
                                                                   same_output_trees=row['output_tree_signature']==rows[j]['output_tree_signature']))
            result['rows']+=rows;C.save(out/'accuracy.json',result)
    result['status']='complete';C.save(out/'accuracy.json',result)


if __name__=='__main__':main()
