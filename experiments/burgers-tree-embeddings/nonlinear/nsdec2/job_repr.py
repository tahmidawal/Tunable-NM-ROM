"""Representation-only development sweep; no evolved accuracy claims."""
import argparse
import pickle
import time
from pathlib import Path
import numpy as np
import common as C
import jax
import jax.numpy as jnp
from solver import Solver
import spectral
from bench import ns_cases as NS, ns_spectral as NR
import nscommon
jax.config.update('jax_enable_x64',True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--model',default='k8');ap.add_argument('--N',type=int,default=512)
    ap.add_argument('--tols',default='0.001,0.0003,0.0001,0.00003,0.00001')
    ap.add_argument('--lmin',type=int,default=2);ap.add_argument('--lmax',type=int,default=6)
    ap.add_argument('--iters',type=int,default=15);a=ap.parse_args()
    path=C.SHARED/'models'/f'model_{a.model}.pkl'
    with path.open('rb') as f:model=pickle.load(f)
    res=dict(meta=C.metadata(),config=vars(a),model_sha256=C.sha(path),status='running',rows=[])
    result=Path(a.out)/'repr.json'
    _,velocity=spectral.operators(1024,0.,False)
    for case in NS.CASES:
        path=Path(nscommon.NS_REFS)/f"{case['case']}.npz"
        assert path.name in ('nsA_thick.npz','nsB_thin.npz')
        z=np.load(path);K=int(z['store'])
        full=[NR.velocity_grid(w,K,1024) for w in z['vorticity_hat']]
        field=[NR.velocity_grid(NR.truncate(w,K,a.N) if a.N<K else w,a.N,a.N)[2] for w in z['vorticity_hat']]
        for mode in ('poly','pod','dec'):
            for tol in map(float,a.tols.split(',')):
                sv=Solver(case['nu'],N=a.N,model=model if mode!='poly' else None,leaf=mode,tol=tol,
                          lmin=a.lmin,lmax=a.lmax,fit_iters=a.iters)
                rows=[]
                for t,w,rf in zip([0.]+NS.OUTPUTS,field,full):
                    tic=time.perf_counter();groups,stat=sv.project_tree(w)
                    reco=sv.render_numpy(groups,1024)
                    u,v=map(np.asarray,velocity(jnp.asarray(reco)))
                    e=float(np.sqrt(np.sum((u-rf[0])**2+(v-rf[1])**2)/np.sum(rf[0]**2+rf[1]**2)))
                    ew=float(np.linalg.norm(reco-rf[2])/np.linalg.norm(rf[2]))
                    rows.append(dict(time=t,error=e,vorticity_error=ew,
                                     unknowns=sum(len(g['ids'])*g['theta'].shape[1] for g in groups),
                                     leaves=sum(len(g['ids']) for g in groups),
                                     reduced_leaves=sum(len(g['ids']) for g in groups if g['kind']!='poly'),
                                     levels={str(l):sum(len(g['ids']) for g in groups if g['level']==l) for l in range(a.lmin,a.lmax+1)},
                                     diagnostic_seconds=time.perf_counter()-tic))
                row=dict(case=case['case'],method=mode,tol=tol,N=a.N,by_time=rows,worst_evolved=max(r['error'] for r in rows[1:]),
                         mean_unknowns=float(np.mean([r['unknowns'] for r in rows[1:]])))
                res['rows'].append(row);C.save(result,res)
                print({k:v for k,v in row.items() if k!='by_time'},flush=True)
    res['status']='complete';C.save(result,res)


if __name__=='__main__':main()
