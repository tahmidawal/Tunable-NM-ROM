"""Same-job development sweeps, raw timing repetitions, and released controls."""
import argparse
import os
import pickle
import subprocess
import threading
import time
import traceback
from pathlib import Path
import numpy as np
import common as C
import jax
import jax.numpy as jnp
from solver import Solver
import spectral
from bench import ns_cases as NS, ns_spectral as NR
from atree import solver as RELEASE, dg
import nscommon
from scipy.ndimage import map_coordinates
jax.config.update('jax_enable_x64',True)


class Contention:
    def __init__(self):
        self.records=[];self.stop=threading.Event()
    def sample(self):
        text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True)
        apps=[line.split(', ') for line in text.strip().splitlines() if line.strip()]
        own={r[0] for r in apps if len(r)>1 and r[1]==str(os.getpid())}
        foreign=[r for r in apps if r[0] in own and r[1]!=str(os.getpid())]
        self.records.append(dict(time=time.time(),own_gpu=sorted(own),foreign=foreign))
    def loop(self):
        while not self.stop.wait(2):self.sample()
    def __enter__(self):
        self.sample();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();self.sample()


@jax.jit
def burn_kernel(x):
    return jax.lax.fori_loop(0,40,lambda _,y:jnp.tanh(y@x/32),x)


def burn():
    x=jnp.ones((512,512),dtype=jnp.float64)*.03
    t=time.perf_counter()
    while time.perf_counter()-t<1.:
        burn_kernel(x).block_until_ready()


def references(case,N=1024):
    path=Path(nscommon.NS_REFS)/f"{case['case']}.npz"
    assert path.name in ('nsA_thick.npz','nsB_thin.npz')
    src=np.load(path)
    ref=[NR.velocity_grid(wh,int(src['store']),N)[:2] for wh in src['vorticity_hat']]
    return ref,np.asarray(src['pressure0']),C.sha(path)


def relative(a,b):
    return float(np.sqrt(sum(np.sum((x-y)**2) for x,y in zip(a,b))/sum(np.sum(y*y) for y in b)))


def score_tree(sv,saved,ref):
    _,velocity=spectral.operators(1024,sv.nu,False)
    return [relative(tuple(np.asarray(x) for x in velocity(jnp.asarray(sv.render_numpy(st,1024)))),rr) for st,rr in zip(saved,ref)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--cases',default='nsA_thick,nsB_thin')
    ap.add_argument('--modes',default='poly,dec,pod')
    ap.add_argument('--model',default='k8')
    ap.add_argument('--grids',default='128,256')
    ap.add_argument('--tols',default='0.001,0.0003,0.0001,0.00003')
    ap.add_argument('--p',type=int,default=3)
    ap.add_argument('--lmin',type=int,default=2)
    ap.add_argument('--lmax',type=int,default=5)
    ap.add_argument('--check-dt',type=float,default=.025)
    ap.add_argument('--dt-factor',type=float,default=1.)
    ap.add_argument('--linear-dt-factor',type=float,default=None,help='optional separately qualified step for polynomial/POD controls')
    ap.add_argument('--predictor',type=float,default=.025)
    ap.add_argument('--sensor-mode',choices=['euler','tangent'],default='euler')
    ap.add_argument('--leaf-policy',choices=['enrich','economical'],default='enrich')
    ap.add_argument('--base-p',type=int,choices=[0,1,2],default=0,help='independent low polynomial moments on decoder leaves; POD remains equal-size')
    ap.add_argument('--fit-iters',type=int,default=8)
    ap.add_argument('--adapt',type=int,default=1)
    ap.add_argument('--repeats',type=int,default=3,help='includes one cold pass')
    ap.add_argument('--released',default='3:0.01:7;3:0.003:7')
    ap.add_argument('--mach',type=float,default=.05)
    ap.add_argument('--end',type=float,default=1.2)
    a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    result=dict(meta=C.metadata(),config=vars(a),status='running',rows=[])
    modes=a.modes.split(',');model=None
    if any(m in ('dec','pod') for m in modes):
        path=C.SHARED/'models'/f'model_{a.model}.pkl'
        with path.open('rb') as f:model=pickle.load(f)
        result['model_sha256']=C.sha(path)
        architecture=model.get('architecture','standard')
        result['model_summary']=dict(k=model['k'],q=model['q'],width=model['width'],architecture=architecture,
                                     leaf_dimension=model['k']+(a.base_p+1)**2+(architecture!='homogeneous'))
    outputs=[t for t in NS.OUTPUTS if t<=a.end+1e-12]
    assert outputs and outputs[-1]==a.end,'end must be a benchmark output time'
    result['output_times']=[0.]+outputs
    result['initial_field_evaluation_timed']=True
    def persist(row):
        result['rows'].append(row);C.save(out/'solve.json',result)
        print({k:v for k,v in row.items() if k!='repetitions'},flush=True)
    for case in NS.CASES:
        if case['case'] not in a.cases.split(','):continue
        ref,p0,refhash=references(case);ref=ref[:len(outputs)+1]
        for item in [x for x in a.released.split(';') if x]:
            p,tol,lmax=item.split(':');p=int(p);tol=float(tol);lmax=int(lmax);cs=1/a.mach
            def q0(points):
                u,v=NS.velocity(points[:,0],points[:,1],case)
                r=1+map_coordinates(p0,points.T*p0.shape[0],order=3,mode='grid-wrap')/cs**2
                return np.stack([r,r*u,r*v])
            row=dict(case=case['case'],method='released',setting=item,mach=a.mach,reference_sha256=refhash,repetitions=[])
            try:
                history=[]
                def monitor(t,lev,idx,coef,mesh):history.append((t,len(lev)*3*(p+1)**2))
                sv=RELEASE.weakly_compressible(2,p,case['nu'],cs,lmin=3,lmax=lmax,tol=tol,buffer=1,regrid_every=16,scale=[1.,1.,1.],monitor=monitor)
                for rep in range(a.repeats):
                    history.clear();burn()
                    with Contention() as check:saved,info=sv.run(q0,outputs)
                    e=[]
                    for t,rr in zip([0.]+outputs,ref):
                        lev,idx,coef=saved[t]
                        rho=dg.to_grid(sv.ref,2,lev,idx,coef,1024,0)
                        uv=[dg.to_grid(sv.ref,2,lev,idx,coef,1024,c)/rho for c in (1,2)]
                        e.append(relative(uv,rr))
                    tt=np.array([0.]+[r[0] for r in history])
                    mean=float(np.sum(np.diff(tt)*np.array([r[1] for r in history]))/outputs[-1])
                    row['repetitions'].append(dict(cold=rep==0,errors=e,worst_evolved=max(e[1:]),mean_unknowns=mean,
                                                    released_chunk_mean_unknowns=info['mean_unknowns'],seconds=info['wall_seconds'],
                                                    info=info,unknown_history=list(history),contention=check.records))
                finalize(row)
            except Exception as ex:row.update(status='failed',exception=repr(ex),traceback=traceback.format_exc())
            persist(row)
        for N in map(int,a.grids.split(',')):
            x=(np.arange(N)+.5)/N;X,Y=np.meshgrid(x,x,indexing='ij')
            initial=lambda:NS.vorticity(X,Y,case)
            effective_lmax=min(a.lmax,int(np.log2(N))-2)
            for mode in modes:
                for tol in map(float,a.tols.split(',')):
                    factor=a.linear_dt_factor if mode in ('poly','pod') and a.linear_dt_factor is not None else a.dt_factor
                    row=dict(case=case['case'],method=mode,N=N,tol=tol,p=a.p,lmin=a.lmin,lmax=effective_lmax,requested_lmax=a.lmax,dt_factor=factor,reference_sha256=refhash,repetitions=[])
                    try:
                        sv=Solver(case['nu'],N=N,p=a.p,model=model if mode!='poly' else None,leaf=mode,tol=tol,
                                  lmin=a.lmin,lmax=effective_lmax,check_dt=a.check_dt,
                                  fit_iters=a.fit_iters,adapt=bool(a.adapt),predictor=a.predictor,sensor_mode=a.sensor_mode,
                                  leaf_policy=a.leaf_policy,base_p=a.base_p)
                        sv.dt*=factor
                        for rep in range(a.repeats):
                            burn()
                            with Contention() as check:saved,info=sv.run(initial,outputs)
                            errs=score_tree(sv,saved,ref)
                            row['repetitions'].append(dict(cold=rep==0,errors=errs,worst_evolved=max(errs[1:]),
                                                          mean_unknowns=info['mean_unknowns'],seconds=info['wall_seconds'],
                                                          info=info,contention=check.records,
                                                          output_trees=[[{k:g[k] for k in ('level','kind')}|dict(leaves=len(g['ids'])) for g in st] for st in saved]))
                        finalize(row)
                    except Exception as ex:
                        row.update(status='failed',exception=repr(ex),traceback=traceback.format_exc());traceback.print_exc()
                    persist(row)
    result['status']='complete';C.save(out/'solve.json',result)


def finalize(row):
    for r in row['repetitions']:
        assert np.isfinite(r['errors']).all(),f"nonfinite scoring error: {r['errors']}"
    warm=row['repetitions'][1:]
    if not warm:row['status']='cold_only';return
    clean=all(bool(s['own_gpu']) and not s['foreign'] for r in warm for s in r['contention'])
    median=float(np.median([r['seconds'] for r in warm]))
    pick=min(range(len(warm)),key=lambda i:abs(warm[i]['seconds']-median))
    paired=warm[pick]
    row.update(status='ok' if clean else 'contended',warm_seconds_median=median,
               warm_seconds=[r['seconds'] for r in warm],worst_evolved=paired['worst_evolved'],
               mean_unknowns=paired['mean_unknowns'],representative_repeat=pick+1,representative_seconds=paired['seconds'],
               max_repeat_error=max(r['worst_evolved'] for r in warm),
               repeat_error_spread=max(r['worst_evolved'] for r in warm)-min(r['worst_evolved'] for r in warm),
               timing_outliers=int(sum(r['seconds']>1.5*np.median([v['seconds'] for v in warm]) for r in warm)))


if __name__=='__main__':main()
