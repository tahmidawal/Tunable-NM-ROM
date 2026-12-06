"""Same-A100 FFT/tree/spectral comparisons with paired costs and step checks."""
import argparse,pickle,time,traceback
from pathlib import Path
import numpy as np
import common as C
import jax
import jax.numpy as jnp
from solver import Solver
from treesolver import TreeSolver
from treesolver_high import HighTreeSolver
from job_solve import references,relative,burn,Contention
from atree import solver as RELEASE,dg
from scipy.ndimage import map_coordinates
from bench import ns_cases as NS,ns_spectral as NR
import spectral
from scorecache import ExactFieldCache,POLICY as SCORE_CACHE_POLICY


def released(case,tolerance,factor,outputs,pressure):
    """Unchanged released acoustic method, timed in this allocation too."""
    sound=20.;history=[]
    def monitor(t,lev,idx,coef,mesh):history.append((t,len(lev)*48))
    sv=RELEASE.weakly_compressible(2,3,case['nu'],sound,lmin=3,lmax=7,tol=tolerance,
        buffer=1,regrid_every=16,scale=[1.,1.,1.],monitor=monitor,cfl=.7*factor)
    def initial(points):
        u,v=NS.velocity(points[:,0],points[:,1],case)
        r=1+map_coordinates(pressure,points.T*pressure.shape[0],order=3,mode='grid-wrap')/sound**2
        return np.stack([r,r*u,r*v])
    def run():
        history.clear();saved,info=sv.run(initial,outputs)
        h=np.asarray(history);mean=float(np.sum(np.diff(np.r_[0.,h[:,0]])*h[:,1])/outputs[-1])
        info.update(mean_unknowns=mean,mean_decoder_leaves=0.,mean_leaves=mean/48,
                    released_chunk_mean_unknowns=info['mean_unknowns'],unknown_history=list(history))
        return [saved[t] for t in [0.]+outputs],info
    def fields(state):
        lev,idx,coef=state;rho=dg.to_grid(sv.ref,2,lev,idx,coef,1024,0)
        return tuple(dg.to_grid(sv.ref,2,lev,idx,coef,1024,c)/rho for c in (1,2))
    return run,fields


def uniform(case,N,factor,outputs):
    n=int(np.ceil(.3/(factor*.5/(N*1.2))));dt=.3/n;advance=NR.make(N,case['nu'],dt)
    def run():
        start=time.perf_counter();x=np.arange(N)/N;X,Y=np.meshgrid(x,x,indexing='ij')
        w=jnp.fft.rfft2(jnp.asarray(NS.vorticity(X,Y,case)));saved=[np.asarray(w)]
        for _ in outputs:w=advance(w,n);saved.append(np.asarray(w))
        return saved,dict(wall_seconds=time.perf_counter()-start,mean_unknowns=N*N,mean_decoder_leaves=0,mean_leaves=1,
                          projection_seconds=0.,steps=n*len(outputs),dt=dt,fft_grid=N,new_kernel_shapes=1)
    return run,lambda st:NR.velocity_grid(st,N,1024)[:2]


def uniform_galerkin(case,N,factor,outputs):
    """Compact Fourier Galerkin state, padded only for dealiased FFT products."""
    K=(N-1)//3;M=2*K+1;ix=np.r_[np.arange(K+1),np.arange(N-K,N)]
    kx,ky=NR.wavenumbers(N);kx=jnp.asarray(kx[ix]);ky=jnp.asarray(ky[:,:K+1]);kk=kx*kx+ky*ky
    inverse=jnp.where(kk>0,1/jnp.maximum(kk,1.),0.)
    n=int(np.ceil(.3/(factor*.5/(N*1.2))));dt=.3/n;E=jnp.exp(-case['nu']*kk*dt/2);E2=E*E
    def expand(a):
        # Static padding/slicing avoids a generic complex scatter at every FFT.
        rows=jnp.concatenate((a[:K+1],jnp.zeros((N-M,K+1),dtype=a.dtype),a[K+1:]),axis=0)
        return jnp.pad(rows,((0,0),(0,N//2-K)))
    def compact(wh):return jnp.concatenate((wh[:K+1,:K+1],wh[-K:,:K+1]),axis=0)
    def nl(a):
        ir=lambda a:jnp.fft.irfft2(expand(a),(N,N))
        u,v=ir(1j*ky*inverse*a),ir(-1j*kx*inverse*a)
        wx,wy=ir(1j*kx*a),ir(1j*ky*a)
        wh=-jnp.fft.rfft2(u*wx+v*wy)
        return compact(wh)
    @jax.jit
    def advance(a):
        def step(_,w):
            k1=nl(w);k2=nl(E*(w+.5*dt*k1));k3=nl(E*w+.5*dt*k2);k4=nl(E2*w+dt*E*k3)
            return E2*w+dt/6*(E2*k1+2*E*(k2+k3)+k4)
        return jax.lax.fori_loop(0,n,step,a)
    initN=max(1024,4*N);ii=np.r_[np.arange(K+1),np.arange(initN-K,initN)]
    def run():
        start=time.perf_counter();x=np.arange(initN)/initN;X,Y=np.meshgrid(x,x,indexing='ij')
        wh=jnp.fft.rfft2(jnp.asarray(NS.vorticity(X,Y,case)))
        a=wh[ii,:K+1]*(N/initN)**2;saved=[np.asarray(a)]
        for _ in outputs:a=advance(a);saved.append(np.asarray(a))
        return saved,dict(wall_seconds=time.perf_counter()-start,mean_unknowns=M*M,mean_decoder_leaves=0,mean_leaves=1,
                          projection_seconds=0.,steps=n*len(outputs),dt=dt,fft_grid=N,grid_storage_values=N*N,
                          active_fourier_real_unknowns=M*M,active_state_real_storage=2*M*(K+1),initial_projection_grid=initN,new_kernel_shapes=1)
    def fields(a):
        wh=np.zeros((N,N//2+1),dtype=np.complex128);wh[ix,:K+1]=a
        return NR.velocity_grid(wh,N,1024)[:2]
    return run,fields


def checked_fields(base,uv,reference):
    errors=[relative(u,r) for u,r in zip(uv,reference)]
    gaps=[relative(u,v) for u,v in zip(base,uv)]
    assert np.isfinite(errors+gaps).all(),'nonfinite validation field'
    return errors,gaps


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True)
    ap.add_argument('--model',default='r2h7q4w32');ap.add_argument('--cases',default='nsA_thick,nsB_thin')
    ap.add_argument('--modes',default='poly,dec,pod');ap.add_argument('--repeats',type=int,default=2)
    ap.add_argument('--specs',default='tree:0.003:1:0.05;tree:0.001:1:0.05;fft:0.003:4:0.1;uniform:64:1:0;uniform:128:1:0')
    ap.add_argument('--grid',type=int,default=256);ap.add_argument('--lmax',type=int,default=5)
    ap.add_argument('--fit-iters',type=int,default=5);ap.add_argument('--end',type=float,default=1.2)
    ap.add_argument('--base-p',type=int,choices=(0,1,2),default=0)
    ap.add_argument('--leaf-policy',choices=['economical','enrich'],default='economical')
    ap.add_argument('--elliptic-check',action='store_true');ap.add_argument('--predictor',type=float,default=.025);ap.add_argument('--half',action='store_true');ap.add_argument('--poisson-tol',type=float,default=1e-8)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    path=C.SHARED/'models'/f'model_{a.model}.pkl'
    with path.open('rb') as f:model=pickle.load(f)
    if a.base_p:
        assert model.get('trained_base_p',0)==a.base_p,'use a properly trained polynomial complement'
        assert all(spec.startswith('fft:') for spec in a.specs.split(';'))
    result=dict(meta=C.metadata(),config=vars(a),model_sha256=C.sha(path),status='running',rows=[])
    outputs=[t for t in NS.OUTPUTS if t<=a.end+1e-12];assert outputs and outputs[-1]==a.end
    result.update(output_times=[0.]+outputs,initial_field_evaluation_timed=True,score_cache_policy=SCORE_CACHE_POLICY,
        kernel_cache_scope='per case and leaf family across threshold/step sweep; every state and iterative guess reset by run')
    _,vel=spectral.operators(1024,0,False)
    solver_cache={}
    for case in NS.CASES:
        if case['case'] not in a.cases.split(','):continue
        reference,pressure,refhash=references(case);reference=reference[:len(outputs)+1]
        for spec in a.specs.split(';'):
            backend,value,factor,interval=spec.split(':');value=float(value);factor=float(factor);interval=float(interval)
            modes=['spectral'] if backend.startswith('uniform') else ['released'] if backend=='released' else a.modes.split(',')
            for mode in modes:
                row_started=time.perf_counter()
                row=dict(case=case['case'],case_parameters=case,backend=backend,method=mode,setting=spec,repetitions=[],reference_sha256=refhash)
                def make(factor,ptol=None):
                    if backend=='released':return (*released(case,value,factor,outputs,pressure),None)
                    if backend=='uniformgal':return (*uniform_galerkin(case,int(value),factor,outputs),None)
                    if backend=='uniform':return (*uniform(case,int(value),factor,outputs),None)
                    if backend=='fft':
                        key=(case['case'],backend,mode)
                        if key not in solver_cache:
                            sv=Solver(case['nu'],N=a.grid,p=3,model=model if mode!='poly' else None,leaf=mode,tol=value,lmin=2,lmax=a.lmax,
                                      check_dt=interval,fit_iters=a.fit_iters,leaf_policy=a.leaf_policy,predictor=a.predictor,base_p=a.base_p)
                            sv._ns2_nominal_dt=sv.dt;solver_cache[key]=sv
                        sv=solver_cache[key];sv.tol=value;sv.check_dt=interval;sv.dt=sv._ns2_nominal_dt*factor
                        x=(np.arange(a.grid)+.5)/a.grid;X,Y=np.meshgrid(x,x,indexing='ij')
                        run=lambda:sv.run(lambda:NS.vorticity(X,Y,case),outputs)
                        fields=lambda st:tuple(np.asarray(v) for v in vel(jnp.asarray(sv.render_numpy(st,1024))))
                    elif backend in ('tree','tree4p6','tree4p8','tree8','tree8p6','tree8p8','treehp6'):
                        pure_poly=mode in ('poly','poly7','polyhp')
                        cls=HighTreeSolver if mode in ('poly7','polyhp') or ((backend.startswith('tree8') or backend=='treehp6') and not pure_poly) else TreeSolver
                        extra=dict(psi_q=6 if backend.endswith('p6') or backend=='treehp6' else 8 if backend.endswith('p8') else 4)
                        if mode=='poly7':extra['poly_q']=8
                        if cls is HighTreeSolver:extra['leaf_policy']=a.leaf_policy
                        if backend=='treehp6':extra['hp' if cls is HighTreeSolver else 'degree_cfl']=True
                        target_tol=a.poisson_tol if ptol is None else ptol
                        key=(case['case'],backend,mode,target_tol)
                        if key not in solver_cache:
                            solver_cache[key]=cls(case['nu'],model=None if pure_poly else model,leaf='poly' if pure_poly else mode,tol=value,lmin=2,lmax=a.lmax,
                                          check_dt=interval,fit_iters=a.fit_iters,dt_factor=factor,poisson_tol=target_tol,predictor=a.predictor,**extra)
                        sv=solver_cache[key];sv.tol=value;sv.check_dt=interval;sv.dt_factor=factor
                        run=lambda:sv.run(lambda pts:NS.vorticity(pts[...,0],pts[...,1],case),outputs)
                        fields=sv.fields
                    else:raise ValueError(backend)
                    return run,fields,sv
                try:
                    run,fields,sv=make(factor);uv_by_repeat=[];score_cache=ExactFieldCache(fields)
                    row['preexisting_step_kernel_variants']=0 if sv is None else len(sv.kernels)
                    for rep in range(a.repeats):
                        burn()
                        with Contention() as check:saved,info=run()
                        scoring_started=time.perf_counter()
                        uv,score_records=score_cache.evaluate(saved)
                        uv_by_repeat.append(uv)
                        errors=[relative(u,r) for u,r in zip(uv,reference)]
                        assert np.isfinite(errors).all()
                        if backend=='fft':
                            layouts=[{f"L{g['level']}_{g['kind']}":len(g['ids']) for g in st} for st in saved]
                        elif backend.startswith('tree'):layouts=[{f"L{l}_{k}":int(np.sum((st['lev']==l)&(st['kind']==k))) for l in np.unique(st['lev']) for k in np.unique(st['kind'])} for st in saved]
                        else:layouts=[]
                        row['repetitions'].append(dict(cold=rep==0,seconds=info['wall_seconds'],errors=errors,worst_evolved=max(errors[1:]),
                                                      mean_unknowns=info['mean_unknowns'],info=info,contention=check.records,output_layouts=layouts,score_cache_records=score_records,
                                                      untimed_scoring_seconds=time.perf_counter()-scoring_started))
                    warm=row['repetitions'][1:];assert warm
                    times=[r['seconds'] for r in warm];median=float(np.median(times));pick=min(range(len(warm)),key=lambda i:abs(times[i]-median));paired=warm[pick]
                    clean=all(s['own_gpu'] and not s['foreign'] for r in warm for s in r['contention'])
                    row.update(status='ok' if clean else 'contended',warm_seconds=times,warm_seconds_median=median,
                               mean_unknowns=paired['mean_unknowns'],worst_evolved=paired['worst_evolved'],max_repeat_error=max(r['worst_evolved'] for r in warm),
                               representative_repeat=pick+1,timing_outliers=sum(t>1.5*median for t in times))
                    base=uv_by_repeat[pick+1];row['field_check_repeat']=pick+1
                    if a.half:
                        # Field comparison uses a full independent halved-step trajectory.
                        if sv is not None:
                            # run() resets the state/tree/Poisson guess. Reusing
                            # compiled kernels avoids charging validation with
                            # duplicate compilation, without reusing a solution.
                            if backend=='fft':sv.dt*=.5
                            else:sv.dt_factor*=.5
                            half_run,half_fields=run,fields
                        else:half_run,half_fields,_=make(factor/2)
                        burn()
                        with Contention() as check:hs,hi=half_run()
                        hu=[half_fields(st) for st in hs]
                        he,hg=checked_fields(base,hu,reference)
                        row['step_check']=dict(factor=factor/2,errors=he,gaps=hg,info=hi,contention=check.records,
                                               initial_state='fresh initial field/tree and zero iterative-Poisson guess where applicable; cached kernels may be reused')
                        if a.base_p or (backend=='fft' and factor>=8):
                            # Earlier trained-complement points were rejected
                            # after quarter-step checks. Large-step proposals
                            # must also reach that resolved reference range.
                            reference_factor=min(factor/4,.25)
                            sv.dt=sv._ns2_nominal_dt*reference_factor
                            burn()
                            with Contention() as check:qs,qi=run()
                            qu=[fields(st) for st in qs];qe,qg=checked_fields(base,qu,reference)
                            row['quarter_check']=dict(factor=reference_factor,errors=qe,gaps=qg,info=qi,contention=check.records,
                                initial_state='fresh initial field and tree; cached kernels only')
                    if a.elliptic_check and backend.startswith('tree'):
                        reference_tol=min(a.poisson_tol/10,1e-7)
                        tight_run,tight_fields,_=make(factor,reference_tol)
                        burn()
                        with Contention() as check:ts,ti=tight_run()
                        tu=[tight_fields(st) for st in ts]
                        te,tg=checked_fields(base,tu,reference)
                        row['elliptic_check']=dict(tolerance=reference_tol,errors=te,gaps=tg,info=ti,contention=check.records)
                except Exception as ex:row.update(status='check_failed' if 'warm_seconds' in row else 'failed',exception=repr(ex),traceback=traceback.format_exc());traceback.print_exc()
                row['total_elapsed_seconds']=time.perf_counter()-row_started
                result['rows'].append(row);C.save(out/'comparison.json',result)
                print({k:v for k,v in row.items() if k not in ('repetitions','step_check','quarter_check','elliptic_check','traceback')},flush=True)
    result['status']='complete';C.save(out/'comparison.json',result)


if __name__=='__main__':main()
