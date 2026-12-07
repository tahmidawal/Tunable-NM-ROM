"""HOAT frozen held-out dense-time benchmark; see HOAT-PROTOCOL.md."""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
import pipeline as P
from pipeline import jax, jnp, F, H, HR, HEAD, log, jdump
import rank as RK

BASE = Path('/cluster/tufts/paralab/tawal01/rebuttal-ns3d-hard-rank')
NS = Path('/cluster/tufts/paralab/tawal01/hard-hoat-20261206')
PARENT = Path('/cluster/tufts/paralab/tawal01/rebuttal-ns3d-hard')
INPUT = Path(__file__).resolve().parent.parent / 'hoat-inputs'
MESHES = [32,40,48,56,64,72,80,88,96,100,104,108,112,120,128]
CN = [5,10,15,20,30,40,50,60,70,80,90,100,120,140,160,200,240,320]
RKSTEPS = [5,10,15,20,25,30,40,50,60,80,100,120]
EVAL = [64,96,128]
TCASES = list(range(0,128,16))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''): h.update(b)
    return h.hexdigest()


def params(cfg):
    return H.parameters(cfg['cohort_seed'], cfg['cases'], H.FAMILIES['B'])


def stats(e):
    e = np.asarray(e, dtype=np.float64)
    w = np.max(e[:,1:], axis=1)
    fin = np.isfinite(w)
    return dict(worst=float(np.max(w)), median=float(np.median(w)),
                nonfinite_cases=int((~fin).sum()), above_one_cases=int((w>1).sum()),
                per_case_worst=w.tolist(), per_time_median=np.median(e,axis=0).tolist(),
                per_time_worst=np.max(e,axis=0).tolist())


def frame_indices(b):
    assert 20 % b == 0
    return np.arange(0,21,20//b,dtype=np.int32)


def refpath(cfg, c):
    return Path(cfg['references']) / f'case_{c:03d}.npy'


def read_ref(cfg, c, n=128):
    x = jnp.asarray(np.load(refpath(cfg,c)))
    return x if n == 128 else jnp.stack([H.truncate_field(fr,n) for fr in x])


def burn():
    x = jnp.ones((1024,1024), dtype=jnp.float64)*1e-3
    t0 = time.perf_counter()
    while time.perf_counter()-t0 < 2:
        x = x@x*1e-3+1e-3
        x.block_until_ready()


def measure(fn, reps=3):
    for _ in range(2): jax.block_until_ready(fn())
    burn()
    ts=[]; v=None
    for _ in range(reps):
        t=time.perf_counter(); v=fn(); jax.block_until_ready(v); ts.append((time.perf_counter()-t)*1000)
    return ts,v


def regenerate(cfg, rep, save):
    shared=Path(cfg['references']); shared.mkdir(parents=True,exist_ok=False)
    par=params(cfg); np.save(shared/'params.npy',par)
    # Existing held-out seed: verify exact draw sequence, no new cohort selection.
    if not cfg.get('smoke'):
        old=np.concatenate([np.load(BASE/d/'output/params.npy') for d in ('genF_0','genF_1')])
        assert np.array_equal(par,old)
    run=F.make_solver(.00025,800,40); sparse=F.make_solver(.00025,800,160); geom=F.geometry(192)
    rep['references']={}; rep['parameter_sha256']=sha(shared/'params.npy')
    for c,p in enumerate(par):
        u0=jnp.asarray(H.initial(192,p,H.FAMILIES['B']))
        x=run(u0,float(p[-1]),geom)
        tr=jnp.stack([H.truncate_field(fr,128) for fr in x]); tr.block_until_ready()
        assert tr.dtype==jnp.float64 and bool(jnp.all(jnp.isfinite(tr)))
        if cfg.get('smoke'):
            old=jnp.stack([H.truncate_field(fr,128) for fr in sparse(u0,float(p[-1]),geom)])
        else:
            d,i=('genF_0',c) if c<64 else ('genF_1',c-64)
            old=jnp.asarray(np.load(BASE/d/'output/truth.npy',mmap_mode='r')[i])
        gap=float(jnp.max(jnp.linalg.norm((tr[::4]-old).reshape(6,-1),axis=1))/jnp.linalg.norm(old[0]))
        assert gap<1e-8, (c,gap)
        dst=refpath(cfg,c); np.save(dst,np.asarray(tr))
        rep['references'][str(c)]=dict(path=str(dst),sha256=sha(dst),bytes=dst.stat().st_size,reproduction_gap=gap)
        save(); log(f'reference {c+1}/{len(par)} gap={gap:.3e}')
        del x,tr,old,u0; gc.collect()
    rep['reproduction_gap_max']=max(x['reproduction_gap'] for x in rep['references'].values())
    jdump(shared/'manifest.json',dict(cases=cfg['cases'],seed=cfg['cohort_seed'],parameters_sha256=rep['parameter_sha256'],references=rep['references']))


def spectral_error(pred,th,n):
    m=pred.shape[-1]; q=min(m,n)
    tn=th if n==128 else H.truncate_hat(th,n)
    ts=tn if q==n else H.truncate_hat(tn,q)
    ph=F.fft(pred)*jnp.asarray(H.keep_mask(m))
    pa=ph if q==m else H.truncate_hat(ph,q)
    e2=P._sq(pa-ts)+P._sq(tn)-P._sq(ts)
    e=np.sqrt(np.maximum(np.asarray(e2),0)/float(P._sq(tn)[0]))
    return np.where(np.isfinite(e),e,np.inf)


def ladder(cfg,rep,save):
    par=params(cfg); meshes=cfg['fom_meshes']; rep['ladder']={}
    for m in meshes:
        geom=F.geometry(m); calls={}
        for scheme,steps in [('cnab2',cfg.get('cn_steps',CN)),('rk4',cfg.get('rk_steps',RKSTEPS))]:
            for s in steps:
                b=math.gcd(s,20); key=f'{scheme}|{m}|{s}'
                calls[key]=F.make_solver(.2/s,s,s//b,scheme=scheme)
                rep['ladder'][key]=dict(scheme=scheme,mesh=m,steps=s,intervals=b,
                    errors={str(n):[] for n in cfg.get('eval_meshes',EVAL)},preliminary_ms={})
        for c,p in enumerate(par):
            tr=read_ref(cfg,c); th=F.fft(tr); u0=F.ifft(H.truncate_hat(th[0],m))
            if c==0: burn()
            for key,call in calls.items():
                row=rep['ladder'][key]; b=row['intervals']
                if c<4:
                    ts,pred=measure(lambda:call(u0,float(p[-1]),geom))
                    row['preliminary_ms'][str(c)]=ts
                else: pred=call(u0,float(p[-1]),geom)
                for n in cfg.get('eval_meshes',EVAL):
                    row['errors'][str(n)].append(spectral_error(pred,th[frame_indices(b)],n).tolist())
                del pred
            del tr,th,u0; gc.collect()
            if c%8==0: log(f'ladder m={m} case={c+1}/{len(par)}'); save()
        for row in rep['ladder'].values():
            row['stats']={}
            for n,errors in row['errors'].items():
                row['stats'][n]={str(b):stats(np.asarray(errors)[:,::row['intervals']//b])
                    for b in (5,10,20) if row['intervals']%b==0}
            row['preliminary_median_ms']=float(np.median([v for vs in row['preliminary_ms'].values() for v in vs]))
        save(); calls.clear(); jax.clear_caches(); gc.collect()


def model_calls(cfg, n, seed, names, intervals=None):
    fz=json.loads((Path(__file__).parent/'frozen_rank'/f'frozen_{n}.json').read_text())['arms']
    calls={}; sources={}; groups={}
    for name in names:
        h=fz[name]; r=h['rank']; b=intervals or math.gcd(h['steps'],20)
        assert h['steps']%b==0
        parent=(seed==0 and r==64)
        if parent:
            assert cfg.get('allow_parent_models') is True, 'Exact parent model directories require the pending read-only authorization'
        bank=(PARENT/'bankB' if parent else BASE/(f'bank192_s{seed}' if r==192 else ('bank128_s0b' if seed==0 else f'bank128_s{seed}')))
        if parent: hd=PARENT/f'romdevB_{n}'/'output'/f'head_k{h["k"]}.npz'
        else:
            stem=('rdev192_s0' if seed==0 else f'rrep192_s{seed}') if r==192 else ('rdev_s0' if seed==0 else f'rrep_s{seed}')
            hd=BASE/f'{stem}_{n}'/'output'/RK.head_file(r,h['k'],h['width'])
        if str(bank) not in groups:
            G,ops=P.load_rom(bank,n); groups[str(bank)]=RK.RankArms(n,.2,G,ops); del G,ops
            for fn in (f'G_{n}.npy',f'ops_{n}.npz'):
                p=bank/'output'/fn; sources[str(p)]=sha(p)
        arms=groups[str(bank)]; tag=(r,h['k'],h['width'])
        if tag not in arms.heads: arms.add_head(tag,r,RK.load_head(hd)); sources[str(hd)]=sha(hd)
        _,k,p,Z,Hc,Hn=arms.heads[tag]
        run=HR.make_head_run(.2/h['steps'],h['steps'],h['steps']//b,n,r,k,0,iters=h['iters'],damping=HEAD['damping'],ic_iters=HEAD['ic_iters'])
        args=(arms.prefix(r),*arms.sliced(r,h['M']),p,jnp.zeros((r,0)),Hc,Hn,Z)
        call=(lambda run=run,args=args: lambda u0,nu:run(u0,nu,*args))()
        calls[name]=(call,h,b)
    return calls,sources


def preliminary(cfg,rep,save):
    """One allocation ranks the complete compatible ladder for one scoring grid."""
    b=cfg['intervals']; par=params(cfg); cs=cfg.get('timing_cases',[0,1,2,3])
    truth={c:F.fft(read_ref(cfg,c)[frame_indices(b)]) for c in cs}
    jax.block_until_ready(truth); rep['preliminary']={}
    for m in cfg['fom_meshes']:
        geom=F.geometry(m); initial={c:F.ifft(H.truncate_hat(truth[c][0],m)) for c in cs}
        jax.block_until_ready(initial)
        for scheme,steps in [('cnab2',cfg.get('cn_steps',CN)),('rk4',cfg.get('rk_steps',RKSTEPS))]:
            for s in steps:
                if s%b:continue
                key=f'{scheme}|{m}|{s}'; run=F.make_solver(.2/s,s,s//b,scheme=scheme)
                calls={str(c):(lambda c=c:run(initial[c],float(par[c,-1]),geom)) for c in cs}
                for fn in calls.values():jax.block_until_ready(fn())
                burn(); samples,last=P.time_block2(calls,3,2,1000+len(rep['preliminary']))
                errors={str(n):{str(c):spectral_error(last[str(c)],truth[c],n).tolist() for c in cs} for n in cfg.get('eval_meshes',EVAL)}
                if cfg.get('expected_solver_errors'):
                    for n,ee in errors.items():
                        for c,e in ee.items():
                            old=cfg['expected_solver_errors'][key][n][c]
                            assert np.max(np.abs(np.asarray(e)-old))<=1e-7,(key,n,c)
                rep['preliminary'][key]=dict(scheme=scheme,mesh=m,steps=s,intervals=b,samples=samples,errors=errors,
                    median_ms=float(np.median([x for v in samples.values() for x in v])))
                del calls,last; save()
        log(f'preliminary intervals={b} mesh={m} configurations={len(rep["preliminary"])}')
        del initial,geom,run; jax.clear_caches(); gc.collect()


def rom(cfg,rep,save):
    n=cfg['mesh']; seed=cfg['model_seed']; par=params(cfg)
    calls,sources=model_calls(cfg,n,seed,cfg['arms']); rep['input_sha256']=sources
    rep['arms']={name:dict(config=h,intervals=b,errors=[]) for name,(_,h,b) in calls.items()}
    for c,p in enumerate(par):
        tr=read_ref(cfg,c,n)
        for name,(call,h,b) in calls.items():
            pred=call(tr[0],float(p[-1])); e=np.asarray(P.rel_err(pred,tr[frame_indices(b)]))
            rep['arms'][name]['errors'].append(np.where(np.isfinite(e),e,np.inf).tolist()); del pred
        del tr; gc.collect()
        if c%8==0: log(f'rom seed={seed} n={n} case={c+1}/{len(par)}'); save()
    for name,row in rep['arms'].items():
        e=np.asarray(row['errors']); b=row['intervals']
        row['stats']={'5':stats(e[:,::b//5]),str(b):stats(e)}
    if not cfg.get('smoke'):
        original=json.loads((INPUT/['fresh_s0b.json','fresh_s1b.json','fresh_s2.json'][seed]).read_text())['meshes'][str(n)]['arms']
        for name,row in rep['arms'].items():
            old=np.asarray(original[name]['errors']); new=np.asarray(row['errors'])[:,::row['intervals']//5]
            row['published_error_gap_max']=float(np.max(np.abs(new-old)))
            row['published_output_worst']=original[name]['stats']['evolved_worst']
    save()


def timing(cfg,rep,save):
    n=cfg['mesh']; b=cfg['intervals']; par=params(cfg)
    calls,sources=model_calls(cfg,n,0,cfg['arms'],b); rep['input_sha256']=sources
    rep['frozen_heads']={name:h for name,(_,h,_) in calls.items()}
    candidates=cfg['candidates']; solvers={}; rep['attempts']=[]
    for key in candidates:
        scheme,m,s=key.split('|'); m,s=int(m),int(s); assert s%b==0
        solvers[key]=(F.make_solver(.2/s,s,s//b,scheme=scheme),F.geometry(m),m)
    for attempt in range(3):
        tim=dict(cases={},sentinels={},checks={},cross_job_checks={},gate_passed=True)
        rep['attempts'].append(tim)
        for c in cfg.get('timing_cases',TCASES):
            tr128=read_ref(cfg,c); th=F.fft(tr128[frame_indices(b)])
            tr=tr128 if n==128 else jnp.stack([H.truncate_field(fr,n) for fr in tr128]); u0=tr[0]; nu=float(par[c,-1])
            cl={name:(lambda call=call:call(u0,nu)) for name,(call,_,_) in calls.items()}
            initial={m:F.ifft(H.truncate_hat(th[0],m)) for _,_,m in solvers.values()}
            jax.block_until_ready(initial)
            for key,(run,g,m) in solvers.items(): cl['SOLVE|'+key]=(lambda run=run,g=g,m=m:run(initial[m],nu,g))
            sent={k:cl[k] for k in ('r64_head','r128_head') if k in cl}
            if not sent: sent={next(iter(cl)):next(iter(cl.values()))}
            order=sorted(candidates,key=lambda k:cfg['preliminary_ms'][k])
            if order:
                for key in (order[0],order[-1]): sent['SOLVE|'+key]=cl['SOLVE|'+key]
            def check(name,v,expected=None,tolerance=None):
                if name.startswith('SOLVE|'):
                    e=spectral_error(v,th,n); old=np.asarray(cfg['expected_solver_errors'][name[6:]][str(c)])
                    tol=1e-7
                else:
                    e=np.asarray(P.rel_err(v,tr[frame_indices(b)])); old=np.asarray(cfg['expected_rom_errors'][name][str(c)]); tol=1e-9
                if expected is not None: old=np.asarray(expected)
                if tolerance is not None: tol=tolerance
                gap=float(np.max(np.abs(e-old)))
                return dict(errors=e.tolist(),gap=gap,passed=bool(gap<=tol),tolerance=tol)
            # Compile every callable before burn-in; compilation can leave the GPU idle.
            local_expected={}; cross_checks={}
            for name,fn in cl.items():
                probe=fn(); jax.block_until_ready(probe)
                cross_checks[name]=check(name,probe,tolerance=1e-7)
                local_expected[name]=cross_checks[name]['errors']
                del probe
            burn(); s0,_=P.time_block2(sent,cfg.get('reps',9),2,1)
            samples,last=P.time_block2(cl,cfg.get('reps',9),2,1000+c)
            s1,_=P.time_block2(sent,cfg.get('reps',9),1,5)
            checks={name:check(name,v,expected=local_expected[name]) for name,v in last.items()}
            gate={}
            for name in sent:
                before,inside,end=[float(np.median(v[name])) for v in (s0,samples,s1)]
                passed=1/1.1<=inside/before<=1.25 and 1/1.1<=end/before<=1.1
                gate[name]=dict(before_ms=before,in_block_ms=inside,end_ms=end,ratio=inside/before,end_ratio=end/before,passed=bool(passed),before_reps=s0[name],end_reps=s1[name])
            tim['cases'][str(c)]=samples; tim['sentinels'][str(c)]=gate; tim['checks'][str(c)]=checks; tim['cross_job_checks'][str(c)]=cross_checks
            tim['gate_passed']=tim['gate_passed'] and all(v['passed'] for v in gate.values())
            save(); log(f'timing n={n} intervals={b} attempt={attempt+1} case={c} gate={tim["gate_passed"]}')
            del cl,sent,last,initial,tr128,tr,th,u0; gc.collect()
        tim['cross_job_agreement_passed']=all(v['passed'] for cc in tim['cross_job_checks'].values() for v in cc.values())
        tim['agreement_passed']=tim['cross_job_agreement_passed'] and all(v['passed'] for cc in tim['checks'].values() for v in cc.values())
        if tim['gate_passed']: break
    rep['gate_passed']=tim['gate_passed']; rep['agreement_passed']=tim['agreement_passed']
    rep['pooled']={name:P.tstat([v for cc in tim['cases'].values() for v in cc[name]]) for name in tim['cases'][str(cfg.get('timing_cases',TCASES)[0])]}
    save()


def smoke(cfg,rep,save):
    regenerate(cfg,rep,save); jax.clear_caches(); gc.collect()
    ladder(cfg,rep,save); jax.clear_caches(); gc.collect()
    rom(cfg,rep,save); jax.clear_caches(); gc.collect()
    rc=cfg.copy(); rc.update(intervals=20,timing_cases=[0],reps=3)
    rc['candidates']=[k for k,v in rep['ladder'].items() if v['intervals']==20]
    rc['preliminary_ms']={k:rep['ladder'][k]['preliminary_median_ms'] for k in rc['candidates']}
    rc['expected_solver_errors']={k:{'0':rep['ladder'][k]['errors']['64'][0]} for k in rc['candidates']}
    rc['expected_rom_errors']={k:{'0':v['errors'][0]} for k,v in rep['arms'].items()}
    timing(rc,rep,save)
    assert rep['agreement_passed']


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); cfg=json.loads(a.config.read_text()); assert cfg['mode'] in ('references','ladder','rom','timing','smoke','preliminary')
    assert cfg['cohort_seed'] in (2026111112,2026111151)
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled and os.environ['JAX_DEFAULT_MATMUL_PRECISION']=='highest'
    assert Path(cfg['references']).is_relative_to(NS)
    a.out.mkdir(parents=True,exist_ok=False); t0=time.perf_counter()
    rep=dict(schema='HOAT-v1',family='B',horizon=.2,reference_config=dict(mesh=192,dt=.00025,output_dt=.01),
             config=cfg,source_commit=os.environ.get('SOURCE_COMMIT'),job_id=os.environ.get('SLURM_JOB_ID'),
             gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip(),
             precision='float64',matmul_precision='highest',backend=jax.default_backend())
    def save():
        rep['elapsed_seconds']=time.perf_counter()-t0; jdump(a.out/'summary.json',rep)
    if cfg['mode'] not in ('references','smoke'):
        manifest=Path(cfg['references'])/'manifest.json'
        refmeta=json.loads(manifest.read_text())
        assert refmeta['seed']==cfg['cohort_seed'] and refmeta['cases']==cfg['cases']
        assert sha(Path(cfg['references'])/'params.npy')==refmeta['parameters_sha256']
        assert np.array_equal(np.load(Path(cfg['references'])/'params.npy'),params(cfg))
        rep['reference_manifest_sha256']=sha(manifest)
        for c in range(cfg['cases']):
            assert refpath(cfg,c).stat().st_size==refmeta['references'][str(c)]['bytes']
    save()
    dict(references=regenerate,ladder=ladder,rom=rom,timing=timing,smoke=smoke,preliminary=preliminary)[cfg['mode']](cfg,rep,save)
    rep['complete']=True; save(); log('HOAT done')

if __name__=='__main__': main()
