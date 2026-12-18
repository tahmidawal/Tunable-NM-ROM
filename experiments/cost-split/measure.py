"""One full mesh ladder in one allocation. No cross-job clock data."""
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import jax
import jax.numpy as j
import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/'plan.json').read_text())
OUT = Path('output')
clock = time.perf_counter
ready = jax.block_until_ready


def write(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data,allow_nan=False,default=lambda v: np.asarray(v).tolist())+'\n')
    tmp.replace(path)


def burn(seconds):
    x = j.full((1024,1024),1/1024,dtype=j.float64)
    ready(x@x)
    end = clock()+seconds
    while clock()<end:
        ready(x@x)


def sample(y, L, cfg):
    n, d = cfg['score'], cfg['d']
    assert L % n == 0 and y.dtype == j.float64
    assert y.shape[-d:] == (L+int(cfg['name'].startswith('Burgers')),)*d
    return y[(Ellipsis,)+(slice(None,None,L//n),)*d]


@jax.jit
def score(y,ref,background):
    norm = lambda x:j.sqrt(j.sum(x*x,axis=tuple(range(1,x.ndim))))
    den = norm(ref-background) if ref.ndim == 5 and ref.shape[0] == 2 else norm(ref)[0]
    return norm(y-ref)/den


def direct(y,ref,eq):
    def norm(x):
        return np.linalg.norm(x.reshape(len(x),-1),axis=1)
    den = norm(ref-eq) if np.ndim(eq) else np.linalg.norm(ref[0].ravel())
    return norm(y-ref)/den


def timed_model(fn,inputs,split):
    encode,march,decode = fn
    t0 = clock()
    ic = encode(*inputs)
    if split:
        ready(ic)
        t1 = clock()
    state,diag = march(ic,*inputs)
    if split:
        ready((state,diag))
        t2 = clock()
    fields = decode(state)
    ready((fields,state,diag))
    t3 = clock()
    timing = (dict(encode=t1-t0,solve=t2-t1,decode=t3-t2,staged=t3-t0) if split
              else dict(total=t3-t0))
    return timing,fields,state,diag


def timed_full(fn, inputs):
    t = clock()
    y,diag = ready(fn(*inputs))
    return dict(total=clock()-t),y,{},diag


def valid(diag,method):
    if not all(np.isfinite(v).all() for v in diag.values()):
        return False
    if method in ('CC','UB'):
        return bool(diag['linear_ok'].all() and diag['residual'].max() <= 1e-8)
    if method in ('CG','MGPCG','FD-FFT'):
        return bool(max(diag['rpress'].max(),diag['rvisc'].max(),diag['init_res']) <= 1e-7)
    if 'failed' in diag:
        return int(diag['failed']) == 0
    if 'relative' in diag:
        return np.max(diag['relative']).item() <= 1e-10
    return True


def methods(tag,cfg,L):
    if tag.startswith('b'):
        return ['CC','UB','Model']
    if cfg['d'] == 4:
        return ['Strang','Centered','Model']
    names = ['CNAB2','FD-FFT']
    if tag == 'shear':
        names.append('Strip')
    if L in cfg['iter']:
        names.append('MGPCG')
        if L <= cfg['plain']:
            names.append('CG')
    return names+['Model']


def record(row, result, cfg, ref, eq, L, name, case, rep, part, out):
    timing,y,state,diag = result
    # Read the actual synchronized return value before releasing the arrays.
    v = sample(y,L,cfg)
    e = np.asarray(score(v,ref,eq))
    finite = bool(j.all(j.isfinite(y))) and np.isfinite(e).all()
    a = np.asarray(v)
    st = jax.tree.map(np.asarray,state)
    stats = jax.tree.map(np.asarray,diag)
    ok = finite and valid(stats,name) and e[-cfg['outputs']:].max() <= 1
    dst = out/f'{name}_{L}_{case}.npz'
    data = dict(sample=a,**st,**stats)
    if not dst.exists():
        np.savez_compressed(dst,**data)
    else:
        with np.load(dst) as z:
            same = set(z.files) == set(data) and all(
                np.array_equal(z[key],x,equal_nan=True) for key,x in data.items())
        if not same:
            dst = out/f'{name}_{L}_{case}_{rep}_{part}.npz'
            np.savez_compressed(dst,**data)
    row['runs'].append(dict(rep=rep,case=case,part=part,seconds=timing,
                            archive=dst.name,ok=bool(ok),errors=e if finite else None))


def audit(row, panel, cfg, out):
    # Replay only after closure and re-open, one reconstruction per unique archive.
    L = row['side']
    eq = getattr(panel,'equilibrium',0.)
    refs = np.load(out/'references.npz')
    cache = {}
    ng = []
    worst = 0.
    positive = cfg['outputs']
    for r in row['runs']:
        i = r['case']
        key = r['archive']
        ref = refs[str(i)]
        if key not in cache:
            with np.load(out/key) as z:
                a = z['sample']
                if r['errors'] is None:
                    continue
                if row['method'] == 'Model':
                    b = panel.replay(L,**{k:z[k] for k in ['w','c'] if k in z})
                    delta = float(direct(b,a,eq).max()) if not np.ndim(eq) else float(
                        np.max(np.linalg.norm((b-a).reshape(positive,-1),axis=1)/
                               np.linalg.norm((ref-eq).reshape(positive,-1),axis=1)))
                else:
                    b,delta = a,0.
                cache[key] = b,delta,direct(b,ref,eq)
        b,delta,e = cache[key]
        worst = max(worst,delta,float(np.max(np.abs(e-r['errors']))))
        if r['rep']==0 and r['part']=='total':
            orig = np.asarray(r['errors'])[-positive:]
            shifted = b.copy()
            shifted[-positive:] = np.roll(b[-positive:],1,axis=0)
            # Test wrong case assignment against the original scores.
            swap = direct(b,refs[str((i+1)%len(refs.files))],eq)
            ng.append([float(np.max(np.abs(q[-positive:]-orig))) for q in
                       [swap,direct(shifted,ref,eq)]])
    refs.close()
    row['audit'] = dict(worst=worst,controls=ng,unique=len(cache))
    passed = (worst < PLAN['audit'] and len(ng) == row['cases']
              and float(np.min(ng)) > PLAN['negative'])
    row['accepted'] = passed and all(r['ok'] for r in row['runs'])
    print('audit',L,row['method'],row['accepted'],row['audit'],flush=True)


def measure(panel,cfg,L,name,refs,inputs,rng,out,plan):
    ismodel = name == 'Model'
    fn = panel.rom(L) if ismodel else panel.full(L,name)
    eq = j.asarray(getattr(panel,'equilibrium',0.))
    row = dict(method=name,side=L,cases=len(inputs),runs=[])
    if ismodel:
        timed_model(fn,inputs[0],True)
        timed_model(fn,inputs[0],False)
    else:
        timed_full(fn,inputs[0])
    print('warm',name,L,flush=True)
    for rep in range(plan['reps']):
        for ci in rng.permutation(len(inputs)):
            i = int(ci)
            for part in (rng.permutation(['total','split']).tolist() if ismodel else ['total']):
                burn(plan['burn'])
                result = (timed_model(fn,inputs[i],part=='split') if ismodel
                          else timed_full(fn,inputs[i]))
                record(row,result,cfg,refs[i],eq,L,name,i,rep,part,out)
                del result
        print('rep',name,L,rep,flush=True)
    audit(row,panel,cfg,out)
    return row


def main(tag):
    core = 'hard' if tag == 'fine' else tag
    cfg = PLAN['panels'][core]
    if tag == 'fine':
        cfg = dict(cfg, **json.loads((HERE/'sensitivity.json').read_text()))
    assert jax.default_backend() == 'gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision == 'highest'
    print('x64=True precision=highest',flush=True)
    job = os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME'].startswith('cs_')
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    OUT.mkdir()
    result = dict(panel=tag,plan=PLAN,config=cfg,commit=os.environ['SOURCE_COMMIT'],job=job,
                  gpu=gpu,jax_backend=jax.default_backend(),version=jax.__version__,
                  precision='highest',dtype='float64',rows=[])
    module = 'burgers' if tag in ('b2','b3') else ('plasma' if cfg['d']==4 else 'fluids')
    panel = importlib.import_module(module).Panel(core,cfg)
    result.update(validation=panel.validation,parameters=panel.params,setup=panel.meta)
    print('pre-timing validation',panel.validation,flush=True)
    refs = []
    for i in range(PLAN['cases']):
        v = ready(sample(panel.reference(i),cfg['ref'][0],cfg))
        assert bool(j.all(j.isfinite(v)))
        refs.append(v)
        print('reference',i,flush=True)
    np.savez_compressed(OUT/'references.npz',**{str(i):np.asarray(v) for i,v in enumerate(refs)})
    if hasattr(panel,'equilibrium'):
        np.save(OUT/'equilibrium.npy',panel.equilibrium)
    rng = np.random.default_rng(PLAN['seed'])
    for L in cfg['sizes']:
        inputs = ready([panel.inputs(L,i) for i in range(PLAN['cases'])])
        order = methods(tag,cfg,L)
        rng.shuffle(order)
        # Keep the large 3D bank's allocation last, after releasing classical executables.
        if tag == 'b3':
            order.remove('Model')
            order.append('Model')
        for name in order:
            if tag=='b3' and name=='Model' and L>=320:
                jax.clear_caches()
                gc.collect()
            row = measure(panel,cfg,L,name,refs,inputs,rng,OUT,PLAN)
            result['rows'].append(row)
            write(OUT/'result.json',result)
        del inputs
        jax.clear_caches()
        gc.collect()
    (OUT/'COMPLETE').write_text(hashlib.sha256((OUT/'result.json').read_bytes()).hexdigest()+'\n')


if __name__ == '__main__':
    main(sys.argv[1])
