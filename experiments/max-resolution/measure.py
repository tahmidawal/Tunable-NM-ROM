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
    if isinstance(y,tuple):
        if d==2:
            assert len(y)==64 and all(v.shape==(6,2,L//64,L) and v.dtype==j.float64 for v in y)
            return j.concatenate([v[...,::L//n,::L//n] for v in y],axis=2)
        assert d==4 and len(y)==n==32 and L%n==0
        assert all(v.shape==(2,L//n,L,L,L) and v.dtype==j.float64 for v in y)
        return j.concatenate([v[:,::L//n,::L//n,::L//n,::L//n] for v in y],axis=1)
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


from dense import transfer
from footprint import footprint


def timed_full(fn,inputs,lift):
    t0=clock()
    y,diag=ready(fn(*inputs))
    t1=clock()
    if lift is None:
        return dict(total=t1-t0),y,{},diag
    fine=ready(lift(y))
    t2=clock()
    return dict(total=t2-t0,solver=t1-t0,interpolate=t2-t1),fine,{},diag


def norms(x):
    return np.linalg.norm(x.reshape(len(x),-1),axis=1)


def observed(row,cases):
    def median(key):
        return [float(np.median([r['seconds'][key] for r in row['runs']
                if r['case']==i and key in r['seconds']])) for i in cases]
    times={k:median(k) for k in sorted(set().union(*(r['seconds'] for r in row['runs'])))}
    errors=[]
    for i in cases:
        a=[r['errors'] for r in row['runs'] if r['case']==i and r['part']=='total']
        errors.append(None if any(v is None for v in a) else
                      float(np.max(np.asarray(a)[:,-row['outputs']:])))
    row.update(times=times,peaks=errors,ms=1000*float(np.median(times['total'])),
               error=None if None in errors else float(np.median(errors)))
    if 'solve' in times:
        ratio=sum(np.median(times[k]) for k in ('encode','solve','decode'))/np.median(times['total'])
        row['gap']=float(abs(ratio-1))


def audit(row,panel,cases,out):
    pos=row['outputs']
    worst=0.
    negatives=[]
    cache={}
    first={}
    counts={}
    refs={i:np.load(out/f"ref_{i}.npy") for i in cases}
    eq=getattr(panel,'equilibrium',0.)
    for r in row['runs']:
        key,i=r['archive'],r['case']
        if r['errors'] is None:
            continue
        ref=refs[i]
        if key not in cache:
            with np.load(out/key) as data:
                a=data['sample']
                b=panel.replay(row['side'],**{k:data[k] for k in ('w','c') if k in data}) if row['model'] else a
                diff=norms(a-b)/(norms(ref-eq) if np.ndim(eq) else norms(ref)[0])
                if not np.isfinite(diff).all():
                    raise ValueError('nonfinite replay')
                worst=max(worst,float(diff.max()))
                if i in first and not np.array_equal(first[i],a):
                    worst=max(worst,float(np.max(norms(first[i]-a)/norms(ref))))
                first[i]=a
                cache[key]=direct(b,ref,eq)
                counts[str(i)]={k:float(np.mean(data[k])) for k in
                                ('model','newton','bicgstab','pressure','viscous') if k in data}
                swap=refs[cases[(cases.index(i)+1)%len(cases)]]
                shifted=b.copy()
                shifted[-pos:]=np.roll(b[-pos:],1,axis=0)
                negatives.append([float(np.max(abs(e[-pos:]-cache[key][-pos:])))
                                  for e in (direct(b,swap,eq),direct(shifted,ref,eq))])
        worst=max(worst,float(np.max(abs(cache[key]-r['errors']))))
    row.update(counts=counts,audit=dict(worst=worst,controls=negatives,unique=len(cache)))
    passed=(len(first)==len(cases) and worst<PLAN['audit'] and np.min(negatives)>PLAN['negative'])
    row['accepted']=bool(passed and all(r['ok'] for r in row['runs']))
    row['qualifies']=bool(row['accepted'] and row['error']<=PLAN['target'])


def record(row,ret,ref,eq,i,rep,part,cfg,out):
    timing,y,state,diag=ret
    a=sample(y,row['side'],cfg)
    err=np.asarray(score(a,ref,eq))
    finite=all(bool(j.all(j.isfinite(v))) for v in jax.tree.leaves(y)) and np.isfinite(err).all()
    stats=jax.tree.map(np.asarray,diag)
    ok=finite and valid(stats,row['method']) and err[-cfg['outputs']:].max()<=1.
    data=dict(sample=np.asarray(a),**jax.tree.map(np.asarray,state),**stats)
    dst=out/f"{row['id']}_{i}.npz"
    if dst.exists():
        with np.load(dst) as z:
            same=set(z.files)==set(data) and all(np.array_equal(z[k],v,equal_nan=True) for k,v in data.items())
        if not same:
            dst=out/f"{row['id']}_{i}_{rep}_{part}.npz"
    if not dst.exists():
        np.savez(dst,**data)
    row['runs'].append(dict(rep=rep,case=i,part=part,seconds=timing,ok=bool(ok),
                            archive=dst.name,errors=err if finite else None))


class Study:
    def __init__(self,tag,cfg,root,deadline,out=OUT):
        self.tag,self.cfg,self.data,self.end,self.out=tag,cfg,root,deadline,out
        self.rng=np.random.default_rng(PLAN['seed'])
        self.dev=list(range(cfg.get('dev',PLAN['dev'])))
        self.test=list(range(len(self.dev),cfg['count']))
        self.module=importlib.import_module('burgers' if tag.startswith('b') else
                                           'plasma' if cfg['d']==4 else 'fluids')
        self.selected={}
        self.memo={}
        self.filters={}

    def save(self):
        write(self.out/'result.json',self.data)

    def skip(self,reason,**details):
        self.data['skips'].append(dict(reason=reason,**details))
        print('skip',reason,details,flush=True)
        self.save()

    def panel(self,kind,entry):
        width,rule,steps=entry
        p=self.module.Panel(self.tag,dict(self.cfg,width=width,rule=rule,steps=steps,kind=kind))
        self.data['setups'].append(dict(kind=kind,entry=entry,validation=p.validation,meta=p.meta))
        return p

    def references(self,p):
        cfg=self.cfg
        self.data['parameters']=p.params
        self.refs={}
        for i in self.dev+self.test:
            y=ready(sample(p.reference(i),cfg['ref'][0],cfg))
            assert bool(j.all(j.isfinite(y)))
            self.refs[i]=np.asarray(y)
            print('reference',i,flush=True)
            np.save(self.out/f"ref_{i}.npy",self.refs[i])
        if hasattr(p,'equilibrium'):
            np.save(self.out/'equilibrium.npy',p.equilibrium)
        self.save()

    def cell(self,p,name,m,n,steps,role,dev=False):
        model=role=='model'
        cfg=self.cfg
        key=(dev,name,m,n,steps,p.cfg['width'] if model else 0)
        if key in self.memo:
            row=self.memo[key]
            if row is not None and role not in row['roles']:
                row['roles'].append(role)
                self.save()
            return row
        self.memo[key]=None
        fp=footprint(cfg,name,n,m,role)
        about=dict(method=name,mesh=m,side=n,steps=steps,dev=dev,role=role,memory=fp)
        if fp['total']>fp['limit']:
            self.skip('projected memory',**about)
            return
        if clock()>self.end-900:
            self.skip('time reserve',**about)
            return
        cases=self.dev if dev else self.test
        reps=PLAN['reps'] if model or not dev else 1
        row=dict(about,model=model,roles=[role],runs=[],outputs=cfg['outputs'],
                 width=p.cfg['width'] if model else None,rule=p.cfg['rule'] if model else None,
                 id='cell%04d'%len(self.data['rows']))
        print('begin',row['id'],name,m,n,steps,role,'dev' if dev else 'test',flush=True)
        if model:
            fn=p.rom(n)
            invoke=lambda inp,part:timed_model(fn,inp,part=='split')
        else:
            p.cfg['full']=steps
            fn=p.full(m,name)
            if cfg.get("tiled") and m>=16384 and name=="CNAB2":
                dummy=jax.ShapeDtypeStruct((2,m,m),j.float64)
                mem=p.spectral(m,steps).lower(dummy,j.float64(.001)).compile().memory_analysis()
                fp["compiler_bytes"]=int(mem.temp_size_in_bytes+mem.output_size_in_bytes+mem.argument_size_in_bytes)
                if fp["compiler_bytes"]+12_000_000_000>fp["limit"]:
                    self.skip("compiled memory",**about)
                    return
            if cfg["d"]==4 and m>=160:
                from plasma import p as physics
                a,k=p.inputs(m,0)
                mem=physics.solve.lower(p.kind,m,m,a,k,steps,name=="Centered",frames=2).compile().memory_analysis()
                fp["compiler_bytes"]=int(mem.temp_size_in_bytes+mem.output_size_in_bytes+mem.argument_size_in_bytes)
                if fp["compiler_bytes"]+8_000_000_000>fp["limit"]:
                    self.skip("compiled memory",**about)
                    return
            lift=transfer(m,n,cfg['d'],self.tag.startswith('b')) if m!=n else None
            invoke=lambda inp,part:timed_full(fn,inp,lift)
        eq=j.asarray(getattr(p,'equilibrium',0.))
        inputs={}
        def get(i):
            if i not in inputs:
                if m**cfg['d']>2**26:
                    inputs.clear()
                inputs[i]=ready(p.inputs(m,i))
            return inputs[i]
        warm=get(cases[0])
        invoke(warm,'total')
        dual=model and not dev
        if dual:
            invoke(warm,'split')
        del warm
        for rep in range(reps):
            for case in self.rng.permutation(cases):
                i=int(case)
                for part in (self.rng.permutation(['total','split']).tolist() if dual else ['total']):
                    inp=get(i)
                    burn(PLAN['burn'])
                    ret=invoke(inp,part)
                    record(row,ret,self.refs[i],eq,i,rep,part,cfg,self.out)
                    elapsed=ret[0].get('total',ret[0].get('staged'))
                    del ret,inp
                    left=reps*len(cases)*(1+int(dual))-len(row['runs'])
                    if left and clock()+left*(elapsed+.2)>self.end-900:
                        self.skip('timing projection',partial=row,**about)
                        return
        observed(row,cases)
        audit(row,p,cases,self.out)
        self.data['rows'].append(row)
        self.memo[key]=row
        print('end',row['id'],row['accepted'],row['error'],row['ms'],flush=True)
        self.save()
        return row

    def models(self):
        for kind,menu in self.cfg['models'].items():
            trials=[]
            for entry in menu:
                p=self.panel(kind,entry)
                if not hasattr(self,'refs'):
                    self.references(p)
                side=self.cfg['anchor']
                row=self.cell(p,kind,side,side,entry[-1],'model',True)
                if row and row['accepted']:
                    trials.append((row,entry,p))
                del p
            if not trials:
                self.skip('no valid development model',method=kind)
                continue
            eligible=[v for v in trials if v[0]['qualifies']]
            win,entry,p=min(eligible or trials,key=lambda v:v[0]['ms' if eligible else 'error'])
            self.data['choices'][kind]=dict(entry=entry,id=win['id'],target=bool(eligible))
            self.selected[kind]=p
            self.save()
            del trials,eligible
        if not self.selected:
            name=next(iter(self.cfg['models']))
            self.base=self.panel(name,self.cfg['models'][name][0])
        else:
            self.base=next(iter(self.selected.values()))

    def search(self,name,m):
        cfg=self.cfg
        key=(name,m)
        if key in self.filters:
            return self.filters[key]
        group={'CG':'FD-FFT','MGPCG':'FD-FFT','Strip':'CNAB2'}.get(name,name)
        n=max(m,cfg['score'])
        winner=None
        for steps in cfg['steps'][group]:
            row=self.cell(self.base,name,m,n,steps,'search',True)
            if row is None:
                break
            if row['qualifies']:
                winner=steps
                break
        self.filters[key]=winner
        self.data['search'][f'{name}/{m}']=winner
        self.save()
        return winner

    def execute(self):
        cfg=self.cfg
        self.models()
        for name,cap in cfg['cap'].items():
            for m in cfg['coarse']:
                if m>cap:
                    break
                steps=self.search(name,m)
                if steps:
                    self.data['coarse'][name]=[m,steps]
                    break
            if name not in self.data['coarse']:
                self.skip('no eligible coarse source',method=name)
            self.save()
            jax.clear_caches()
            gc.collect()
        for n in cfg['sizes']:
            for kind,p in self.selected.items():
                self.cell(p,kind,n,n,p.cfg['steps'],'model')
            for name,(m,steps) in self.data['coarse'].items():
                if m<=n:
                    self.cell(self.base,name,m,n,steps,'coarse')
                else:
                    self.skip('source larger than output',method=name,mesh=m,side=n)
            jax.clear_caches()
            gc.collect()
        for n in ([] if cfg.get("replication") else cfg["sizes"]):
            for name,cap in cfg['cap'].items():
                if n>cap:
                    self.skip('native and continuity budget cap',method=name,side=n)
                    continue
                steps=self.search(name,n)
                if steps:
                    self.cell(self.base,name,n,n,steps,'native')
                else:
                    self.skip('no eligible native schedule',method=name,side=n)
                self.cell(self.base,name,n,n,cfg['full'],'continuity')
            jax.clear_caches()
            gc.collect()
        self.save()
        (self.out/'COMPLETE').write_text(hashlib.sha256((self.out/'result.json').read_bytes()).hexdigest()+'\n')


def main(tag):
    from a2 import config
    cfg=config(tag,PLAN)
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',flush=True)
    job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME'].startswith('mr_'+tag+'_')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    assert 'H200' in gpu and len(jax.devices())==1
    OUT.mkdir()
    result=dict(panel=tag,plan=PLAN,config=cfg,commit=os.environ['SOURCE_COMMIT'],job=job,
                gpu=gpu,jax_backend=jax.default_backend(),version=jax.__version__,
                precision='highest',dtype='float64',rows=[],skips=[],choices={},coarse={},search={},setups=[])
    Study(tag.removesuffix("x"),cfg,result,clock()+3600*int(os.environ['MR_HOURS'])-120).execute()


if __name__=='__main__':
    main(sys.argv[1])
