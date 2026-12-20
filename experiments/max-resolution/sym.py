"""A4. One job per problem, no cross-allocation timing comparisons."""
import gc
import hashlib
import os
import subprocess
import sys
import jax
import jax.numpy as j
import numpy as np
import audit4 as A
from delivery import make,sample
import measure as M
from measure import PLAN,clock,ready,OUT
from menu import config,grid,schedules,ranks,A4


def check_seeds(tag,p,cfg):
    checks=[]
    for seed in cfg['train']:
        assert cfg['seed']!=seed
        x=p.params
        if tag=='b3':
            from burgers import cube
            def flat(t):
                return np.column_stack([t[k].reshape(len(t['B']),-1) for k in ('B','c','w','rho','A','nu')])
            y=flat(cube.C.b3.draw_param_table(seed,1536))
            x=flat(x)
        elif tag=='b2':
            from burgers import plane
            y=plane.Q.e.params_draw(seed,576 if seed==0 else 4032)
        elif tag in ('easy','shear'):
            assert p.flow.cfg['train_seed']==seed
            y=p.flow.draw(seed,p.flow.cfg['train_count'])
        elif tag=='hard':
            assert seed in p.E.P['train']
            y=p.E.H.parameters(seed,1024,p.E.fam)
        else:
            from plasma import p as phys
            assert phys.KINDS[p.kind][-1]==seed
            y=phys.cases(p.kind,False)
        dist=np.max(abs(np.asarray(x)[:,None]-y[None]),axis=-1)
        assert np.min(dist)>1e-12
        checks.append(dict(seed=seed,count=len(y),minimum=float(np.min(dist))))
    return checks


@jax.jit
def scores(y,ref,bg):
    denom=j.linalg.norm(ref-bg,axis=1) if bg.ndim else j.linalg.norm(ref[0])
    return j.linalg.norm(y-ref,axis=1)/denom


def metrics(y,ref,eq,cfg):
    return np.array([np.asarray(scores(j.asarray(a),j.asarray(b),
                  j.asarray(0.) if eq is None else j.asarray(A.pieces(eq,cfg)[i])))
                     for i,(a,b) in enumerate(zip(A.pieces(y,cfg),A.pieces(ref,cfg)))])


def record(out,cfg,row,ret,i,rep,part,r,eq,keys):
    timing,y,state,diag=ret
    a=sample(y,cfg,row['side'])
    e=metrics(a,r,eq,cfg)
    finite=np.isfinite(e).all() and all(bool(j.all(j.isfinite(v))) for v in jax.tree.leaves(y))
    stats=jax.tree.map(np.asarray,diag)
    ok=finite and M.valid(stats,row['method']) and e[:,-cfg['outputs']:].max()<=1
    data=dict(sample=a,**jax.tree.map(np.asarray,state),**stats)
    digest=hashlib.sha256()
    for k in sorted(data):
        digest.update(np.ascontiguousarray(data[k]))
    h=i,digest.digest()
    if h not in keys:
        keys[h]=f"{row['id']}_{i}_{rep}_{part}.npz"
        np.savez(out/keys[h],**data)
    row['runs'].append(dict(rep=rep,case=i,part=part,seconds=timing,ok=bool(ok),archive=keys[h],
                       errors=e.max(axis=0) if finite else None,lattices=e if finite else None))


def audit(p,cfg,row,cases,refs,eq,out):
    first,cache,counts={},{},{}
    worst=0.
    controls=[]
    pos=cfg['outputs']
    for r in row['runs']:
        if r['errors'] is None:
            continue
        i,key=r['case'],r['archive']
        ref=refs[i]
        if key not in cache:
            with np.load(out/key) as z:
                a=z['sample']
                b=A.replay(p,cfg,row['side'],row['mesh'],row['mode'],z['w'],
                           z['c'] if 'c' in z else None) if row['model'] else a
                diff=A.relative(b-a+ref,ref,eq,cfg)
                assert np.isfinite(diff).all()
                worst=max(worst,float(np.max(diff)))
                if i in first:
                    worst=max(worst,float(A.relative(first[i]-a+ref,ref,eq,cfg).max()))
                first[i]=a
                base=A.relative(b,ref,eq,cfg)
                cache[key]=base
                counts[str(i)]={k:float(np.mean(z[k])) for k in
                         ('model','newton','bicgstab','pressure','viscous') if k in z}
                swap=refs[cases[(cases.index(i)+1)%len(cases)]]
                t=b.copy()
                t[-pos:]=np.roll(b[-pos:],1,axis=0)
                controls.append([float(np.max(abs(q[:,-pos:]-base[:,-pos:])))
                                 for q in (A.relative(b,swap,eq,cfg),A.relative(t,ref,eq,cfg))])
        worst=max(worst,float(np.max(abs(cache[key]-r['lattices']))))
    limit=A4['fp32_audit'] if row['mode']=='float32' else PLAN['audit']
    passed=(len(first)==len(cases) and worst<limit and np.min(controls)>PLAN['negative'])
    row.update(counts=counts,audit=dict(worst=worst,controls=controls,unique=len(cache),limit=limit))
    row['accepted']=bool(passed and all(r['ok'] for r in row['runs']))
    row['qualifies']=bool(row['accepted'] and row['error']<=PLAN['target'])
    if all(r['ok'] for r in row['runs']) and not passed:
        print('AUDIT FAILED',row['id'],worst,controls,flush=True)


class Sym(M.Study):
    def references(self,p):
        cfg=self.cfg
        self.data.update(parameters=p.params,training=check_seeds(self.tag,p,cfg))
        self.refs={n:{} for n in cfg['sizes']}
        self.eq={}
        for n in cfg['sizes']:
            if cfg['d']==4:
                self.eq[n]=A.combine([A.equilibrium(p.kind,x) for x in A.coords(cfg,n)])
                np.save(self.out/f'equilibrium_{n}.npy',self.eq[n])
            else:
                self.eq[n]=None
        for i in self.dev+self.test:
            y=np.asarray(ready(p.reference(i)))
            assert np.isfinite(y).all()
            for n in cfg['sizes']:
                self.refs[n][i]=A.reference(y,cfg,n)
                np.save(self.out/f'ref_{n}_{i}.npy',self.refs[n][i])
            print('reference',i,flush=True)
            del y
        self.save()

    def trial(self,p,name,m,n,steps,mode='transfer',dev=False,source=None):
        cfg=self.cfg
        model=name in cfg['models']
        charged=mode=='restriction'
        key=(name,m,n,steps,mode,dev,p.cfg['width'] if model else None)
        if key in self.memo:
            return self.memo[key]
        assert m<=n and n in self.refs
        if clock()>self.end-150:
            raise RuntimeError('allocation reserve, incomplete study')
        work,invoke=make(p,cfg,name,steps,m,n,mode,charged)
        row=dict(method=name,model=model,mesh=m,work=work,side=n,steps=steps,mode=mode,dev=dev,
                 source=source,roles=[mode],id='cell%04d'%len(self.data['rows']),runs=[],
                 outputs=cfg['outputs'],width=p.cfg['width'] if model else None,
                 rule=p.cfg['rule'] if model else None)
        cases=self.dev if dev else self.test
        reps=PLAN['reps'] if model or not dev else 1
        dual=model and not dev
        print('begin',row['id'],name,row['width'],m,n,steps,mode,'dev' if dev else 'test',flush=True)
        inputs={}
        def get(i):
            if i not in inputs:
                size=n if charged else work
                if size**cfg['d']>=2**26:
                    inputs.clear()
                inputs[i]=ready(p.inputs(size,i))
            return inputs[i]
        invoke(get(cases[0]),False)
        if dual:
            invoke(get(cases[0]),True)
        keys={}
        for rep in range(reps):
            for case in self.rng.permutation(cases):
                i=int(case)
                for part in (self.rng.permutation(['total','split']).tolist() if dual else ['total']):
                    inp=get(i)
                    M.burn(PLAN['burn'])
                    ret=invoke(inp,part=='split')
                    record(self.out,cfg,row,ret,i,rep,part,self.refs[n][i],self.eq[n],keys)
                    del ret,inp
        inputs.clear()
        M.observed(row,cases)
        audit(p,cfg,row,cases,self.refs[n],self.eq[n],self.out)
        self.data['rows'].append(row)
        self.memo[key]=row
        print('end',row['id'],row['accepted'],row['error'],row['ms'],row['audit']['worst'],flush=True)
        self.save()
        return row

    def models(self):
        cfg=self.cfg
        self.banks={}
        for name,menu in cfg['models'].items():
            for entry in menu:
                p=self.panel(name,entry)
                if not hasattr(self,'refs'):
                    self.references(p)
                    self.base=p
                n=cfg['anchor']
                def screen(m):
                    r=self.trial(p,name,m,n,entry[-1],dev=True)
                    if r['qualifies']:
                        self.banks[r['id']]=p
                    return r
                if screen(cfg['decode'][-1])['qualifies']:
                    for m in cfg['decode']:
                        if screen(m)['qualifies']:
                            break
                del p
                jax.clear_caches()
                gc.collect()
            self.rank(name,True)

    def rank(self,name,model):
        rows=self.data['rows']
        order=ranks(rows,name,model)
        self.data['rank'][name]=order
        if model and not order:
            # Finite best error is a diagnostic, never a speed claim.
            cand=min((r for r in rows if r['method']==name and r['accepted']),key=lambda a:a['error'])
            self.banks[cand['id']]=self.panel(name,[cand['width'],cand['rule'],cand['steps']])
            self.data['diagnostic'][name]=cand['id']
        print('order',name,order,flush=True)
        self.save()

    def standards(self):
        cfg=self.cfg
        if self.tag in ('easy','shear'):
            self.trial(self.base,'Persistence',cfg['anchor'],cfg['anchor'],0,'control',True)
        for name in cfg['cap']:
            steps,upper=schedules(cfg,name)
            extra=False
            for m in grid(cfg,name):
                n=next(t for t in cfg['sizes'] if t>=max(m,cfg['anchor']))
                def test(k):
                    return self.trial(self.base,name,m,n,k,dev=True)['qualifies']
                lower,top=test(steps[0]),test(upper)
                mid=min(steps,key=lambda k:abs(k-upper/2))
                feasible=lower or top or test(mid)
                if feasible:
                    wins=0
                    for k in steps:
                        wins+=int(test(k))
                        if wins==2:
                            break
                jax.clear_caches()
                gc.collect()
                if extra:
                    break
                extra=feasible
            self.rank(name,False)

    def evaluate(self):
        cfg=self.cfg
        dev={r['id']:r for r in self.data['rows'] if r['dev']}
        for n in cfg['sizes']:
            selected={}
            for name,order in self.data['rank'].items():
                model=name in cfg['models']
                if not order and not model:
                    continue
                attempts=[]
                for key in order or [self.data['diagnostic'][name]]:
                    r=dev[key]
                    if r['mesh']>n:
                        continue
                    p=self.banks[key] if model else self.base
                    t=self.trial(p,name,r['mesh'],n,r['steps'],source=key)
                    attempts.append(t)
                    if t['qualifies']:
                        break
                picked=attempts[-1] if attempts else None
                if not picked or not picked['qualifies']:
                    picked=next((t for t in attempts if t['accepted']),picked)
                if picked:
                    selected[name]=picked['id']
                    r=dev[picked['source']]
                    p=self.banks[r['id']] if model else self.base
                    if cfg['d']!=4:
                        self.trial(p,name,r['mesh'],n,r['steps'],'restriction',source=r['id'])
                if model:
                    key=picked['source'] if picked else (order or [self.data['diagnostic'][name]])[0]
                    p=self.banks[key]
                    for mode in (['direct','float32'] if self.tag.startswith('b') else ['direct']):
                        self.trial(p,name,n,n,dev[key]['steps'],mode,source=key)
            self.data['selected'][str(n)]=selected
            self.save()
            jax.clear_caches()
            gc.collect()

    def execute(self):
        self.models()
        self.standards()
        self.evaluate()
        self.save()
        (self.out/'COMPLETE').write_text(hashlib.sha256((self.out/'result.json').read_bytes()).hexdigest()+'\n')


def main(tag):
    from menu import endpoint
    short=tag.endswith("z")
    tag=tag.removesuffix("z")
    cfg=endpoint(tag,PLAN) if short else config(tag,PLAN)
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',flush=True)
    job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME'].startswith('mr_'+tag+("z_" if short else "s_"))
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    assert 'H200' in gpu and len(jax.devices())==1
    OUT.mkdir()
    result=dict(panel=tag,plan=PLAN,config=cfg,overlay=A4,commit=os.environ['SOURCE_COMMIT'],job=job,
                gpu=gpu,jax_backend=jax.default_backend(),version=jax.__version__,
                precision='highest',dtype='float64',rows=[],skips=[],rank={},selected={},diagnostic={},setups=[])
    Sym(tag,cfg,result,clock()+3600*int(os.environ['MR_HOURS'])-120).execute()


if __name__=='__main__':
    main(sys.argv[1])
