"""Fresh paired H200 experiment. Only the fixed K -> n lift is shared."""
import contextlib
import gc
import hashlib
import os
import subprocess
import sys

import jax
import jax.numpy as j
import numpy as np

import audit4 as A
import delivery as D
import dense
from measure import PLAN,OUT,clock,ready,observed,Study,burn
from sym import check_seeds,record,audit
from menu7 import A7,RULES,config,specs,key,passes,rankings


def make(p,c,spec,n,mode):
    name,width,rule,steps,m=spec
    model=width is not None
    wall=c['name'].startswith('Burgers')
    d=c['d']
    batch=mode=='batch'
    diagnostic=mode in ('default','highest')
    K=n if diagnostic else c['interface']
    assert m<=K
    work=(128 if name=='Head' else c['work']) if model else m
    def wrap(f):
        return jax.vmap(f) if batch else f
    if model:
        f,g,h=p.rom(work if wall else m)
        enc,step=wrap(f),wrap(g)
        if wall:
            weights,rot=jax.device_put((p.p,p.rot))
            def h(state):
                args=weights,rot,state['w']
                if diagnostic:
                    args=jax.tree.map(lambda x:j.asarray(x,dtype=j.float32),args)
                return dense.tile_bank(m,d,32768,*args)
        dec=wrap(h)
    else:
        p.cfg['full']=steps
        solve=wrap(p.full(m,name))
    time_interp=wrap(D.physical_times) if d==2 and not wall and steps%5 else None
    normalize=wrap(dense.transfer(m,K,d,wall)) if m!=K else None
    output=dense.transfer(K,n,d,wall) if K!=n else None

    def invoke(inp,split=False):
        start=clock()
        if model:
            z=enc(*inp)
            if split:
                ready(z)
                t1=clock()
            state,diag=step(z,*inp)
            if split:
                ready((state,diag))
                t2=clock()
            if diagnostic:
                with jax.default_matmul_precision(mode):
                    assert jax.config.jax_default_matmul_precision==mode
                    y=dec(state)
            else:
                y=dec(state)
        else:
            y,diag=solve(*inp)
            state={}
        if time_interp:
            y=time_interp(y)
        ready((y,state,diag))
        t3=clock()
        if normalize:
            y=ready(normalize(y))
        t4=clock() if normalize else t3
        if output and not batch:
            y=ready(output(y))
        t5=clock() if output and not batch else t4
        sec=dict(native=t3-start,convert=t4-t3,core=t4-start,output=t5-t4)
        if split:
            sec.update(encode=t1-start,solve=t2-t1,bank=t3-t2,decode=t5-t2,staged=t5-start)
        else:
            sec['total']=t5-start
        return sec,y,state,diag
    return work,invoke,output


def reduce_ref(y,c,n):
    # For kinetic grids contract the reference one axis at a time, on device.
    if c['d']!=4:
        return A.reference(np.asarray(y),c,n)
    fields=[]
    m=y.shape[-1]
    for x in A.coords(c,n):
        if np.max(abs(x*m-np.rint(x*m)))<1e-12:
            z=y
            for i in range(-4,0):
                z=j.take(z,j.asarray(np.rint(x*m),int),axis=i)
        else:
            P=j.asarray(A.card(m,x,False))
            z=y
            for _ in range(4):
                z=j.moveaxis(z,-4,-1)@P.T
        fields.append(np.asarray(z))
    return A.combine(fields)


class Fresh(Study):
    def references(self,p):
        c=self.cfg
        self.data.update(parameters=p.params,training=check_seeds(self.tag,p,c),disagreement={})
        self.refs={n:{} for n in c['sizes']}
        self.eq={}
        for n in c['sizes']:
            self.eq[n]=None
            if c['d']==4:
                self.eq[n]=A.combine([A.equilibrium(p.kind,x) for x in A.coords(c,n)])
                np.save(self.out/f'equilibrium_{n}.npy',self.eq[n])
                self.data['disagreement'][str(n)]=[]
        for i in self.dev+self.test:
            y=ready(p.reference(i))
            assert bool(j.all(j.isfinite(y)))
            for n in c['sizes']:
                ref=reduce_ref(y,c,n)
                self.refs[n][i]=ref
                np.save(self.out/f'ref_{n}_{i}.npy',ref)
            del y
            if c['d']==4:
                import physics
                k=c['second']
                y=ready(physics.solve(p.kind,k,k,*p.inputs(k,i),c['ref'][1],False,frames=2))
                for n in c['sizes']:
                    alt=reduce_ref(y,c,n)
                    np.save(self.out/f'alt_{n}_{i}.npy',alt)
                    diff=A.relative(alt,self.refs[n][i],self.eq[n],c)
                    assert np.isfinite(diff).all()
                    self.data['disagreement'][str(n)].append(float(diff.max()))
                del y
            print('reference',i,flush=True)
        self.save()
        jax.clear_caches()
        gc.collect()

    def run(self,p,spec,n,mode='single',dev=False,source=None):
        c=self.cfg
        name,width,rule,steps,m=spec
        batch=mode=='batch'
        diag32=mode in ('highest','default')
        model=width is not None
        cases=self.dev if dev else self.test
        split=model and not dev and n==c['anchor'] and mode=='single'
        reps=A7['anchor_reps'] if not dev and not batch and n==c['anchor'] and not diag32 else A7['reps']
        if clock()>self.end-160:
            raise RuntimeError('allocation reserve')
        work,invoke,out=make(p,c,spec,n,mode)
        row=dict(method=name,model=model,width=width,rule=rule,steps=steps,mesh=m,side=n,work=work,
                 dev=dev,source=source,outputs=c['outputs'],mode='float32' if diag32 else mode,
                 series=mode,id='cell%04d'%len(self.data['rows']),runs=[],reps=reps)
        print('begin',row['id'],spec,n,mode,'dev' if dev else 'test',flush=True)
        inputs={i:ready(p.inputs(work,i)) for i in cases}
        if batch:
            ids=cases*2
            packed=ready(jax.tree.map(lambda *x:j.stack(x),*[inputs[i] for i in ids]))
            assert len(ids)==A7['batch']
            invoke(packed)
        else:
            invoke(inputs[cases[0]])
            if split:
                invoke(inputs[cases[0]],True)
        keys={}
        ref=self.refs[n]
        def capture(ret,i,rep,part):
            record(self.out,c,row,ret,i,rep,part,ref[i],self.eq[n],keys)
        for rep in range(reps):
            if batch:
                burn(PLAN['burn'])
                times,y,state,stats=invoke(packed)
                # Deliver separately, outside the batched core clock.
                per={k:v/len(ids) for k,v in times.items()}
                for idx,i in enumerate(ids):
                    take=lambda a:a[idx]
                    u=y[idx]
                    v=ready(out(u)) if out else u
                    capture((per,v,jax.tree.map(take,state),jax.tree.map(take,stats)),
                            i,rep*2+idx//len(cases),'total')
                    del u,v
                del y,state,stats
            else:
                for i in map(int,self.rng.permutation(cases)):
                    for part in self.rng.permutation(['total','split']).tolist() if split else ['total']:
                        burn(PLAN['burn'])
                        ret=invoke(inputs[i],part=='split')
                        capture(ret,i,rep,part)
                        del ret
        observed(row,cases)
        # Independent full invocations alone determine ranking and the native split.
        for k in ('native','convert','core','output'):
            row['times'][k]=[float(np.median([a['seconds'][k] for a in row['runs']
                              if a['case']==i and a['part']=='total'])) for i in cases]
        row['core_ms']=float(1000*np.median(row['times']['core']))
        audit(p,c,row,cases,ref,self.eq[n],self.out)
        row['strict']=passes(row,'strict')
        self.data['rows'].append(row)
        print('end',row['id'],row['accepted'],row['error'],row['core_ms'],row['ms'],row['audit']['worst'],flush=True)
        if not dev or len(self.data['rows'])%5==0:
            self.save()
        return row

    def get_panel(self,spec):
        name,w,r,s,_=spec
        if w is None:
            return self.base
        return self.panel(name,[w,r,s])

    def screen(self):
        current=None
        for spec in specs(self.cfg):
            pack=spec[:4] if spec[1] else (spec[0],spec[-1])
            if current!=pack:
                jax.clear_caches()
                gc.collect()
                p=self.get_panel(spec)
                if not hasattr(self,'base'):
                    self.base=p
                    self.references(p)
                current=pack
            self.run(p,spec,self.cfg['anchor'],dev=True)
        self.data['rank']=rankings(self.cfg,self.data['rows'])
        self.save()
        print('FROZEN',self.data['rank'],flush=True)

    def evaluate(self):
        c=self.cfg
        anchor=c['anchor']
        index={r['id']:r for r in self.data['rows']}
        pool={}
        def measure(k,n,mode='single'):
            token=k,n,mode
            if token not in pool:
                spec=key(index[k])
                p=self.get_panel(spec)
                if mode in ('highest','default'):
                    spec=(*spec[:-1],n)
                pool[token]=self.run(p,spec,n,mode,source=k)
                jax.clear_caches()
                gc.collect()
            return pool[token]
        chosen=[]
        for name,levels in self.data['rank'].items():
            for rule,group in levels.items():
                order=group['order']
                ids=order or ([group['diagnostic']] if group['diagnostic'] else [])
                track=[]
                for k in ids:
                    trial=measure(k,anchor)
                    track.append(k)
                    if passes(trial,rule):
                        break
                group['tested']=track
                group['blind']=ids[0] if ids else None
                group['fallback']=track[-1] if order and passes(trial,rule) else None
                for k in [group['blind'],group['fallback']]:
                    if k and k not in chosen:
                        chosen.append(k)
        self.save()
        for k in chosen:
            measure(k,anchor,'batch')
        if 'diagnostic' in c:
            k=self.data['rank']['Model']['median']['blind']
            if k:
                for mode in ('highest','default'):
                    measure(k,c['diagnostic'],mode)
        for n in c['sizes']:
            if n!=anchor:
                for k in self.rng.permutation(chosen).tolist():
                    measure(k,n)
        self.save()
        (self.out/'COMPLETE').write_text(hashlib.sha256((self.out/'result.json').read_bytes()).hexdigest()+'\n')


def main(tag):
    tag=tag.removesuffix('q')
    c=config(tag,PLAN,extended=os.environ['SLURM_JOB_NAME'] in ('mr_b2q_2','mr_hardq_2'))
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',flush=True)
    assert os.environ['SLURM_JOB_NAME'].startswith('mr_'+tag+'q_')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    assert 'H200' in gpu and len(jax.devices())==1
    assert int(os.environ['MR_HOURS'])==c['hours']
    OUT.mkdir()
    data=dict(panel=tag,plan=PLAN,config=c,delivery=A7,job=os.environ['SLURM_JOB_ID'],
              commit=os.environ['SOURCE_COMMIT'],gpu=gpu,jax_backend='gpu',version=jax.__version__,
              precision='highest',dtype='float64',rows=[],rank={},setups=[])
    run=Fresh(tag,c,data,clock()+3600*c['hours']-120)
    run.screen()
    run.evaluate()


if __name__=='__main__':
    main(sys.argv[1])
