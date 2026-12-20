"""A10. Generate a sealed second cohort only after writing the entire development ranking."""
from functools import lru_cache
from trial7 import (Fresh,PLAN,OUT,make,clock,ready,burn,observed,record,audit,
                    hashlib,gc,jax,j,np,subprocess,os,sys)
from menu10 import A10,A11,RULES,config,specs,key,rank,pass_dev,pass_eval,separation,batch_memory
from measure import write


def pack_samples(row,refs,out):
    """Compress exact sample bits after the on-node replay. Check the round trip."""
    for name in {r['archive'] for r in row['runs']}:
        i=int(name.split('_')[1])
        with np.load(out/name) as z:
            data=dict(z)
        a=data.pop('sample')
        bits=a.view(np.uint64)^refs[i].view(np.uint64)
        delta=bits.view(np.uint8).reshape(-1,8).T.copy()
        np.savez_compressed(out/name,delta=delta,**data)
        with np.load(out/name) as z:
            b=z['delta'].T.copy().view(np.uint64).reshape(a.shape)^refs[i].view(np.uint64)
        assert np.array_equal(b,a.view(np.uint64))


class Trial(Fresh):
    def run(self,p,spec,n,mode='single',dev=False,source=None,B=1):
        c=self.cfg
        name,width,rule,steps,m=spec
        batch=mode=='batch'
        diag32=mode in ('highest','default')
        model=width is not None
        cases=self.dev
        split=model and not dev and n==c['anchor'] and mode=='single'
        reps=A10['reps']
        if clock()>self.end-160:
            raise RuntimeError('allocation reserve')
        work,invoke,out=make(p,c,spec,n,mode)
        row=dict(method=name,model=model,width=width,rule=rule,steps=steps,mesh=m,side=n,work=work,
                 dev=dev,source=source,outputs=c['outputs'],mode='float32' if diag32 else mode,
                 series=mode if not batch else f'batch{B}',batch=B,id='cell%04d'%len(self.data['rows']),runs=[],reps=reps)
        print('begin',row['id'],spec,n,mode,'dev' if dev else 'test',flush=True)
        inputs={i:ready(p.inputs(work,i)) for i in cases}
        if batch:
            ids=cases*(B//len(cases))
            packed=ready(jax.tree.map(lambda *x:j.stack(x),*[inputs[i] for i in ids]))
            assert len(ids)==B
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
                            i,rep*(B//len(cases))+idx//len(cases),'total')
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
        row['strict']=pass_eval(row,'strict')
        row['screen']=pass_dev(row)
        pack_samples(row,ref,self.out)
        self.data['rows'].append(row)
        print('end',row['id'],row['series'],B,flush=True)
        if not dev or len(self.data['rows'])%5==0:
            self.save()
        return row


    def setup(self,dev):
        if not dev:
            self.cfg['seed']=self.cfg['eval_seed']
        first=next(specs(self.tag,'edge' in self.cfg))
        self.base=self.get_panel(first)
        super().references(self.base)
        c=self.cfg
        phase='dev' if dev else 'eval'
        # Each phase uses local case indices 0..15 and its own reference arrays.
        for prefix in ('ref','alt','equilibrium'):
            for f in self.out.glob(prefix+'_*.npy'):
                f.rename(f.with_name(phase+'_'+f.name))
        co=self.data['cohorts']
        co[phase]=dict(seed=c['seed'],**{k:self.data.pop(k) for k in ('parameters','training','disagreement')})
        if not dev:
            self.data['separation']=separation(self.tag,co['dev']['parameters'],co['eval']['parameters'])
            assert self.data['separation']>1e-12
        self.last=first[:4]
        self.current=self.base

    def timed(self,spec,source=None,B=1):
        block=spec[:4] if spec[1] else (spec[0],spec[-1])
        if block!=self.last:
            self.current=None
            jax.clear_caches()
            gc.collect()
            self.current=self.get_panel(spec)
            self.last=block
        return self.run(self.current,spec,self.cfg['anchor'],'single' if B==1 else 'batch',
                        dev=source is None,source=source,B=B)

    def execute(self):
        c,d=self.cfg,self.data
        assert len(self.dev)==A10['dev']==A10['test'] and not self.test
        if self.tag=='b3':
            self.module.cube.C.table=lru_cache(2)(self.module.cube.C.table)
        self.setup(True)
        for spec in specs(self.tag,'edge' in self.cfg):
            self.timed(spec)
        dev={r['id']:r for r in d['rows']}
        groups=rank(c,d['rows'])
        d['rank']=groups
        write(self.out/'frozen.json',dict(rank=groups,dev=list(dev),seeds=[c['seed'],c['eval_seed']]))
        d['frozen_sha']=hashlib.sha256((self.out/'frozen.json').read_bytes()).hexdigest()
        self.save()
        print('FROZEN',d['frozen_sha'],flush=True)
        self.setup(False)
        trials={}
        order=sorted((x for g in groups.values() for x in g['order']),key=lambda x:dev[x]['core_ms'])
        for x in order:
            trials[x]=self.timed(key(dev[x]),x)
        chosen=[]
        for name,g in groups.items():
            for rule in RULES:
                passing=[x for x in g['order'] if pass_eval(trials[x],rule)]
                g[rule]=min(passing,key=lambda x:trials[x]['core_ms'],default=None)
            for x in (g['blind'],g['strict'],g['median']):
                if x and x not in chosen:
                    chosen.append(x)
        self.save()
        for x in chosen:
            spec=key(dev[x])
            for B in A10['batches']:
                gb=batch_memory(self.tag,c,spec,B)
                if gb>A10['memory_limit_gb']:
                    assert B>16
                    d['skipped'].append(dict(source=x,batch=B,GB=gb))
                    continue
                self.timed(spec,x,B)
        self.save()
        (self.out/'COMPLETE').write_text(hashlib.sha256((self.out/'result.json').read_bytes()).hexdigest()+'\n')


def main(tag):
    tag=tag.removesuffix('p')
    job=os.environ['SLURM_JOB_NAME']
    c=config(tag,PLAN,job=='mr_'+A11['attempt'],job in ('mr_b2p_2','mr_b3p_2','mr_shearp_2'))
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',flush=True)
    assert os.environ['SLURM_JOB_NAME'].startswith('mr_'+tag+'p_')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    assert 'H200' in gpu and len(jax.devices())==1
    assert int(os.environ['MR_HOURS'])==c['hours']
    OUT.mkdir()
    data=dict(panel=tag,plan=PLAN,config=c,protocol=A10,cohorts={},skipped=[],job=os.environ['SLURM_JOB_ID'],
              commit=os.environ['SOURCE_COMMIT'],gpu=gpu,jax_backend='gpu',version=jax.__version__,
              precision='highest',dtype='float64',rows=[],rank={},setups=[])
    run=Trial(tag,dict(c),data,clock()+3600*c['hours']-120)
    run.execute()


if __name__=='__main__':
    main(sys.argv[1])
