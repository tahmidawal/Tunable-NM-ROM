"""Local-only miniatures. No production seeds or checkpoints changed."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import trial10 as t
import menu10
import numpy as np
import jax
import jax.numpy as j

assert jax.default_backend()=='gpu' and jax.config.x64_enabled
print(jax.devices(),jax.config.jax_default_matmul_precision)
for tag,p in t.A10['panels'].items():
    cfg=t.config(tag,t.PLAN)
    specs=list(t.specs(tag))
    assert len(set(specs))==len(specs)
    assert all(t.batch_memory(tag,cfg,s,16)<115 for s in specs)
    print(tag,len(specs))
if sys.argv[1]=='memory':
    cfg=t.config('landau',t.PLAN,True)
    pairs=list(t.specs('landau'))
    assert all(t.batch_memory('landau',cfg,s,16)<115 for s in pairs)
    assert all(t.batch_memory('landau',cfg,s,64)>115 for s in pairs if s[-1]!=80)
    assert all(t.batch_memory('landau',cfg,s,64)<115 for s in pairs if s[-1]==80)
    assert not set(t.A11['seeds']).intersection(w for p in t.A10['panels'].values() for w in p['seeds'])
    import dense
    x=j.asarray(np.random.default_rng(40).normal(size=(4,2,8,8,8,8)))
    lift=dense.transfer(8,10,4,False)
    y=jax.vmap(lift)(x)
    assert y.shape==(4,2,10,10,10,10)
    np.testing.assert_allclose(y,j.stack([lift(a) for a in x]),atol=1e-12)
    print('Landau retry',cfg['retry'],'largest B16 GB',max(t.batch_memory('landau',cfg,s,16) for s in pairs))
elif sys.argv[1]=='flow':
    import fluids
    sys.path.insert(0,str(fluids.ROOT/'conv-ns3d/v2'))
    import engine
    p=fluids.Panel.__new__(fluids.Panel)
    p.cfg=dict(selection10=True,T=.2)
    p.tag='hard'
    p.E=engine
    x=j.asarray(np.random.default_rng(37).normal(size=(3,12,12,12))*.01)
    y=p.spectral(12,67)(x,.01)
    assert y.shape==(6,3,12,12,12) and j.all(j.isfinite(y))
    np.testing.assert_allclose(y[0],p.spectral(12,65)(x,.01)[0],atol=1e-12)
else:
    t.A10.update(dev=2,test=2,batches=[2,8],margin=.9,target=.9,reps=1)
    c=t.config('easy',t.PLAN)
    c.update(seed=47228,eval_seed=47229,score=8,work=32,ref=[48,30],sizes=[32],interface=24,anchor=32)
    t.PLAN['burn']=.005
    t.specs=lambda tag:iter([('Model',16,96,5,20),('CNAB2',None,None,10,20)])
    d=dict(rows=[],setups=[],cohorts={},skipped=[],config=c,protocol=t.A10)
    with tempfile.TemporaryDirectory(dir='.tmp') as folder:
        trial=t.Trial('easy',dict(c),d,t.clock()+600,Path(folder))
        trial.execute()
        print([(r["method"],r["accepted"],r["error"]) for r in d["rows"]])
        assert len(d['rows'])==8 and all(r['accepted'] for r in d['rows'])
        assert all(r['source'] is not None for r in d['rows'][2:])
        assert d['cohorts']['dev']['seed']!=d['cohorts']['eval']['seed']
        print(d['rank'])
print('SMOKE PASSED')
