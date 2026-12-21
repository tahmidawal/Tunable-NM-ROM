"""Frozen E1 test. Every build uses only the original training trajectories."""
from pathlib import Path
import json
import jax
import numpy as np
import empirical as m
import sites as s
import three as a
import site_time as timer

def compile_rule(ops,C,H,HC,spec,record):
    if spec[0] not in s.ROM:return jax.device_put(timer.e.bundle(s.P,spec))
    pod=spec[0] in ('POD','PodEQ')
    args=m.rebuild(ops,C if pod else None,HC if pod else H,spec,record['rule'])
    return a.cast(args,spec[-1])

def run(r):
    p=s.P
    m.install()
    freeze=json.loads(Path('efreeze.json').read_text())[str(p)]
    assert freeze['picks'] and all(x<=.008 for x in freeze['dev'].values())
    for tag,h in freeze['hashes'].items():assert len(h)==64
    # Draw only in a staged, locked timing job. Development entry point never calls this.
    seed=2027011000+p
    zs=np.random.default_rng(seed).random((24,4+4*p))
    old=[r['params'],a.training(p,max(384,s.POD.get(p,(24,))[0])),m.w.cases(p,2)]
    for k in ([2026123100+p,2026123302] if p==2 else [2026123100+p]):
        old.append(np.random.default_rng(k).random(zs.shape))
    assert set(map(tuple,zs)).isdisjoint(map(tuple,np.vstack(old)))
    r.update(params=zs,freeze=freeze,times={},omitted={})
    r['seeds'].append(seed)
    refs=s.refs(r,zs,True)
    jax.clear_caches()
    ops,C,r['cost']=s.fit(p in s.POD)
    H=m.library(p,ops,None)
    HC=m.library(p,ops,C) if C is not None else None
    archive={'reference':dict(np.load('output/reference.npz'))}
    jax.clear_caches()
    for config,count in freeze['picks']:
        spec=tuple(config)
        args=compile_rule(ops,C,H,HC,spec,freeze['rules'].get(m.ident(spec)))
        for mode in ('state','dense'):
            for B in (1,2,8,64):
                timer.timing(r,spec,args,count,mode,B,refs,archive)
        del args
        jax.clear_caches()
    del archive['reference']
    np.savez_compressed('output/times.npz',**archive)
