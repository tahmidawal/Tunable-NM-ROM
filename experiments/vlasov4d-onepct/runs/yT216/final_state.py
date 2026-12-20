"""Final-state-only development exceptions found in R1 after R2."""
from pathlib import Path
from time import perf_counter
import json
import jax
import numpy as np
import jax.numpy as j
import three as a
import three_clock as clock
import broad_bench as e
import wider as w
import wide_train as t
from physics import OUT

EXTRA={1:(96,160),2:(1536,1536),3:(1536,6144)}


def development(p,row):
    z=a.dev(p)
    row.update(params=z,seeds=[w.seed(p,i) for i in [0,1,3]],reference=t.REF[p],train_mesh=w.REF[p])
    x,v=t.REF[p]
    refs=[]
    for i,u in enumerate(z):
        y=w.solution(u,w.harmonic(p,x),v,16)
        h=w.lift(y,16,16)
        np.savez_compressed(OUT/f'd{p}ref{i}.npz',view=w.samples(h))
        refs.append((h,t.measure(y,u,a.cold.cardinal(x,16)[0])))
        print('reference',p,i,flush=True)
    n,rank=EXTRA[p]
    learned=dict(np.load(f'learned{p}.npz'))
    X,V=(j.asarray(learned[k]) for k in ('X','V'))
    a.study.burn()
    before=perf_counter()
    C=clock.rebuild(p,n,X,V)
    args=jax.block_until_ready(a.truncate(a.operators(p,X,V),X.shape[1],V.shape[1],C[:rank]))
    row.update(rebuild=perf_counter()-before,width=rank,training=n)
    for bits in (32,64):
        a.tune(row,refs,f'Global_{n}_{rank}',"Global",args,bits,('state',))


def timing(p,row):
    menu=json.loads(Path('shortlist.json').read_text())[str(p)]
    selected=json.loads(Path('final.json').read_text())[str(p)]
    refs=e.cases(row,p,f'd{p}')
    clock.models(row,p,refs,dict(np.load(f'learned{p}.npz')),selected)
    for label,states in menu.items():
        method,bits=label.split('_')
        for x,v,count in states['state']:
            spec=method,x,v,int(bits)
            clock.archive(row,p,'state',spec,count,jax.device_put(e.bundle(p,spec)),refs)
        jax.clear_caches()
    for bits in (32,64):
        for v,num in [(16,8),(24,16),(32,32)]:
            spec='Lin',0,v,bits
            clock.archive(row,p,'state',spec,4*num,jax.device_put(e.bundle(p,spec)),refs)
        jax.clear_caches()


def run(r,_):
    r.update(family='wide',bydim={},mesh=[16],T=w.T,steps='total',width=EXTRA,seeds={})
    for p in (1,2,3):
        row=dict(d=p,rows=[],times={},rank_seed=2026122640+p)
        (development if r['panel']=='finalfitL' else timing)(p,row)
        r['bydim'][p]=row
        r['seeds'][p]=row['seeds']
        jax.clear_caches()
