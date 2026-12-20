"""Paired replay of W5 sources and new models. All three outputs at equal batches."""
from functools import partial
from pathlib import Path
import json
import numpy as np
import jax
import jax.numpy as j
import three as a
import broad_times as bt
import broad_bench as e
import wide_train as t
import wider as w
from physics import OUT

ROM=('Product','Factor','Global')


@partial(jax.jit,static_argnames=('kind','mode'))
def batched(z,args,count,kind,mode):
    def one(u):
        y=a.state(u,args,count,1 if mode=='state' else 4,kind)
        if mode=='state':return y
        return a.output(u,y,args,kind,mode)
    return jax.vmap(one)(z)


@partial(jax.jit,static_argnames=('kind','mode'))
def probe(z,args,count,kind,mode):
    # Spatial zero is a native node of all supports. Save its velocity coefficients.
    h=a.state(z,args,count,1 if mode=='state' else 4,kind)
    if kind=='Product':return h[(slice(None),)+ (0,)*((len(z)-4)//4)]
    return args[0][0][0]@a.core(h,args)


def archive(r,p,mode,spec,count,args,refs):
    for batch in ([1,2,64] if p<3 else [1,2]):
        key=e.key(spec,count)+'_'+mode+'_'+str(batch)
        assert key not in r['times']
        item,proof=bt.benchmark(r['params'],refs,args,spec,mode,count,batch)
        r['times'][key]=item
        np.savez_compressed(OUT/f'd{p}{key}.npz',proof=proof)
        print(p,key,max(item['errors']),np.median(item['timing']),flush=True)
    method=spec[0]
    if method in ROM:
        raw=np.stack([np.asarray(probe(z.astype('f' if spec[-1]==32 else 'd'),args,count,method,mode)) for z in r['params']])
        np.savez_compressed(OUT/f'd{p}{key}_probe.npz',raw=raw)


def rebuild(p,n,X,V):
    zs=a.training(p,n)
    data=j.concatenate([a.compress(t.make_data(p,zs[i:i+4]),X,V) for i in range(0,n,4)])
    return a.global_basis(data,n*4)


def models(r,p,refs,learned,settings):
    X,V,Q=[j.asarray(learned[k]) for k in ('X','V','Q')]
    ops=a.operators(p,X,V)
    prev=None
    for name,steps in settings.items():
        *parts,bits=name.split('_')
        kind=parts[0]
        if kind=='Product':
            args=a.product(p,np.asarray(Q))
            x,m,_=a.CHOICE[p]
        elif kind=='Factor':
            x,m=map(int,parts[1:])
            args=a.truncate(ops,x,m)
        else:
            n,R=map(int,parts[1:])
            if prev!=n:
                C=rebuild(p,n,X,V)
                prev=n
            args=a.truncate(ops,X.shape[1],V.shape[1],C[:R])
            x,m=R,n
        spec=(kind,x,m,int(bits))
        args=a.cast(args,int(bits))
        for mode,count in steps.items():
            if count is not None:archive(r,p,mode,spec,count,args,refs)
    jax.clear_caches()


def grids(r,p,refs,menu):
    for tag,services in menu.items():
        method,bits=tag.split('_')
        for mode,items in services.items():
            for x,v,count in items:
                spec=(method,x,v,int(bits))
                args=jax.device_put(e.bundle(p,spec))
                archive(r,p,mode,spec,count,args,refs)
        jax.clear_caches()
    for bits in (32,64):
        for v,num in [(16,8),(24,16),(32,32)]:
            spec=('Lin',0,v,bits)
            args=jax.device_put(e.bundle(p,spec))
            for mode in e.SERVICES:
                archive(r,p,mode,spec,num*(4 if mode=='state' else 1),args,refs)
        jax.clear_caches()


def run(r,_):
    frozen=json.loads(Path('freeze.json').read_text())
    menu=json.loads(Path('shortlist.json').read_text())
    r.update(family='wide',bydim={},mesh=[a.N],T=w.T,steps='per service',width=frozen,seeds={})
    for p in (1,2,3):
        u=dict(rows=[],times={},rank_seed=2026122640+p,precision_menu=[32,64])
        refs=e.cases(u,p,f'd{p}')
        models(u,p,refs,dict(np.load(f'learned{p}.npz')),frozen[str(p)]['settings'])
        grids(u,p,refs,menu[str(p)])
        r['seeds'][p]=u['seeds']
        r['bydim'][p]=u
        del refs
        print('dimension finished',p,flush=True)
