"""E1 common development screen, positive integer time search and grid meshes."""
from functools import partial
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import sites as s
import three as a
import wider as w
import broad_bench as e

TARGETS=[.01,.005,.0025]
# smallest passing source on a finite list, plus next pass in small dimensions
GRIDS={1:[(8,20),(10,20),(12,24),(14,24),(16,24),(16,28),(16,32),(20,32),(20,36),(24,36),(24,40),(28,44),(32,48)],
       2:[(8,20),(10,24),(12,24),(12,28),(14,28),(14,32),(16,32),(16,36),(20,36),(20,40),(24,40)],
       3:[(8,20),(8,24),(10,24),(10,28),(12,24),(12,28),(12,32),(14,28),(14,32),(16,32)]}

def keys(spec,n):return s.name([*spec,n])

def setup(r):
    p=int(r['panel'][-1])
    s.configure(p,16)
    seeds=[w.seed(p,i) for i in (0,1,3)]+[2026122810+p]
    zs=a.dev(p)
    if p==2:
        seeds.append(2026123202)
        zs=np.vstack([zs,np.random.default_rng(seeds[-1]).random((48,12))])
    r.update(p=p,n=s.N,mesh=[s.X,s.V],targets=TARGETS,params=zs,seeds=seeds,family='E1',T=w.T,
             screen={},picks=[],cost={},limits={},rules={},floors={})
    return zs

class Search:
    def __init__(self,r,refs):
        self.r=r
        self.refs=refs
        self.traces={}
        self.memo={}
        self.data={}

    def test(self,spec,args,n,gate,complete=False):
        k=keys(spec,n)
        zs=self.r['params']
        h=self.memo.setdefault(k,[])
        if len(h) and max(h)>gate and not complete:return False
        raw=self.data.setdefault(k,[])
        for i in range(len(h),len(zs)):
            z=zs[i]
            u=z.astype('f' if spec[-1]==32 else 'd')
            y=s.batch(u[None],args,n,spec,'dense')
            B,S=jax.device_get(s.diagnostic(y[0],z,self.refs[i][0]))
            del y
            B=B.reshape(4,2,4,4).sum(-1)
            v=s.err(B)
            if not np.isfinite(v).all():
                h.append(1.e99);raw.append(np.zeros_like(B))
                break
            raw.append(B);h.append(float(max(v)))
            if len(self.traces)==0 and max(h)<.01:
                self.traces[k]=[S]
            elif k in self.traces:self.traces[k].append(S)
            if h[-1]>gate and not complete:break
        peak=max(h)
        if k in self.traces and (peak>.01 or len(self.traces[k])!=len(zs)):del self.traces[k]
        ok=len(h)==len(zs) and peak<=gate
        self.r['screen'][k]=dict(spec=spec,steps=n,cases=len(h),peak=peak,unstable=peak>1)
        print(k,len(h),round(peak,8),flush=True)
        return ok

    def tune(self,spec,args,hi,target):
        gate=.8*target
        if not self.test(spec,args,hi,gate):return False
        lo=0
        while hi>lo+1:
            n=(lo+hi)//2
            if self.test(spec,args,n,gate):hi=n
            else:lo=n
        row=[spec,hi,target]
        if row not in self.r['picks']:self.r['picks'].append(row)
        return True

    def close(self):
        for k in self.traces:
            if len(self.traces[k])==len(self.r['params']):
                self.r['control']=k
                self.data['trace']=self.traces[k]
                break
        assert 'control' in self.r
        np.savez_compressed('output/blocks.npz',**self.data)
        print(self.r['picks'],flush=True)

def develop(g):
    p=g.r['p']
    for method in s.METHODS:
        hi=12 if method.endswith('4') else 32
        keep=1 if p==3 else 2
        meshes=sorted(GRIDS[p],key=lambda t:t[0]*t[1])
        for target in TARGETS:
            have=0
            for x,v in meshes:
                if p==3 and method=='Real' and (x*v>14*32 or (target<.01 and v<28)):continue
                eligible=False
                for bits in (32,64):
                    spec=(method,x,v,bits)
                    args=jax.device_put(e.bundle(p,spec))
                    if g.tune(spec,args,hi,target):
                        eligible=True
                        if p==3:break
                if eligible:have+=1
                if have==keep:break
        jax.clear_caches()

def run(r,_):
    zs=setup(r)
    if r['panel'].startswith('etime'):
        import empirical_time
        return empirical_time.run(r)
    refs=s.refs(r,zs)
    g=Search(r,refs)
    jax.clear_caches()
    if r['panel'].startswith('egrid'):develop(g)
    else:
        import empirical
        empirical.develop(g)
    g.close()
