"""Vlasov v2 full-field benchmark. Decode all four frames in each invocation."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
import jax
import jax.numpy as j

sys.path.insert(0,str(Path("experiments/vlasov4d").resolve()))
import neural as net
import physics as p
import measure


@jax.jit
def decode(data,C):
    n = data[0].shape[0]
    return jax.vmap(net.decode,(None,0))(data,C).reshape(len(C),n,n)


@jax.jit
def prolong(f,A,B):
    return jax.vmap(measure.prolong,(0,None,None))(f,A,B)


class Adapter:
    def __init__(self,panel,cfg,info,smoke):
        self.kind = panel[-1].upper()
        tag = "n2lb" if panel == "vl" else "n2t"
        self.weights = dict(np.load(f"experiments/vlasov4d/runs/{tag}/output/weights.npz"))
        self.tables = info["tables"] = {}
        info["checkpoint"] = dict(run=tag,train_seed=p.KINDS[self.kind][-1],network_seed=20261218)
        if smoke:
            cfg.update(widths=[8],rules=[48],steps=[64],mesh=16,reference=[[16,16,64],[8,32,64],[16,16,32]],full=[[[8,16]],[32]])
        self.n = n = cfg["mesh"]
        self.cfg = cfg
        # Independent evaluation of both MLP hidden layers and output, from audit2.py.
        phase = np.outer(np.linspace(-np.pi,np.pi,n,endpoint=False),np.arange(1,15))
        z = np.column_stack((np.cos(phase),np.sin(phase)))
        for layer in range(3):
            z = z@self.weights["w"+str(layer)]+self.weights["b"+str(layer)]
            if layer!=2:
                z = z*expit(z)
        self.mat = (64*(z@self.weights["core"]@z.T)).reshape(40,13*n*n)
        x,y = np.meshgrid(np.arange(n)*2*np.pi/n,np.arange(n)*2*np.pi/n,indexing="ij")
        t = np.stack([x,y,2*x,2*y,x+y,x-y],axis=-1).reshape(-1,6)
        self.basis = j.asarray(np.column_stack((np.ones(n*n),np.sqrt(2)*np.cos(t),np.sqrt(2)*np.sin(t))))
        v = np.arange(n)*12/n-6
        h = p.maxwell(self.kind,v,np)
        self.eq = np.outer(h,h).ravel()

    def draw(self,seed,count):
        _,lo,hi,_ = p.KINDS[self.kind]
        return np.random.default_rng(seed).uniform(lo,hi,(count,2))

    def case(self,params,i):
        self.a,self.k = jax.device_put(tuple(params[i]))
        def solve(nx,nv,steps):
            return p.solve(self.kind,nx,nv,self.a,self.k,steps)
        ref,fine,half = (solve(*args) for args in self.cfg["reference"])
        base = ref-p.eq(self.kind,self.n)
        dv = float(j.max(p.norms(fine[:,:,:,::2,::2]-ref[:,::2,::2])/p.norms(base[:,::2,::2])))
        dt = float(j.max(p.norms(half-ref)/p.norms(base)))/3
        tail = float(j.max(p.tail(ref,p.eq(self.kind,self.n))[1])) if self.n==64 else 0.
        check = dict(velocity=dv,time=dt,tail=tail,eps=max(dv,dt,tail),ok=max(dv,dt)<.002 and tail<.001)
        return ref,base,check,params[i]

    @lru_cache(None)
    def ops(self,r,b):
        sel = net.select(self.weights,r)
        ops,meta = net.operators(self.weights,self.kind,r,b,sel)
        self.tables[f"{r}_{b}"] = meta
        return jax.block_until_ready((jax.device_put(ops),net.decode_data(self.weights,self.kind,self.n,r)))

    @lru_cache(None)
    def interp(self,n):
        if self.n == 64:
            return measure.interpolation(n)
        d = 2*np.pi*(np.arange(self.n)[:,None]/self.n-np.arange(n)/n)
        return j.asarray((1+2*sum(np.cos(k*d) for k in range(1,n//2))+np.cos(n//2*d))/n)

    def prepare(self,spec):
        s = spec["steps"]
        if spec["kind"]=="full":
            nx,nv = spec["mesh"]
            A,B = self.interp(nx),self.interp(nv)
            def call():
                y = p.solve(self.kind,nx,nv,self.a,self.k,s)
                return prolong(y,A,B),{},0,0
            return call
        ops, data = self.ops(spec["width"],spec["rule"])
        def model():
            W,err,it = net.evolve(ops,self.a,self.k,s,1e-10)
            field = decode(data,W).reshape((4,)+(self.n,)*4)
            return field,dict(W=W,residual=err),it,~(err<=1e-10)
        return model

    def replay(self,spec,state):
        u = (state["W"]@self.mat[:spec["width"]]).reshape(4,13,-1)
        u[:,0] += self.eq
        return (self.basis@j.asarray(u)).reshape((4,)+(self.n,)*4)
