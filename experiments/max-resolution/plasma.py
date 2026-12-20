"""vlasov4d v2. Split neural.evolve at the analytic cold start and save each iteration count."""
from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as j

ROOT = Path(__file__).resolve().parents[1]/'vlasov4d'
sys.path.insert(0,str(ROOT))
import physics as p
import neural as net
import bank
import dense


@jax.jit
def encode(cold, a):
    return cold[:,0]+a*cold[:,1]


def make_march(steps):
    @jax.jit
    def march(c0, k, operators):
        L,J,H = operators
        h = .5*p.T/steps
        B = h*(k*L+J/k)
        A = j.eye(len(B))-B
        inv = j.linalg.inv(A)
        quad = h*H/k

        def nonlinear(c):
            return (quad@c)@c

        def step(c,_):
            base = c+B@c+nonlinear(c)
            scale = j.linalg.norm(c)

            def residual(x):
                return base+nonlinear(x)-A@x

            def update(state):
                x,res,it = state
                y = x+inv@res
                return y,residual(y),it+1

            def more(state):
                x,res,it = state
                return (j.linalg.norm(res)>p.TOLS[0]*scale)&(it<60)

            x,res,it = jax.lax.while_loop(more,update,(c,residual(c),0))
            return x,(x,it,j.linalg.norm(res)/scale)
        _, (w,it,err) = jax.lax.scan(step,c0,None,length=steps)
        return dict(w=w[steps//2-1::steps//2]),dict(model=it,relative=err)
    return march


class Panel:
    def __init__(self, tag, cfg):
        self.kind = 'L' if tag == 'landau' else 'T'
        self.cfg = cfg
        _,lo,hi,_ = p.KINDS[self.kind]
        self.params = np.random.default_rng(cfg["seed"]).uniform(lo,hi,(cfg["count"],2))
        self.methods = ['Strang','Centered']
        f = ROOT/'runs'/('s2l' if self.kind == 'L' else 'm2t')/'weights.npz'
        self.weights = dict(np.load(f))
        r = cfg['width']
        ops,self.meta = net.operators(self.weights,self.kind,r,cfg['rule'],net.select(self.weights,r))
        self.cold,*self.ops = jax.device_put(ops)
        self.step = make_march(cfg['steps'])
        a,k = self.inputs(None,0)
        w,stat = self.step(encode(self.cold,a),k,self.ops)
        original,err,its = net.evolve((self.cold,*self.ops),a,k,cfg['steps'],p.TOLS[0])
        gap = float(j.linalg.norm(w['w']-original[1::2])/j.linalg.norm(original[1::2]))
        assert gap < 1e-9 and int(its) == int(stat['model'].sum())
        self.validation = dict(march=gap)
        self.equilibrium = np.asarray(p.eq(self.kind,cfg['score']))

    def inputs(self,L,i):
        return tuple(map(j.asarray,self.params[i]))

    def reference(self,i):
        L,s = self.cfg['ref']
        return p.solve(self.kind,L,L,*self.inputs(L,i),s,False,frames=2)

    def full(self,L,method):
        return lambda a,k:(p.solve(self.kind,L,L,a,k,self.cfg['full'],method=='Centered',frames=2),{})

    def rom(self,L):
        data = net.decode_data(self.weights,self.kind,L,self.cfg['width'])
        if L>=192:
            return (lambda a,k:encode(self.cold,a),lambda c,a,k:self.step(c,k,self.ops),
                    lambda st:dense.chunked_kinetic(L,data,st["w"]))

        # Full outputs at large sizes are tuples of dense slabs.
        @jax.jit
        def decode(data,w):
            return dense.kinetic(L,data,w)
        return (lambda a,k:encode(self.cold,a),lambda c,a,k:self.step(c,k,self.ops),
                lambda st:decode(data,st['w']))

    def replay(self,L,w):
        # Reconstruct on the common lattice with NumPy only, applying the
        # coefficient vector to the core before the two velocity contractions.
        n = self.cfg['score']
        z = np.arange(n)*12/n-6
        a = np.outer(z,np.arange(1,15))*np.pi/6
        h = np.c_[np.cos(a),np.sin(a)]
        for i in range(3):
            h = h@self.weights[f'w{i}']+self.weights[f'b{i}']
            if i < 2:
                h = h/(1+np.exp(-h))
        core = np.tensordot(w,self.weights['core'][:w.shape[1]],axes=1)
        modes = (h@core@h.T)*64
        coords = np.indices((n,n)).reshape(2,-1).T
        phase = 2*np.pi*(coords@bank.WAVE.T)/n
        X = np.c_[np.ones(n*n),np.sqrt(2)*np.cos(phase),np.sqrt(2)*np.sin(phase)]
        fields = (X@modes.reshape(len(w),13,-1)).reshape(len(w),n,n,n,n)
        return fields+self.equilibrium
