"""Adapt v2/bench.py and v3/bench.py to shared, device-resident queries."""
from functools import lru_cache
from pathlib import Path
import sys
import jax
import jax.numpy as j
import numpy as np


@lru_cache(None)
def strip_io(n, N):
    # v3 S1 contiguous Nyquist-free Fourier transfers
    import flow as f
    def change(u, side):
        return u if u.shape[-1] == side else f.contiguous(u, side, side//8)
    @jax.jit
    def start(u):
        x = j.rint(j.fft.fftfreq(n//8)*n)[:,None]
        y = j.rint(j.fft.fftfreq(n)*n)[None,:]
        U = change(f.fft(u[:,:N//8]),n)
        return (3*j.maximum(abs(x),abs(y))<n)*1j*f.tau*(x*U[1]-y*U[0])
    @jax.jit
    def finish(w):
        x = j.rint(j.fft.fftfreq(n//8)*n)[:,None]
        y = j.rint(j.fft.fftfreq(n)*n)[None,:]
        psi = 1j*w/(f.tau*j.maximum(x*x+y*y,1))
        v = j.stack([psi*y,-psi*x],axis=1)
        return j.tile(f.ifft(change(v,N)),(1,1,8,1))
    return start,finish


class Adapter:
    def __init__(self, panel, cfg, info, smoke):
        self.shear = panel == "sh"
        self.c = cfg
        v, run = ("v3","wtrain") if self.shear else ("v2","vtrain")
        root = Path("experiments/conv-ns2d")/v
        sys.path.insert(0, str(root.resolve()))
        import flow as f, bank as B, reduced as R
        self.f, self.B, self.R = f, B, R
        self.draw = f.draw
        net = self.net = dict(np.load(root/"runs"/run/"archive/output/bank.npz"))
        if smoke:
            n = 128 if self.shear else 48
            cfg.update(mesh=n, frames=2, widths=[8], rules=[128 if self.shear else 32],
                       steps=[10], full=[[n],[10]], reference=[[n,20],[n*2,20],[n,40]])
        self.N = cfg["mesh"]
        self.k = j.asarray(net["k"])
        self.tables = info["tables"] = {}
        self.decode = B.decoder(self.N) if self.shear else B.decode_fn(self.N)
        info["checkpoint"] = dict(run=run, network_seed=f.cfg["net_seed"],train_seed=f.cfg["train_seed"])

    def case(self, params, i):
        f, N, b = self.f, self.N, self.c["frames"]
        p = params[i]
        def truth(n, s):
            if not self.shear:
                return f.spectral(n,s,N,b)(j.asarray(f.initial(n,p)[0]),p[-1])
            w = f.strip(n,s,b)(j.asarray(f.init_hat(p,n)),p[-1])
            return strip_io(n,N)[1](w)
        ref,space,dt = (truth(*pair) for pair in self.c["reference"])
        def gap(x):
            return float(j.max(j.linalg.norm((x-ref).reshape(b+1,-1),axis=1))/j.linalg.norm(ref[0]))
        h, t = gap(space), gap(dt)
        self.nu = float(p[-1])
        self.u = j.asarray(f.initial(N,p) if self.shear else f.initial(N,p)[0])
        return ref[1:],ref[:1],dict(space=h, time=t, eps=max(h,t), ok=max(h,t)<1e-5),p

    @lru_cache(None)
    def ops(self, r, q):
        G = self.net["G"][:,:r]
        if self.shear:
            both, meta = self.R.operators(self.net,r,q)
            meta["m"] = q*q//16
            ops = both["LSPG"]
        else:
            M, seen = self.R.rules(G)
            assert M > r+2
            ops = self.R.operators(G,self.net["k"],q)
            meta = dict(m=q*q,M=M,seen=seen)
        self.tables[f"{r}_{q}"] = meta
        return jax.block_until_ready((j.asarray(G),ops))

    def prepare(self, spec):
        b, s = self.c["frames"], spec["steps"]
        if spec["kind"] == "full":
            n = spec["mesh"]
            if self.shear:
                start,finish = strip_io(n,self.N)
                run = self.f.strip(n,s,b)
                return lambda: (finish(run(start(self.u),self.nu))[1:],{},0,0)
            run = self.f.spectral(n,s,self.N,b)
            return lambda: (run(self.u,self.nu)[1:],{},0,0)
        G, ops = self.ops(spec["width"],spec["rule"])
        run = self.R.evolve("LSPG",s,b)
        def call():
            a, c = self.B.project(self.u,self.k,G)
            if self.shear:
                a, stat = run(a,self.nu,ops,1e-7)
            else:
                a,c,stat = run(a,c,self.nu,ops,1e-7)
            y = self.decode(a,c,self.k,G)
            return y[1:],dict(a=a,c=c,stat=stat),stat[:,0].sum(),(stat[:,1]!=1).sum()
        return call

    def replay(self, spec, state):
        # Reconstruct full-square conjugate pairs from real coordinates in NumPy,
        # independently of the JAX bank rotations and scatter/strip decoding.
        N = self.N
        k = self.net["k"]
        a = state["a"][1:] @ self.net["G"][:,:spec["width"]].T
        c = state["c"] if self.shear else state["c"][1:]
        z = -1j*a if self.shear else a[:,::2]-1j*a[:,1::2]
        z *= np.exp(-2j*np.pi*(c@k.T))/np.sqrt(2)
        use = np.max(abs(k),axis=1) < N//2
        k, z = k[use], z[:,use]
        pol = k[:,::-1]*np.array([1.,-1.])/np.linalg.norm(k,axis=1)[:,None]
        # The shear is exactly periodic on one eighth of the output.
        nx = N//8 if self.shear else N
        x,y = (k[:,0]//8 if self.shear else k[:,0]), k[:,1]
        spectrum = np.zeros((len(a),2,nx,N),complex)
        spectrum[:,:,x,y] = z[:,None]*pol.T
        spectrum[:,:,-x,-y] = spectrum[:,:,x,y].conj()
        u = j.asarray(np.fft.ifft2(spectrum,norm="forward").real)
        return j.tile(u,(1,1,N//nx,1))
