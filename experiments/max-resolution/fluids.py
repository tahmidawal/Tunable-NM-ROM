"""Adapt conv-ns2d/v2, v3 and conv-ns3d/v2. One import tree per job."""
from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as j
import periodic
import initial

ROOT = Path(__file__).resolve().parents[1]

def outputs(cfg,steps):
    if cfg.get("interface") and steps%5:
        return steps
    return min(steps,5)


class Panel:
    def __init__(self, tag, cfg):
        self.tag, self.cfg = tag,cfg
        self.methods = ['CNAB2','FD-FFT']
        if tag == 'hard':
            self.cube()
            return
        shear = tag == 'shear'
        if shear:
            self.methods.append('Strip')
        root = ROOT/'conv-ns2d'/('v3' if shear else 'v2')
        sys.path.insert(0,str(root))
        import flow,bank,reduced
        self.flow,self.bank = flow,bank
        self.params = flow.draw(cfg['seed'],cfg['count'])
        self.validation = periodic.validate(2)
        r = cfg['width']
        net = dict(np.load(root/'frozen.npz'))
        self.G = net['G'][:,:r]
        self.k = net['k']
        self.args = jax.device_put((self.k,self.G))
        if shear:
            ops,self.meta = reduced.operators(net,r,cfg['rule'])
            self.ops = ops['LSPG']
        else:
            self.ops = reduced.operators(self.G,self.k,cfg['rule'])
            tests,seen = reduced.rules(self.G)
            self.meta = dict(M=tests, seen=seen)
        self.evolve = reduced.evolve("LSPG",cfg["steps"],outputs(cfg,cfg["steps"]))
        self.tol = j.asarray(flow.cfg['prod'])

    def cube(self):
        sys.path.insert(0,str(ROOT/'conv-ns3d/v2'))
        import engine as E
        self.E = E
        self.params = E.H.parameters(self.cfg["seed"],self.cfg["count"],E.fam)
        self.validation = periodic.validate(3,E.FD)
        r = self.cfg['width']
        self.bank_n = 64 if self.cfg["kind"]=="Span" else 128
        if self.bank_n == 64:
            import span
            self.G,self.args,self.meta = span.load(E,r,self.cfg["rule"])
            self.init,self.run = span.functions(r,self.cfg["steps"])
            return
        self.meta = E.heads(128)['r96_head'].copy()
        assert (self.meta['rank'],self.meta['M'],self.meta['steps']) == (r,self.cfg['rule'],20)
        # Load only the designated immutable checkpoint after hash verification.
        E.P = dict(E.P,R=[r])
        model = E.load(128,self.meta)
        self.args = E.args(model,self.meta)
        self.init,self.run = E.state_functions(128,r,8,self.cfg['steps'],False)
        self.G = np.asarray(self.args[0])

    def inputs(self,L,i):
        q = self.params[i]
        if self.tag == 'hard':
            u = self.E.H.initial(L,q,self.E.fam)
        elif self.tag == 'shear':
            u = self.flow.initial(L,q)
        else:
            u = initial.vortex(L,j.asarray(q),self.flow.cfg["amplitude"]) if L>=8192 else self.flow.initial(L,q)[0]
        return j.asarray(u),j.asarray(q[-1])

    def reference(self,i):
        L,steps = self.cfg['ref']
        if self.tag == 'shear':
            p = self.params[i]
            w = self.flow.truth(p,L,steps,outputs=5)
            v = np.fft.ifft2(self.flow.velocity(w),norm='forward').real
            return j.asarray(np.tile(v,(1,1,8,1)))
        if not hasattr(self,'ref_fn'):
            self.ref_fn = self.spectral(L,steps)
        return self.ref_fn(*self.inputs(L,i))

    def spectral(self,L,steps):
        if self.tag == 'hard':
            if self.cfg.get('selection10') and steps%5:
                from delivery import physical_times
                advance=self.E.F.make_solver(self.cfg['T']/steps,steps,1)
                @jax.jit
                def op(u,nu,geom):
                    return physical_times(advance(u,nu,geom))
            else:
                op = self.E.solver(steps,5)
            geom = self.E.F.geometry(L)
            return lambda u,nu:op(u,nu,geom)
        return self.flow.spectral(L,steps,L,outputs(self.cfg,steps))

    def full(self,L,method):
        cfg = self.cfg
        steps = cfg['full']
        if method == 'CNAB2':
            f = self.spectral(L,cfg.get('spectral_steps',steps))
            return lambda u,nu:(f(u,nu),{})
        if method == 'Strip':
            # Identical physical input and output contracts including tiling.
            f = self.flow
            advance = f.strip(L,steps,outputs(cfg,steps))

            @jax.jit
            def run(u,nu):
                x = j.rint(j.fft.fftfreq(L//8)*L)[:,None]
                y = j.rint(j.fft.fftfreq(L)*L)[None,:]
                U = f.fft(u[:,:L//8])
                w = advance(1j*f.tau*(x*U[1]-y*U[0]),nu)
                psi = 1j*w/(f.tau*j.maximum(x*x+y*y,1))
                v = f.ifft(j.stack([psi*y,-psi*x],axis=1))
                return j.tile(v,(1,1,8,1)),{}
            return run
        return periodic.build(cfg['d'],steps,cfg["T"],outputs(cfg,steps),method)

    def rom(self,L):
        if self.tag == 'hard':
            E = self.E
            step = self.cfg['steps']//5

            def encode(u,nu):
                return self.init(E.resample(u,self.bank_n),self.args)

            def solve(ic,u,nu):
                w,c,info = self.run(ic,nu,self.args,0.)
                return dict(w=w,c=c), dict(model=info[:,3],objective=info[:,2])

            def decode(s):
                return E.decode(self.args[0],s['w'][::step],s['c'][::step],self.bank_n,L)
            return encode,solve,decode

        shear = self.tag == 'shear'
        decoder = self.bank.decoder(L) if shear else self.bank.decode_fn(L)
        @jax.jit
        def frames(w,c,k,G):
            if shear:
                return jax.lax.map(lambda a:decoder(a[None],c,k,G)[0],w)
            return jax.lax.map(lambda wc:decoder(wc[0][None],wc[1][None],k,G)[0],(w,c))

        if self.cfg.get("tiled"):
            from a2 import make
            frames=make(L,self.k,shear,self.cfg.get("symmetric",False))

        def solve(ic,u,nu):
            a,c = ic
            if shear:
                w,info = self.evolve(a,nu,self.ops,self.tol)
            else:
                w,c,info = self.evolve(a,c,nu,self.ops,self.tol)
            return dict(w=w,c=c),dict(model=info[:,0],reason=info[:,1],
                                       gradient=info[:,2],failed=j.sum(info[:,1]!=1))
        return (lambda u,nu:self.bank.project(u,*self.args),solve,
                lambda s:frames(s['w'],s['c'],*self.args))

    def replay(self,L,w,c):
        n = self.cfg['score']
        if self.tag == 'hard':
            # Independent CPU shift, then evaluate on the score lattice by
            # folding the retained Fourier coefficients, including Nyquist
            # contributions when no spectral resize occurs.
            cent = (c[0]+np.cumsum(w[:,-3:],axis=0))%1.
            np.testing.assert_allclose(np.exp(2j*np.pi*c),np.exp(2j*np.pi*cent),atol=1e-10,rtol=0)
            step = self.cfg['steps']//5
            f = (w[::step,:-3]@self.G.T).reshape(-1,3,self.bank_n,self.bank_n,self.bank_n)
            freq = np.rint(np.fft.fftfreq(self.bank_n)*self.bank_n)
            def one(v,shift):
                h = np.fft.fftn(v,axes=(-3,-2,-1),norm='forward')
                for axis,t in enumerate(shift):
                    phase = np.exp(-2j*np.pi*freq*t)
                    if L != self.bank_n:
                        phase[np.abs(freq)>=min(self.bank_n,L)//2] = 0.
                    h *= phase.reshape((self.bank_n,)+(1,)*(2-axis))
                for axis in range(1,4):
                    shape = h.shape[:axis]+(self.bank_n//n,n)+h.shape[axis+1:]
                    h = h.reshape(shape).sum(axis)
                return np.fft.ifftn(h,axes=(-3,-2,-1),norm='forward').real
            return np.stack([one(v,t) for v,t in zip(f,cent[::step])])

        k = self.k
        a = w@self.G.T
        if self.tag == 'shear':
            z = -1j*a*(np.max(abs(k),axis=1)<L//2)
        else:
            z = a[:,::2]-1j*a[:,1::2]
        z *= np.exp(-2j*np.pi*(c@k.T))/np.sqrt(2.)
        direction = k[:,::-1]*[1.,-1.]/np.linalg.norm(k,axis=1)[:,None]
        spec = np.zeros((len(w),2,n,n),complex)
        for v,b in zip(spec,z):
            for field,p in zip(v,direction.T):
                np.add.at(field,(k[:,0]%n,k[:,1]%n),p*b)
        return 2*np.fft.ifft2(spec,norm='forward').real
