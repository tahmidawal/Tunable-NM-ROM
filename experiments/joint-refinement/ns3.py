"""Hard E1 packages, off-grid tensors and streamed projected CN/AB2 truth."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np

sys.path.insert(0,str(Path("experiments/conv-ns3d/v2").resolve()))
import engine as E
from engine import F,H,SR,S,jax,j
from development import shifted_tensor
import refine


def synthetic():
    # Tiny synthetic fixture from conv-ns3d/v2/smoke.py. Never used in production.
    n,r,k = 12,6,2
    rng = np.random.default_rng(87)
    def z(*s):
        return j.asarray(.1*rng.normal(size=s))
    G = j.linalg.qr(jax.vmap(lambda u:F.project_field(u,F.geometry(n)))(z(r,3,n,n,n)).reshape(r,-1).T)[0]
    op = SR.build_operators_fast(np.asarray(G),n,96,check_modes=4)[0]
    arm = E.E.RK.RankArms(n,.2,G,{key:op[key] for key in ("A","T","lam","Dd")})
    p = dict(W1=z(k,8),b1=z(8),W2=z(8,8),b2=z(8),W3=z(8,r),b3=z(r),Ws=z(k,r))
    arm.add_head(r,r,dict(p=p,Z=z(32,k)))
    return {r:arm},{r:dict(rank=r,M=96,steps=20,k=k)}


@lru_cache(None)
def geom(n):
    return F.geometry(n)


class Adapter:
    def __init__(self,panel,cfg,info,smoke):
        self.smoke = smoke
        if smoke:
            cfg.update(mesh=12,widths=[6],steps=[10],frames=5,rules=[12],
                       full=[[12],[10]],reference=[[16,40],[12,40],[16,20]])
            self.arms,self.heads = synthetic()
        else:
            self.arms = E.load(64,info)
            self.heads = {r:E.heads(64)[f"r{r}_head"] for r in cfg["widths"]}
        self.N, self.b, self.cfg = cfg["mesh"],cfg["frames"],cfg
        self.tables = info["tables"] = {}
        info["checkpoint"] = dict(seed=0,heads=self.heads,initial_iterations=12,training=E.P["train"])

    def draw(self,seed,count):
        return H.parameters(seed,count,E.fam)

    def reference(self,n,s,p):
        # Stream the v2 reference to avoid storing 21 full 256^3 vector fields.
        u = j.asarray(H.initial(n,p,E.fam))
        g = geom(n)
        x = refine.initial(u,g)
        out = [E.resample(u,self.N)]
        for k in range(self.b):
            x = refine.stream(s,self.b)(x,self.nu,g,k*(s//self.b))
            out.append(E.resample(F.ifft(x[0]),self.N))
        return j.stack(out).block_until_ready()

    def case(self,params,i):
        p = params[i]
        self.nu = float(p[-1])
        ref,coarse,half = (self.reference(n,s,p) for n,s in self.cfg["reference"])
        self.u = ref[0]
        space,dt = (S.full_score(x,ref)["e"] for x in (coarse,half))
        return ref[1:],ref[:1],dict(space=space,time=dt,eps=max(space,dt),ok=max(space,dt)<1e-5),p

    @lru_cache(None)
    def ops(self,w,q):
        h = self.heads[w]
        x = E.args(self.arms,h)
        ids,_ = SR.test_mode_ids(self.N,h["M"])
        T = shifted_tensor(x[0],self.N,ids,q).block_until_ready()
        meta = dict(m=q**3,M=h["M"],k=h["k"])
        if q>=72:
            meta["tensor_gap"] = float(j.linalg.norm(T-x[2])/j.linalg.norm(x[2]))
            assert meta["tensor_gap"]<1e-9,meta
        self.tables[f"{w}_{q}"] = meta
        return (*x[:2],T,*x[3:])

    def prepare(self,spec):
        s,N = spec["steps"],self.N
        if spec["kind"]=="full":
            n = spec["mesh"]
            run = E.solver(s,self.b,spec["method"])
            g = geom(n)
            def full():
                y = run(E.resample(self.u,n),self.nu,g)
                return E.resample(y,N)[1:],{},0,0
            return full
        w = spec["width"]
        q = 16 if self.smoke and spec["rule"]==80 else spec["rule"]
        x = self.ops(w,q)
        start,run = E.state_functions(N,w,self.heads[w]["k"],s,False)
        stride = s//self.b
        def model():
            a,c,stat = run(start(self.u,x),self.nu,x,0.)
            y = E.decode(x[0],a[::stride],c[::stride],N,N)
            return y[1:],dict(w=a,c=c,stat=stat),stat[:,3].sum(),(~j.isfinite(stat)).sum()
        return model

    @lru_cache(maxsize=1)
    def spectrum(self,w):
        return S.spectral_basis(self.arms[w].prefix(w),self.N)

    def replay(self,spec,state):
        a,c = state["w"],state["c"]
        positions = (c[0]+np.cumsum(a[:,-3:],axis=0))%1.
        assert np.max(abs(np.exp(2j*np.pi*c)-np.exp(2j*np.pi*positions)))<1e-9
        stride = spec["steps"]//self.b
        return S.independent(self.spectrum(spec["width"]),j.asarray(a[stride::stride]),
                             j.asarray(positions[stride::stride]),self.N)
