"""Couple conv-complexity banks and E0 family generation, CN-R and lattice."""
import sys
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import jax
import jax.numpy as j

for folder in ("jcp-combined","jcp-combined/vendor/quad3d/vendor/burgers3d-span","jcp-references"):
    sys.path.insert(0, str(Path("experiments",folder).resolve()))
import refcore as fd
import cohorts as family


@lru_cache(None)
def transfer(d,n,N):
    # Nodal mesh with walls. Cubic Lagrange includes the physical zero wall.
    if n<N:
        t = np.arange(1,N)*n/N
        idx = np.clip(np.floor(t).astype(int)-1,0,n-3)[:,None]+np.arange(4)
        weights = np.ones_like(idx,float)
        for i in range(4):
            for k in range(4):
                if k!=i:
                    weights[:,i] *= (t-idx[:,k])/(i-k)
        M = np.zeros((N-1,n+1))
        M[np.arange(N-1)[:,None],idx] = weights
        M = j.asarray(M[:,1:-1])
    else:
        assert n%N==0
        M = None
    @jax.jit
    def map_grid(flat,matrix):
        u = flat.reshape((len(flat),)+(n-1,)*d)
        if n>=N:
            h = n//N
            return u[(slice(None),)+(slice(h-1,None,h),)*d]
        for axis in range(1,d+1):
            u = j.moveaxis(j.tensordot(u,matrix,axes=([axis],[1])),-1,axis)
        return u
    return lambda flat: map_grid(flat,M)


@jax.jit
def summary(z, tol):
    mask = j.arange(len(z["res"])) < z["stages"]
    bad = mask & ~(z["res"] <= tol)
    return j.maximum(z["nwt"],0).sum(), bad.sum()


class Adapter:
    def __init__(self, panel, cfg, info, smoke):
        self.d = int(panel[1])
        self.c, self.smoke = cfg, smoke
        if smoke:
            cfg.update(widths=[16], rules=["gauss20" if self.d==2 else "lat2048"], steps=[10],
                       mesh=16, full=[[16],[10]], reference=[[16,5],[16,10],[16,20]])
            family.b3.N_REF = 17
        self.N = N = cfg["mesh"]
        self.tables = info["tables"] = {}
        if self.d==2:
            import c2common as C
            settings = [dict(Rp=w, name=f"R{w}",rule=q) for w,q in zip(cfg["widths"],cfg["rules"])]
            self.bank = C.Bank(dict(settings=settings),N)
            self.GT = np.concatenate([np.concatenate([np.asarray(a) for a in row],axis=1)
                                      for row in self.bank.Grot]).T
            info["checkpoint"] = dict(run="dn256b", ordering="rotation_R512", network_code=16,train_seed=0,extra_seed=1000)
        else:
            import c3common as C
            bk = C.load_bank("W1024")
            self.rules = C.load_rules()
            if smoke:
                bk["T"] = bk["T"][:,:16]
            self.bank = C.Tables(N+1,bk,cfg["widths"])
            self.GT = np.concatenate([np.asarray(g) for g in self.bank.tb["GTb"]])
            info["checkpoint"] = dict(run=bk["name"],sha256=bk["sha256"],train_seed=923701,network_seed=923715,subset_seed=923002)
        self.C = C

    def draw(self,seed,count):
        return family.rowwise_2d(seed,count,"family") if self.d==2 else family.C3.table(seed,count)

    @lru_cache(None)
    def solver(self,n):
        return fd.make_solver(self.d,n)

    def case(self,params,i):
        if self.d==2:
            p = params[i]
            self.nu = float(p[-1])
            def initial(n):
                return family.ic_2d(n,p)[1:-1,1:-1].ravel()
            self.u = j.asarray(family.ic_2d(self.N,p))
        else:
            p = dict(family.b3.table_row(params,i), s_star=params["s_star"][i])
            self.nu = float(p["nu"])
            def initial(n):
                return family.ic_3d(n,params,i)
            self.u = j.asarray(initial(self.N))
        self.inputs = {n:j.asarray(initial(n)) for n in self.c["full"][0]}
        def reference(n, s):
            z = self.solver(n)(j.asarray(initial(n)),self.nu,.25/s,"cnr",1e-11,1e-9)
            it, bad = summary(z,1e-11)
            assert int(bad)==0 and int(z["stages"])==s+2
            u = transfer(self.d,n,self.N)(z["out"])
            return u, dict(it=int(it),res=float(j.max(z["res"][:s+2])))
        (a,b,ref), stats = zip(*(reference(*x) for x in self.c["reference"]))
        def gap(x,y):
            return float(j.max(j.linalg.norm((x-y)[1:].reshape(5,-1),axis=1))/j.linalg.norm(ref[0]))
        coarse, fine = gap(a,b),gap(b,ref)
        order = float(np.log2(coarse/fine))
        truth = dict(checks=stats,order=order,eps=fine/3,ok=1.7<=order<=2.3)
        if os.getenv("JR_DUAL")=="1":
            assert self.d==3 and max(float(j.max(j.abs(v[0]-ref[0]))) for v in (a,b))<1e-12
            vm,vf = (4*b-a)/3,(4*ref-b)/3
            self.corrected = vf[1:]
            truth.update(corrected_eps=gap(vm,vf),correction=gap(ref,vf))
        return ref[1:],ref[:1],truth,p

    @lru_cache(None)
    def ops(self,w,q):
        C = self.C
        if self.d==2:
            data = C.Setting(self.bank, dict(Rp=w,name=f"R{w}",rule=q))
            self.tables[f"{w}_{q}"] = dict(m=data.m["main"],M=data.M,trust=data.trust)
            return data.q["GAL"],data.data["main","GAL"],data.cold
        X, weights = self.rules[q]
        data = self.bank.rule_data(w,X,weights)
        spread = self.bank.bank["spread"]
        trust = .05*float(spread[str(w)]) if not self.smoke else 1.
        solver = C.Solvers(self.N+1,w,trust,1e-3,6)
        self.tables[f"{w}_{q}"] = dict(m=len(X),M=self.bank.M_of[w],trust=trust)
        return solver.ad("LSPG"),C.T2.form_data(data,{},"LSPG"),None

    def prepare(self, spec):
        s = spec["steps"]
        if spec["kind"]=="full":
            n = spec["mesh"]
            runner = self.solver(n)
            grid = transfer(self.d,n,self.N)
            def full():
                z = runner(self.inputs[n],self.nu,.25/s,"cnr",1e-8,1e-7)
                it,bad = summary(z,1e-8)
                return grid(z["out"])[1:],{},it,bad
            return full
        q = spec["rule"]
        if self.smoke:
            q = self.c["rules"][0]
        run,data,cold = self.ops(spec["width"],q)
        form, scheme = ("GAL","BDF2") if self.d==2 else ("LSPG","CN")
        schedule = self.C.T2.sched(scheme,.25/s,*self.C.tol_of(form,"prod"))
        def call():
            if self.d==2:
                z = run(self.u,self.nu,data,cold,schedule)
                y = z["fields"][:,1:-1,1:-1]
            else:
                z = run(self.u,self.nu,data,schedule)
                y = z["fields"].reshape((6,)+(self.N-1,)*3)
            st = z["stats"]
            return y[1:],dict(W=z["W"],it=st["step_it"],reason=st["step_reason"]),st["it_sum"],st["nfail"]
        return call

    def replay(self,spec,state):
        # Monolithic host multiplication, no device block-prefix decoder.
        y = state["W"][1:] @ self.GT[:spec["width"]]
        return j.asarray(y.reshape((5,)+(self.N-1,)*self.d))
