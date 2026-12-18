"""Development convergence ladders for the hard family."""
from engine import *

def shifted_tensor(G, n, ids, p):
    """November interp rule. Fold the Fourier series BEFORE sampling, never truncate it.

    Bank and curl values retain the original grid normalization. The real test
    extraction includes the original volume factor, independent of p.
    """
    r = G.shape[1]
    k = F.geometry(n)[0]
    shift = j.asarray(np.random.default_rng(P["rule_seed"]).random(3) / p)
    phase = j.exp(1j * j.einsum("i...,i->...", k, shift))
    ix = j.asarray(np.rint(np.fft.fftfreq(n)*n).astype(int) % p)

    def sample(f):
        h = F.fft(f)
        def fold(a):
            a = a * phase
            if n != p:
                # Separate one-dimensional folds minimize scatter work.
                for _ in range(3):
                    a = j.moveaxis(a, 1, -1)
                    a = j.zeros((*a.shape[:-1], p), dtype=a.dtype).at[..., ix].add(a)
            return F.ifft(a)
        return fold(h), fold(1j * F.cross(k, h))

    fields, curls = jax.vmap(sample)(j.asarray(G.T).reshape(r, 3, n, n, n))
    idx, pol, cos, wave = SR.ids_to_arrays(ids, p)
    undo = j.exp(-2j * j.pi * (wave @ shift))

    @jax.jit
    def column(u, omega, index, polar, cosine, phase_inv):
        spec = F.fft(jax.vmap(lambda v: F.cross(v, omega))(u))
        selected = spec[:, :, index[:, 0], index[:, 1], index[:, 2]]
        v = j.einsum("rcm,mc->rm", selected, polar) * phase_inv
        return (np.sqrt(2*n**3) * j.where(cosine, v.real, -v.imag)).T

    return j.stack([column(fields, curls[i], idx, pol, cos, undo) for i in range(r)], axis=2)



@partial(jax.jit,static_argnums=1)
def transfer(y,n):
    return jax.lax.map(lambda u:E.P.spec_resample(u,n),y)

def full(y,ref,info=None,rtol=1e-8):
    a=S.comparator_score(y,ref)
    if info is not None:
        a["cg"]=cg(info,rtol)
        if not a["cg"]["ok"]:a["failed"]="CG"
    return a

def q1(hi,lo,nu):
    out={}
    for n in P["space"]:
        y=solver(1600,20)(resample(hi[0],n),nu,F.geometry(n))
        out[f"sp_{n}"]=full(transfer(y,256),lo)
    u=resample(hi[0],64); geom=F.geometry(64)
    r=solver(3200,20)(u,nu,geom)
    out["cnerr"]=full(solver(6400,20)(u,nu,geom),r)
    for t in P["steps"]:
        out[f"cn_{t}"]=full(solver(t,20)(u,nu,geom),r)
    for n in [32,48,64]:
        for s in ["cnab2","rk4"]:
            for t in P["steps"][:-1]:
                y=solver(t,20,s)(resample(u,n),nu,F.geometry(n))
                out[f"{s}_{n}_{t}"]=full(transfer(y,64),transfer(hi,64))
    for n in [32,48,64,96]:
        y,info=fd(n,160,20)(resample(hi[0],n),nu)
        out[f"fdsp_{n}"]=full(transfer(y,256),hi,info)
    u=resample(hi[0],32)
    def solve(t):return fd(32,t,20,1e-10)(u,nu)
    r,info=solve(1280)
    out["fdref"]=cg(info,1e-10)
    for t in P["steps"][:-1]+[2560]:
        y,info=solve(t)
        out[f"fd_{t}"]=full(y,r,info,1e-10)
    return out

def time_cost(ci,n,u,nu,ref,x,gh):
    ic=np.array(u); native=np.array(ref[0])
    geom=F.geometry(n)
    methods=[(m,k) for m in ("head","cn") for k in
             (P["steps"][:-1] if n==64 else [40 if m=="head" else 160])]
    def call(m,k):
        if m=="cn":
            op=solver(k,5)
            a=time.perf_counter()
            y=np.asarray(op(jax.device_put(native),nu,geom))
            return dict(query=time.perf_counter()-a),None,y
        start,run=state_functions(64,128,8,k,False)
        a=time.perf_counter()
        init=jax.block_until_ready(start(jax.device_put(ic),x))
        b=time.perf_counter()
        st=jax.block_until_ready(run(init,nu,x,0.))
        d=time.perf_counter()
        y=np.asarray(decode(x[0],st[0][::k//5],st[1][::k//5],64,n))
        e=time.perf_counter()
        return dict(query=e-a,input=b-a,evolve=d-b,decode=e-d),st,y
    for m,k in methods:call(m,k)
    rng=np.random.default_rng([P["random"],ci,n])
    rows={}
    for rep in range(5):
        for idx in rng.permutation(len(methods)):
            m,k=methods[idx]; key=f"{m}_{k}"
            burn()
            costs,st,y=call(m,k)
            if m=="cn":
                sc=full(j.asarray(y),ref)
            else:
                sc,_=inspect_state(f"t{n}_{k}_{rep}",ci,st,gh,j.asarray(y),ref)
                del _
            if rep and not sc.get("failed"):
                assert np.max(np.abs(np.subtract(sc["errors"],rows[key][0]["errors"])))<=1e-9
            rows.setdefault(key,[]).append(dict(**costs,**sc))
            del st,y
    return rows

def model_ladders(ci,data,tensors,nu,hi,measure=True):
    ref=transfer(hi,64); u=ref[0]
    norm=j.linalg.norm(u)
    rows={}; dist={}; quad={}; mesh={}; timings={}
    for r in P["R"]:
        h=heads(64)[f"r{r}_head"]
        x=args(data,h)
        gh=S.spectral_basis(x[0],64)
        def rollout(name,setting,level,ops):
            st=states(u,nu,ops,setting,level)
            k=setting["steps"]//20
            y=decode(ops[0],st[0][::k],st[1][::k],64,64)
            row,y2=inspect_state(name,ci,st,gh,y,ref,level,negative=True)
            rows[name]=row
            return y2
        for level in ["prod","tight","check"]:
            prev=None
            for t in P["steps"]:
                name=f"{r}_{level}_{t}"
                y=rollout(name,dict(h,steps=t),level,x)
                if prev is not None:
                    dist[name]=S.gap(y,prev,norm)
                if level!="prod":
                    old="prod" if level=="tight" else "tight"
                    with np.load(Path("tmp/witness")/rows[f"{r}_{old}_{t}"]["file"]) as z:
                        y0=S.independent(gh,j.asarray(z["w"][::t//20]),j.asarray(z["centers"][::t//20]),64)
                    dist[name+"_cont"]=S.gap(y,y0,norm)
                prev=y
        if r==128:
            for p in P["quad"][::-1]:
                trial=(*x[:2],tensors[p],*x[3:])
                v=rollout(f"q{p}",h,"tight",trial)
                if p==P["quad"][-1]:best=v
                else:quad[p]=S.gap(v,best,norm)
            st=states(u,nu,x,h)
            for n in P["outputs"]:
                print("mesh",ci,n,flush=True)
                target=transfer(hi,n)
                y=decode(x[0],st[0][::2],st[1][::2],64,n)
                mesh[n],other=inspect_state(f"o{n}",ci,st,gh,y,target,negative=True)
                del other,y
                if measure:timings[n]=time_cost(ci,n,u,nu,target[::4],x,gh)
                del target
        del gh
    return dict(rows=rows,dist=dist,quad=quad,mesh=mesh,cost=timings)

def build(rep):
    data=load(64,rep)
    h=heads(64)["r128_head"]
    x=args(data,h)
    ids,_=SR.test_mode_ids(64,h["M"])
    kmax=max(abs(k) for i in ids for k in i["wave"])
    assert 62+kmax<P["quad"][-1]
    tensors={}
    for p in P["quad"][::-1]:
        tensors[p]=shifted_tensor(x[0],64,ids,p).block_until_ready()
        print("rule",p,flush=True)
    mismatch=float(j.linalg.norm(tensors[P["quad"][-1]]-x[2])/j.linalg.norm(x[2]))
    assert mismatch<1e-9,mismatch
    rep.update(tensor=mismatch,kmax=kmax,dev=[],settings=heads(64))
    return data,tensors

def study(par,rep):
    data,tensors=build(rep)
    for ci,p in enumerate(par):
        print("development",ci,flush=True)
        nu=float(p[-1])
        hi,checks,lo=truth(p)
        baselines=q1(hi,lo,nu)
        del lo
        row=model_ladders(ci,data,tensors,nu,hi)
        rep["dev"].append(dict(ref=checks,full=baselines,**row))
        del hi
        write(OUT/"result.json",rep)
