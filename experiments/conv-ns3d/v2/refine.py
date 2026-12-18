"""A2, additional reference verification and near-stationary solver sensitivity."""
from development import *

@lru_cache(None)
def stream(steps,b=20):
    """Same strict dealiased CNAB2 step as ns3d_fom, carry history across outputs."""
    dt=.2/steps
    @jax.jit
    def advance(state,nu,geom,start):
        k2=geom[1]
        def step(pair,i):
            u,old=pair
            e=F.nonlinear(u,geom)
            den=1+.5*dt*nu*k2
            def first():
                pred=F.project((u+dt*e)/(1+dt*nu*k2),geom)
                ep=F.nonlinear(pred,geom)
                return ((1-.5*dt*nu*k2)*u+.5*dt*(e+ep))/den
            def rest():return ((1-.5*dt*nu*k2)*u+dt*(1.5*e-.5*old))/den
            new=jax.lax.cond(i==0,first,rest)
            return (F.project(new,geom),e),None
        return jax.lax.scan(step,state,start+j.arange(steps//b))[0]
    return advance

def initial(u,g):
    z=F.project(F.fft(u),g)
    return z,j.zeros_like(z)

def normcheck(a,b,u):
    first=float(j.linalg.norm(a-b)/j.linalg.norm(u))
    second=float(j.sqrt(j.sum((a-b)**2)/j.vdot(u,u).real))
    assert np.isfinite(first) and abs(first-second)<1e-9
    return first

def check_ref(par):
    n=384
    N=256
    nu=float(par[-1]); g=F.geometry(n)
    old=j.asarray(H.initial(N,par,fam))
    primary=solver(3200,20)(old,nu,F.geometry(N))
    high=j.asarray(H.initial(n,par,fam))
    a=b=initial(high,g)
    mask=j.max(j.abs(g[0]),axis=0)>2*j.pi*.8*n/3
    sizes=[32,64,96,128,256]
    check=dict(half=[],tail=[],space=[],project={m:[] for m in sizes})
    init={m:resample(high,m) for m in sizes}
    out=[]
    for i in range(21):
        if i:
            a=stream(3200)(a,nu,g,(i-1)*160)
            b=stream(6400)(b,nu,g,(i-1)*320)
        y=F.ifft(a[0]); z=F.ifft(b[0])
        check["half"].append(normcheck(y,z,high))
        check["tail"].append(float(j.linalg.norm(b[0]*mask)/j.linalg.norm(F.fft(high))))
        check["space"].append(normcheck(y,resample(primary[i],n),high))
        out.append(resample(z,N))
        for m in sizes:
            check["project"][m].append(normcheck(resample(primary[i],m),resample(z,m),init[m]))
    summary={k:max(check[k]) for k in ("half","tail","space")}
    summary["project"]={k:max(v) for k,v in check["project"].items()}
    summary["frames"]=check
    return primary,j.stack(out),summary

def run_refinement(par,rep):
    dev=rep["kind"]=="fine"
    if dev:data,tensors=build(rep)
    else:data=load(64,rep)
    rep.update(refined=[],dev=[],refconfig=dict(N=384,high=6400,low=3200,base=256,repair=dev))
    h=heads(64)["r128_head"]; x=args(data,h); gh=S.spectral_basis(x[0],64)
    for ci,p in enumerate(par):
        nu=float(p[-1])
        print("refine",ci,flush=True)
        base,hi,checks=check_ref(p)
        entry=dict(check=checks)
        for name,tr in [("original",base),("finer",hi)]:
            ref=transfer(tr,64)
            pred=query(64,128,8,40,20)(ref[0],nu,*x)
            st=states(ref[0],nu,x,h)
            entry[name],_=inspect_state(name,ci,st,gh,pred,ref,negative=True)
            del _,pred,st
        rep["refined"].append(entry)
        del base
        if dev:
            row=model_ladders(ci,data,tensors,nu,hi,measure=False)
            rep["dev"].append(dict(ref=checks,**row))
        del hi
        write(OUT/"result.json",rep)
