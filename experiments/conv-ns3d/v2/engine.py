"""Hard family B. Keep the deployed head query as the production oracle."""
from functools import lru_cache, partial
from pathlib import Path
import gc, json, sys, hashlib, time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/"unified-head-span"
HARD=ROOT/"hard/ns3d-hard"
sys.path.insert(0,str(HARD))
import hoat as E
from pipeline import H,F,HR,SR,jax,jnp as j
import fd_fom as FD
sys.path.insert(0,str(ROOT/"cost"))
import ns_query as LM
import selfconv as S

P=json.loads((HERE/"plan.json").read_text())
OUT=Path("output")
fam=H.FAMILIES["B"]
resample=partial(jax.jit,static_argnums=1)(E.P.spec_resample)
def write(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,default=lambda a:np.asarray(a).tolist())+"\n")

def parameters(kind):
    key,num=("published","oldcount") if kind=="replay" else ("development","devcount") if kind in ("dev","fine") else ("fresh","heldcount")
    seed=P[key]
    p=H.parameters(seed,P[num],fam)
    if key=="fresh":
        previous=[H.parameters(x,1024,fam) for x in P["train"]+[P["published"],P["development"]]]
        known=set(map(tuple,np.vstack(previous)))
        assert not known.intersection(map(tuple,p))
    assert len(set(map(tuple,p)))==len(p)
    return seed,p

def heads(n):
    return {k:v for k,v in json.loads((HARD/f"frozen_rank/frozen_{n}.json").read_text())["arms"].items() if v["kind"]=="head"}

def load(n,report):
    expected={path:sha for sha,path in [r.split() for r in (HERE/"MODELS.sha256").read_text().splitlines()]}
    def verify(path):
        key=str(path)
        got=E.sha(path)
        assert got==expected[key],key
        report.setdefault("hashes",{})[key]=got
    data={}
    for r in P["R"]:
        h=heads(n)[f"r{r}_head"]
        bank=E.PARENT/"bankB" if r==64 else E.BASE/("bank192_s0" if r==192 else "bank128_s0b")
        hd=E.PARENT/f"romdevB_{n}/output/head_k8.npz" if r==64 else E.BASE/f"{'rdev192' if r==192 else 'rdev'}_s0_{n}/output"/E.RK.head_file(r,h["k"],h["width"])
        for path in [bank/f"output/G_{n}.npy",bank/f"output/ops_{n}.npz",hd]:
            verify(path)
        G,op=E.P.load_rom(bank,n)
        arm=E.RK.RankArms(n,.2,G,op)
        arm.add_head(r,r,E.RK.load_head(hd))
        data[r]=arm
        del G,op
    return data

def args(arms,h):
    r=h["rank"]; a=arms[r]
    _,k,p,Z,Hc,Hn=a.heads[r]
    return (a.prefix(r),*a.sliced(r,h["M"]),p,j.zeros((r,0)),Hc,Hn,Z)

@lru_cache(None)
def query(n,r,k,steps,b):
    return HR.make_head_run(.2/steps,steps,steps//b,n,r,k,0,iters=3,damping=1e-6,ic_iters=12)

@lru_cache(None)
def state_functions(n,r,k,steps,tight):
    prepare,coeff,eval_jac,fixed=HR.make_head_step(.2/steps,n,r,k,0,3,1e-6)
    fit=HR.make_code_fit(k,12)
    if len(sys.argv)>1 and sys.argv[1].startswith("fine_"):
        from repair import make_lm
    else:make_lm=LM.make_lm
    solve=make_lm(eval_jac,P["budget"],True)
    @jax.jit
    def start(u,x):
        G,A,T,lam,D,p,C,Hc,Hn,Z=x
        c=SR.grid_centroid(u)
        a=G.T @ SR.shift_field(u,-c*n).ravel()
        idx=j.argmin(Hn-2*(Hc@a))
        z,y=fit(p,Z[idx],a,C)
        return j.concatenate((z,y,j.zeros(3))),c
    @jax.jit
    def evolve(ic,nu,x,tol):
        w0,c0=ic
        G,A,T,lam,D,p,C,*_=x
        op=prepare(nu,A,T,lam,D)
        def step(carry,_):
            w,old,c=carry
            guess=w+(w-old); a=coeff(p,w,C)
            if tight:
                new,info=solve(guess,(a,op,p,C),tol)
            else:
                new,rn=fixed(guess,a,op,p,C)
                info=j.array([1.,0.,rn,3.,3.,0.])
            nc=(c+new[-3:])%1.
            return (new,w,nc),(new,nc,info)
        _,(w,c,info)=jax.lax.scan(step,(w0,w0,c0),None,length=steps)
        w=j.vstack((w0,w))
        return j.hstack((HR.head_apply(p,w[:,:k]),w[:,-3:])),j.vstack((c0,c)),info
    return start,evolve

def states(u,nu,x,h,level="prod"):
    start,run=state_functions(u.shape[-1],h["rank"],h["k"],h["steps"],level!="prod")
    return run(start(u,x),nu,x,P["tols"].get(level,0.))

@partial(jax.jit,static_argnums=(3,4))
def decode(G,w,c,n,size):
    def one(wc):
        a,t=wc
        f=(G@a[:-3]).reshape(3,n,n,n)
        return E.P.spec_resample(SR.shift_field(f,n*t),size)
    return jax.lax.map(one,(w,c))

def inspect_state(tag,case,st,gh,pred,truth,level="prod",negative=False):
    folder=Path("tmp/witness")
    folder.mkdir(exist_ok=True,parents=True)
    f=folder/f"{tag}_{case}.npz"
    stride=(len(st[0])-1)//(len(truth)-1)
    row,rebuilt=S.witness(f,st,pred,gh,truth,stride,folder/f"{tag}_0.npz" if negative and case==1 else None)
    inf=np.asarray(st[2])
    ok=np.isfinite(inf).all() and (level=="prod" or np.all((inf[:,0]==1)&(inf[:,1]<=P["tols"][level])))
    row.update(repairs=int(inf[:,5].sum()),valid=bool(ok),iters=int(inf[:,3].sum()),gradient=float(inf[:,1].max()))
    return row,rebuilt

@lru_cache(maxsize=64)
def solver(steps,b,scheme="cnab2"):
    return F.make_solver(.2/steps,steps,steps//b,scheme)
@lru_cache(maxsize=24)
def fd(n,steps,b,rtol=1e-8):
    return FD.make_fd_solver(n,.2/steps,steps,steps//b,rtol,4000,True)
def cg(info,rtol=1e-8):
    v,r,p,s=map(np.asarray,info)
    mx=max(float(np.max(r)),float(np.max(s)))
    return dict(visc=int(v.sum()),press=int(p.sum()),max_residual=mx if np.isfinite(mx) else None,
                ok=bool(np.isfinite(r).all() and np.isfinite(s).all() and mx<=rtol))

def truth(par,replay=False):
    N=192 if replay else 256
    u=j.asarray(H.initial(N,par,fam)); geom=F.geometry(N); nu=float(par[-1])
    steps=800 if replay else P["refsteps"]
    hi=solver(steps,20)(u,nu,geom)
    assert hi.dtype==j.float64 and bool(j.isfinite(hi).all())
    if replay:return resample(hi,128),{},None
    lo=solver(steps//2,20)(u,nu,geom)
    check=S.full_score(lo,hi)
    mask=j.max(j.abs(geom[0]),axis=0)>2*j.pi*.8*N/3
    @jax.jit
    def tails(z,mask):
        return jax.lax.map(lambda u:j.linalg.norm(F.fft(u)*mask),z)*N**1.5/j.linalg.norm(z[0])
    tail=np.asarray(tails(hi,mask))
    return hi,dict(half=check["e"],tail=float(tail.max()),tails=tail,check=check),lo

def burn():
    E.burn()
def pack():
    import zipfile
    files=sorted(Path("tmp/witness").glob("*.npz"))
    assert files
    z=None
    for i,path in enumerate(files):
        if z is None or z.fp.tell()+path.stat().st_size>36000000:
            if z:z.close()
            z=zipfile.ZipFile(OUT/f"W_{i}.npz","w",zipfile.ZIP_DEFLATED)
        z.write(path,path.name)
    z.close()
