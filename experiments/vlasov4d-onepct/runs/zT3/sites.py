"""S1. Sampled position coupling in a joint-space Galerkin system."""
from functools import partial
import json
from pathlib import Path
from time import perf_counter as now
import numpy as np
import jax
import jax.numpy as j
import three as a
import wider as w
import wide_train as t
import broad_bench as e
import velocity_bank as b
import cold
import study

MESH={1:{16:(24,40),24:(36,48),32:(48,56)},2:{16:(16,32),24:(24,36),32:(32,40)},3:{16:(12,24),24:(16,28)}}
RANK={1:[(12,12),(14,14),(14,16),(16,16),(16,20),(20,20),(20,24),(24,32)],
      2:[(48,64),(64,56),(64,64),(64,80),(80,80),(80,96),(96,112),(112,144)],
      3:[(112,192),(128,192),(128,224),(144,224),(160,256),(192,320)]}
POD={1:(96,256),2:(768,3072)}
METHODS=['Real','FFT','Delta','FFT4','Delta4']
ROM=['Full','Sample','POD']
TARGET=.008

def configure(p,n):
    global X,V,N,P
    P,N=p,n
    X,V=w.REF[p]=MESH[p][n]
    a.N=t.N=e.N=N

def transform(A,x,s):
    if x==s:return A
    W=j.asarray(cold.cardinal(x,s)[0])
    B=A.reshape((x,)*P+(-1,))
    for _ in range(P):B=j.tensordot(B,W,axes=(0,1))
    return B.reshape(A.shape[-1],-1).T

def fit(use_pod):
    study.burn()
    start=now()
    zs=a.training(P,24)
    data=None if P==3 and N==24 else [t.make_data(P,zs[i:i+2]) for i in range(0,len(zs),2)]
    H,W=streamed(zs) if data is None else a.factors(P,data)
    ops=jax.block_until_ready(a.operators(P,H,W))
    full=now()-start
    C=None
    del data
    if use_pod:
        n,R=POD[P]
        zz=a.training(P,n)
        h=j.concatenate([a.compress(t.make_data(P,zz[i:i+4]),H,W) for i in range(0,n,4)])
        C=a.global_basis(h,R).block_until_ready()
        del h
        assert C.shape[0]==R
    cost=dict(full=full,pod=now()-start)
    print('fit',cost,flush=True)
    return ops,C,cost

def model(ops,r,m,s,C=None):
    (H,W,Z,B,U,D,G,L,C),A,Q=a.truncate(ops,r,m,C)
    E=H.T@G
    J=transform(H,X,s)
    K=j.stack([transform(g,X,s) for g in G])
    return ((J,W,Z,B,U,D,K,L,C,E,J.T*((X/s)**P)),A,Q)

def march(z,args,steps,frames):
    H,W,Z,B,U,D,G,L,C,E,T=args
    k,_,_,c=w.params(z)
    eq=w.bg(z,V).ravel()
    init=(c@Z).real[:,None]*(eq@W)
    df=-eq@D
    scale=z.dtype.type((12/V)**P*np.sqrt(len(W)))
    def project(h):return h if C is None else C@h.ravel()
    def rhs(y):
        h=y if C is None else (y@C).reshape(init.shape)
        h0=h[:,0]*(scale/k)
        field=G@h0
        exact=E@h0
        u=0.
        for i in range(P):
            u-=k*((B[i]@h)@U[i].T)
            u+=exact[i,:,None]*df[i]+T@(field[i,:,None]*(H@(h@L[i].T)))
        return project(u)*j.asarray(w.T/(steps*frames),z.dtype)
    def step(_,y):
        l=rhs(y)
        m=rhs(y+.5*l)
        o=rhs(y+.5*m)
        return y+(l+2*m+2*o+rhs(y+o))/6
    def chunk(y,_):
        y=jax.lax.fori_loop(0,steps,step,y)
        return y,y
    return jax.lax.scan(chunk,project(init),None,length=frames)[1]

def decode(z,y,args,spec,mode):
    if spec[0] not in ROM:return e.output(z,y,args,spec,mode)
    C=args[0][8]
    return a.output(z,y,((args[0][0],args[0][1],C),*args[1:]),'Factor',mode)

def query(z,args,num,spec,mode):
    state=mode=='state'
    frames=1 if state else 4
    s=num*4 if state else num
    h=march(z,args[0],s,frames) if spec[0] in ROM else e.state(z,args[0],s,spec,frames)
    if state:return h
    if mode=='both':return decode(z,h,args,spec,'dense'),decode(z,h,args,spec,'common')
    return decode(z,h,args,spec,mode)

@partial(jax.jit,static_argnames=('spec','mode'))
def batch(zs,args,num,spec,mode):
    return jax.vmap(lambda z:query(z,args,num,spec,mode))(zs)

@jax.jit
def sub(h):
    # Deterministic Cartesian probe near the centre in velocity.
    h=h.reshape(len(h),N**P,N**P)
    i=j.asarray([0,N**P//3,N**P//2+1,N**P-1])
    v=sum((N//2)*N**k for k in range(P))
    l=j.asarray([v-2,v-1,v,v+1,v+2])
    return h[:,i[:,None],l]

@jax.jit
def diagnostic(y,z,h):
    u=y.astype(j.float64)-w.bg(z,N)
    blocks=w.blocks(u,h.astype(j.float64))
    return blocks,sub(u)

@jax.jit
def observable(y,true):
    rho,e0=y
    blocks=w.blocks(rho.astype(j.float64),true[0])
    return blocks,e0.astype(j.float64),rho.reshape(4,-1)[:,::max(1,N**P//10)][:,:10]

def err(block):
    sums=block.sum(-1)
    return np.sqrt(sums[:,0]/sums[:,1])

def common(block,E,ref):
    v=block.sum(-1).max(0)
    return np.array([np.sqrt(v[0]/v[1]),np.max(np.abs(E-ref))/np.max(np.abs(ref))])

def refs(r,zs,host=False):
    x,v=map(max,zip((X,V),t.REF[P]))
    r.update(reference=[x,v],fine=[max(x+4,t.FINE[P][0]),max(v+4,t.FINE[P][1])],refsteps=16,quality=[])
    buf=[]
    saved={}
    for i,z in enumerate(zs):
        h=w.solution(z,w.harmonic(P,x),v,16)
        obs=t.measure(h,z,cold.cardinal(x,N)[0])
        truth=w.lift(h,N,N).block_until_ready()
        if i<2:
            u,l=r['fine']
            info={}
            for name,q in [('space',w.lift(w.solution(z,w.harmonic(P,u),l,16),N,N)),('time',w.lift(w.solution(z,w.harmonic(P,x),v,32),N,N))]:
                B=np.asarray(w.blocks(q,truth))
                info[name]=err(B)
                saved[name+str(i)]=B
                del q
            r['quality'].append(info)
            print('ref',i,info,flush=True)
        del h
        if P==3 and N==24:
            q=truth.astype(j.float32)
            if i<2:
                B=np.asarray(w.blocks(q,truth))
                saved['cache'+str(i)]=B
                assert err(B).max()<1e-6
            truth=q
            del q
        saved['sub'+str(i)]=np.asarray(sub(truth))
        saved['rho'+str(i)]=np.asarray(obs[0]).reshape(4,-1)[:,::max(1,N**P//10)][:,:10]
        saved['energy'+str(i)]=np.asarray(obs[1])
        buf.append((np.asarray(truth) if P==3 and N==24 else truth,obs))
        del truth
    np.savez_compressed('output/reference.npz',**saved)
    return buf

def name(spec):return '_'.join(map(str,spec))

def spec_for(kind,r,m,s,bits):return kind,r,m,s,bits

def evaluate(z,args,spec,count,ref):
    z0=z.astype('f' if spec[-1]==32 else 'd')
    h,o=ref
    y,c=batch(z0[None],args,count,spec,'both')
    B,S=jax.device_get(diagnostic(y[0],z,h))
    A,E,R=jax.device_get(observable((c[0][0],c[1][0]),o))
    error=np.r_[err(B),common(A,E,np.asarray(o[1]))]
    return error,np.r_[B.ravel(),A.ravel(),E,S.ravel(),R.ravel()]

def development(r,ops,C,references):
    zs=r['params']
    r.update(screen={},picks=[],sites={},cost_sample={})
    cache={}
    evidence={}
    def test(spec,args,num):
        key=name(spec)+'_'+str(num)
        if key in cache:return cache[key]
        values=[]; raw=[]
        for z,ref in zip(zs,references):
            v,proof=evaluate(z,args,spec,num,ref)
            if not np.isfinite(proof).all() or not np.isfinite(v).all():break
            raw.append(proof)
            values.append(v)
            if np.max(v)>TARGET:break
        good=len(values)==len(zs) and np.max(values)<=TARGET
        cache[key]=bool(good)
        if raw:evidence[key]=np.stack(raw)
        r['screen'][key]=dict(ok=bool(good),count=len(values),peak=float(np.max(values)) if values else None)
        print(key,len(values),r['screen'][key]['peak'],flush=True)
        return good
    def tune(spec,args,hi):
        for bits in (64,32):
            s=(*spec[:-1],bits)
            op=a.cast(args,bits)
            if not test(s,op,hi):continue
            lo=0; k=hi
            while lo+1<k:
                m=(lo+k)//2
                if test(s,op,m):k=m
                else:lo=m
            r['picks'].append([s,k])
    def sample(kind,u,v,C=None):
        for l in range(4,X+1):
            spec=spec_for(kind,u,v,l,64)
            start=now()
            args=jax.block_until_ready(model(ops,u,v,l,C))
            elapsed=now()-start
            if test(spec,args,16):
                r['sites'][kind]=l
                r['cost_sample'][kind]=elapsed
                tune(spec,args,16)
                return
            del args
    for u,v in RANK[P]:
        spec=spec_for('Full',u,v,X,64)
        args=model(ops,u,v,X)
        if test(spec,args,16):
            tune(spec,args,16)
            sample('Sample',u,v)
            break
    if C is not None:
        u,v=ops[1].shape[1],ops[2].shape[1]
        args=model(ops,u,v,X,C)
        if test(spec_for('POD',u,v,X,64),args,16):sample('POD',u,v,C)
    jax.clear_caches()
    if r['attempt'].startswith('yR'):
        np.savez_compressed('output/screen.npz',**evidence)
        print('picks',r['picks'],flush=True)
        return
    for method in METHODS:
        hi=12 if method.endswith('4') else 32
        def grid(x,v):
            spec=(method,x,v,64)
            return spec,jax.device_put(e.bundle(P,spec))
        def good(x,v):return test(*grid(x,v),hi)
        picks=[]
        for x,v in SOURCES[P]:
            if good(x,v):
                picks.append((x,v))
                if len(picks)>=2:break
        for x,v in picks:
            good(x-2,v);good(x,v-4)
        hits=[tuple(map(int,key.split('_')[1:3])) for key,val in cache.items()
              if val and key.startswith(method+'_') and key.endswith('_64_'+str(hi))]
        for x,v in sorted(set(hits),key=lambda q:(q[0]*q[1],q))[:2]:
            tune(*grid(x,v),hi)
        jax.clear_caches()
    np.savez_compressed('output/screen.npz',**evidence)
    print('picks',r['picks'],flush=True)

SOURCES={1:[(10,20),(12,24),(12,28),(16,24),(16,28),(16,32),(20,36),(24,40)],
         2:[(8,20),(10,24),(12,24),(10,28),(12,28),(14,28),(16,28),(16,32),(20,36)],
         3:[(8,20),(8,24),(10,24),(10,28),(12,24),(12,28),(12,32),(14,32),(16,32)]}

def run(r,_):
    p=int(r['panel'][-3]);n=int(r['panel'][-2:])
    configure(p,n)
    global TARGET
    test=r['panel'].startswith('seal')
    repeat=r['attempt'].startswith('yR')
    if repeat:
        assert p==2
        TARGET=.005
    ops,C,cost=fit(p in POD and (test or not repeat))
    if test:
        freeze=json.loads(Path('freeze.json').read_text())[str(100*p+n)]
        seed=2026123302 if repeat else 2026123100+p
        zs=np.random.default_rng(seed).random((24,4+4*p))
        assert len(np.unique(np.vstack([zs,a.dev(p),w.cases(p,2),a.training(p,POD.get(p,(24,))[0])]),axis=0))==len(zs)+28+POD.get(p,(24,))[0]
        if repeat:
            prev=np.random.default_rng(2026123102).random(zs.shape)
            extra=np.random.default_rng(2026123202).random((48,len(zs.T)))
            assert len(np.unique(np.vstack([zs,prev,extra]),axis=0))==96
    else:
        zs=a.dev(p)
        if repeat:zs=np.vstack([zs,np.random.default_rng(2026123202).random((48,len(zs.T)))])
    r.update(params=zs,family='S1',p=p,n=n,mesh=[X,V],cost=cost,T=w.T,
             seeds=[w.seed(p,0),w.seed(p,1),w.seed(p,3),2026122810+p]+([2026123202] if repeat else [])+([seed] if test else []))
    jax.clear_caches()
    buf=refs(r,zs,test)
    print('ready',len(buf),flush=True)
    if test:
        import site_time
        site_time.run(r,ops,C,buf,freeze)
    else:development(r,ops,C,buf)

def streamed(zs):
    """Two passes with the same ordering and normalization as three.factors."""
    r,m=max(a.RANKS[P][0]),max(a.RANKS[P][1])
    @jax.jit
    def cov(h):
        q=a.normalized(h)
        return (q@q.transpose(0,2,1)).sum(0)
    def block(z):
        return w.solution(z,w.harmonic(P,X),V,16).reshape(4,X**P,V**P)
    gram=0.
    for z in zs:
        gram=(gram+cov(block(z))).block_until_ready()
    H=j.linalg.eigh(gram)[1][:,::-1][:,:r]
    Z=j.concatenate([(H.T@a.normalized(block(z))).reshape(-1,V**P).block_until_ready() for z in zs])
    Z=Z-Z.mean(1,keepdims=True)
    if P==3:
        O=j.asarray(np.random.default_rng(2026122810+P).normal(size=(V**P,m+64)))
        for _ in range(3):O=j.linalg.qr(Z.T@(Z@O))[0]
        L=Z@O
        W=O@j.linalg.eigh(L.T@L)[1][:,::-1][:,:m-1]
    else:
        W=j.linalg.eigh(Z.T@Z)[1][:,::-1][:,:m-1]
    W=j.linalg.qr(j.column_stack([j.ones(V**P),W]))[0]
    return H,W.at[:,0].set(1/np.sqrt(V**P))
