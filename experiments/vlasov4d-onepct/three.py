"""Three Galerkin models, with the same reference, services and normalization as W5."""
from functools import partial
from time import perf_counter as now
import numpy as np
import jax
import jax.numpy as j
import cold
import wider as w
import wide_train as t
import pod_velocity as pod
import velocity_bank as b
from physics import OUT
import study

N=16
# joint position and velocity ranks, with an explicit constant velocity mode
RANKS={1:([8,10,12,14,16,20,24],[10,12,14,16,20,24,32,40]),
       2:([24,32,40,48,64,80,96,112],[32,48,64,80,96,128,160]),
       3:([48,64,80,96,112,128,160,192],[80,96,128,160,192,256,320])}
GRID=(24,96,384)
LEVEL=(16,32,64,96,128,160,192,256,384,512,768,1024,1280,1536)
CHOICE={1:(16,16,24),2:(12,12,20),3:(10,12,20)}


def dev(p):
    return np.concatenate([w.cases(p,1),np.random.default_rng(w.seed(p,3)).random((16,4+4*p))])


def training(p,n=max(GRID)):
    return np.random.default_rng(w.seed(p,0)).random((n,4+4*p))


def transfer(U,n,p):
    z=U.reshape((n,)*p+(-1,))
    for _ in range(p):z=j.tensordot(z,j.asarray(cold.cardinal(n,N)[0]),axes=(0,1))
    return z.reshape(len(U.T),-1).T


def axis(A,u,n,p,i):
    z=u.reshape((n,)*p+(-1,))
    return j.moveaxis(j.tensordot(j.asarray(A),z,axes=(1,i)),0,i).reshape(u.shape)


def operators(p,X,V):
    x,v=w.REF[p]
    Xo,Vo=transfer(X,x,p),transfer(V,v,p)
    Z=w.harmonic(p,x)@X
    k=w.grad(p,x,j.array(1.))
    B=[]; U=[]; D=[]; G=[]
    for i in range(p):
        B.append(X.T@axis(cold.cardinal(x,x)[1],X,x,p,i))
        U.append(V.T@axis(np.diag(np.arange(v)*12/v-6),V,v,p,i))
        D.append(axis(cold.cardinal(v,v,length=12.)[1],V,v,p,i))
        def field(a):
            return j.fft.ifftn(k[i]*j.fft.fftn(a.reshape((x,)*p))).real.ravel()
        G.append(jax.vmap(field,in_axes=1,out_axes=1)(X))
    D=j.stack(D)
    return ((X,V,Z,j.stack(B),j.stack(U),D,j.stack(G),V.T@D),Xo,Vo)


def truncate(ops,r,m,C=None):
    (X,V,Z,B,U,D,G,L),P,H=ops
    return ((X[:,:r],V[:,:m],Z[:,:r],B[:,:r,:r],U[:,:m,:m],D[:,:,:m],G[:,:,:r],L[:,:m,:m],C),P[:,:r],H[:,:m])


def compact(z,a,steps,frames):
    X,V,Z,B,U,D,G,L,C=a
    p=len(U)
    v=w.REF[p][1]
    k,_,_,c=w.params(z)
    eq=w.bg(z,v).ravel()
    f=eq@V
    # derivative of the actual equilibrium, integrated by parts
    df=-eq@D
    init=(c@Z).real[:,None]*f
    scale=z.dtype.type((12/v)**p*np.sqrt(len(V)))
    def project(h):return h if C is None else C@h.ravel()
    def rhs(y):
        h=y if C is None else (y@C).reshape(init.shape)
        field=G@(h[:,0]*(scale/k))
        out=0.
        for i in range(p):
            out-=k*((B[i]@h)@U[i].T)
            force=X@(h@L[i].T)+df[i]
            out+=X.T@(field[i,:,None]*force)
        return project(out)*j.asarray(w.T/(steps*frames),z.dtype)
    def step(_,y):
        u=rhs(y)
        v=rhs(y+.5*u)
        g=rhs(y+.5*v)
        return y+(u+2*v+2*g+rhs(y+g))/6
    def advance(y,_):
        y=jax.lax.fori_loop(0,steps,step,y)
        return y,y
    return jax.lax.scan(advance,project(init),None,length=frames)[1]


def state(z,args,steps,frames,kind):
    if kind=='Product':
        return pod.evolve(z,args[0],frames,interval=steps)
    return compact(z,args[0],steps,frames)


def core(h,args):
    a,P,H=args
    return h if a[-1] is None else (h@a[-1]).reshape(len(h),P.shape[1],H.shape[1])


def output(z,h,args,kind,service):
    a,P,H=args
    k=w.params(z)[0]
    p=(len(z)-4)//4
    if kind=='Product':
        if service=='common':return pod.common(h,k,P)
        return pod.dense(h,P,H)+w.bg(z,N)
    h=core(h,args)
    if service=='common':
        rho=((h[:,:,0]@P.T)*(12/w.REF[p][1])**p*np.sqrt(len(a[1])).item()).reshape((4,)+(N,)*p)
        return b.common(rho,k,j.eye(N,dtype=z.dtype),p)
    return ((P@h)@H.T).reshape((len(h),)+(N,)*(2*p))+w.bg(z,N)


def cast(args,bits):
    f=j.float32 if bits==32 else j.float64
    g=j.complex64 if bits==32 else j.complex128
    return jax.tree.map(lambda a:j.asarray(a,g if j.iscomplexobj(a) else f),args)


def product(p,Q):
    x,m,count=CHOICE[p]
    return pod.factors(p,Q,x,m,'Tensor',count),cold.cardinal(x,N)[0],pod.decoder(Q,N,m)


@jax.jit
def normalized(y):
    return y/j.linalg.norm(y,axis=(-2,-1),keepdims=True)


def factors(p,y):
    r,m=max(RANKS[p][0]),max(RANKS[p][1])
    x,v=w.REF[p]
    blocks=y if isinstance(y,list) else [y]
    u=[a.reshape(-1,x**p,v**p) for group in blocks for a in group]
    def cov(a):
        a=normalized(a)
        return (a@a.transpose(0,2,1)).sum(0)
    A=jax.jit(cov)
    gram=sum(A(block) for block in u)
    X=j.linalg.eigh(gram)[1][:,::-1][:,:r]
    # Joint velocity POD from spatial scores. The constant is always retained.
    Z=j.concatenate([(X.T@normalized(a)).reshape(-1,v**p) for a in u])
    Z=Z-Z.mean(1,keepdims=True)
    if p==3:
        O=j.asarray(np.random.default_rng(2026122810+p).normal(size=(len(Z.T),m+64)))
        for _ in range(3):
            O=j.linalg.qr(Z.T@(Z@O))[0]
        L=Z@O
        V=O@j.linalg.eigh(L.T@L)[1][:,::-1][:,:m-1]
    else:
        V=j.linalg.eigh(Z.T@Z)[1][:,::-1][:,:m-1]
    # Orthogonalize against the prescribed constant, retaining nested spans.
    V=j.linalg.qr(j.column_stack([j.ones(v**p),V]))[0]
    V=V.at[:,0].set(1/np.sqrt(v**p))
    return X,V


def global_basis(data,limit):
    gram=data@data.T
    e,Q=j.linalg.eigh(gram)
    m=min(limit,int((e>e[-1]*1.e-14).sum()))
    C=(Q[:,-m:].T@data)/j.sqrt(e[-m:,None])
    return j.linalg.qr(C[::-1].T)[0].T


@jax.jit
def compress(y,X,V):
    return (X.T@y.reshape((-1,len(X),len(V)))@V).reshape(-1,X.shape[1]*V.shape[1])


def floor_info(refs,P,H):
    # Thin QR maps the target grid to an orthonormal coordinate system.
    A,R=j.linalg.qr(P)
    B,S=j.linalg.qr(H)
    c=j.stack([compress(h,A,B) for h,_ in refs])
    den=j.stack([j.sum(h*h,axis=tuple(range(1,h.ndim))) for h,_ in refs])
    return A,B,R,S,c,den


def projection(G,T,norm):
    g=np.asarray(G)
    e,Q=np.linalg.eigh(g)
    use=e>e[-1]*1e-13
    a=np.asarray(T)@Q[:,use]/np.sqrt(e[use])
    z=np.stack([np.asarray(norm),(a*a).sum(-1)],-1)
    return z


def floor(z):
    return float(np.max(np.sqrt(np.maximum(0,1-z[...,1]/z[...,0]))))


def exact_span(y,refs,p):
    x,v=w.REF[p]
    P=j.asarray(cold.cardinal(x,N)[0])
    H=j.asarray(cold.cardinal(v,N)[0])
    blocks=y if isinstance(y,list) else [y]
    M=[j.concatenate([w.dm.project(a,P,H,0.,0.).reshape(4,-1) for a in block]) for block in blocks]
    G=j.block([[u@v.T for v in M] for u in M])
    T=j.stack([j.concatenate([h.reshape(4,-1)@v.T for v in M],1) for h,_ in refs])
    return G,T


@partial(jax.jit,static_argnames=('kind',))
def simulate(z,args,s,kind):
    h=state(z,args,s,4,kind)
    return output(z,h,args,kind,'dense'),output(z,h,args,kind,'common')


@jax.jit
def score(y,a,z,ref,obs):
    err=w.blocks(y.astype(j.float64)-w.bg(z,N),ref)
    rho,E=a
    blocks=w.blocks(rho.astype(j.float64),obs[0])
    return j.concatenate([err.ravel(),blocks.ravel(),E.astype(j.float64)])


def values(samples,energy):
    z=samples[:,:-4].reshape(-1,2,4,2,N).sum(-1)
    e=np.sqrt(z[:,0,:,0]/z[:,0,:,1])
    h=np.sqrt(z[:,1,:,0].max(1)/z[:,1,:,1].max(1))
    a=abs(samples[:,-4:]-energy[:len(samples)]).max(1)/np.abs(energy[:len(samples)]).max(1)
    return np.column_stack([e,h,a])


def search(r,refs,key,args,kind,bits,full=False):
    z=r['params']
    args=cast(args,bits)
    energy=np.stack([np.asarray(g[1]) for _,g in refs])
    tries={}
    def test(s):
        if s in tries:return tries[s]['pass']
        a=[]
        for i,(ref,obs) in enumerate(refs):
            y,g=simulate(z[i].astype('f' if bits==32 else 'd'),args,s,kind)
            assert y.dtype==g[0].dtype==(j.float32 if bits==32 else j.float64)
            b0=np.asarray(score(y,g,z[i],ref,obs))
            if not np.isfinite(b0).all():break
            a.append(b0)
            if not full or s!=16:
                if values(b0[None],energy[i:i+1]).max()>.01:break
        rows=values(np.stack(a),energy) if a else []
        ok=len(a)==len(z) and np.max(rows)<=.01
        tag=f'{key}_{bits}_{s}'
        if a: np.savez_compressed(OUT/(tag+'.npz'),blocks=np.stack(a))
        tries[s]={'pass':bool(ok),'errors':rows}
        print(tag,len(a),float(np.max(rows)) if a else 'unstable',flush=True)
        return ok
    upper=16
    best=None
    if test(upper):
        lo=0
        while upper-lo>1:
            mid=(upper+lo)//2
            if test(mid):upper=mid
            else:lo=mid
        best=upper
    r['trials'][key+'_'+str(bits)]=dict(steps=best,attempts=tries)
    return best


def run(r,_):
    p=int(r['panel'][-1])
    extra=r['panel'] in ('trioL42','trioL43')
    grid=GRID+(768,1536) if extra else GRID
    levels=LEVEL+(2048,2560,3072,4096,5120,6144) if extra else LEVEL
    train=training(p,max(grid))
    params=dev(p)
    x,v=w.REF[p]
    r.update(family='wide',d=p,params=params,train=train,width=RANKS[p],mesh=[N],reference=t.REF[p],
             train_mesh=[x,v],steps='per interval',T=w.T,seeds=[w.seed(p,q) for q in (0,1,3)]+[2026122810+p],
             trials={},basis={},timing={},choices={},rows=[])
    refs=[]
    for i,z in enumerate(params):
        save={}
        ref,obs,row=t.reference(p,z,save)
        refs.append((ref,obs))
        r['rows'].append(row)
        np.savez_compressed(OUT/f'c{i}.npz',**save)
        print('reference',i,flush=True)
    jax.clear_caches()
    study.burn()
    start=now()
    y=[t.make_data(p,train[i:i+4]) for i in range(0,24,4)]
    end=now()
    Q,_=pod.learn([a for block in y for a in block])
    product_ops=jax.block_until_ready(cast(product(p,Q),64))
    r['timing']['Product']=now()-start
    for bits in (64,32):
        s=search(r,refs,'Product',product_ops,'Product',bits,True)
        assert s
        r['choices'][f'Product_{bits}']=s
        tune(r,refs,'Product','Product',product_ops,bits)
    jax.clear_caches()
    begin=now()
    X,V=jax.block_until_ready(factors(p,y))
    ops=jax.block_until_ready(operators(p,X,V))
    data=j.concatenate([compress(block,X,V) for block in y]).block_until_ready()
    r['timing']['Factor']=end-start+now()-begin
    r['timing']['train24']=end-start
    np.savez_compressed(OUT/'learned.npz',X=np.asarray(X),V=np.asarray(V),Q=Q)
    P,H=ops[1:]
    A,B,R,S,c,den=floor_info(refs,P,H)
    G,T=exact_span(y,refs,p)
    full=projection(G,T,den)
    r['span']=floor(full)
    np.savez_compressed(OUT/'projection.npz',G=np.asarray(G),T=np.asarray(T),norm=np.asarray(den),span=full)
    print('global-uncompressed',r['span'],flush=True)
    del G,T,y
    profile=np.asarray((c.reshape(len(params),4,A.shape[1],B.shape[1])**2).cumsum(-1).cumsum(-2))
    floors={}
    best=None
    for size,a,b0 in sorted((a*b0,a,b0) for a in RANKS[p][0] for b0 in RANKS[p][1]):
        name=f'Factor_{a}_{b0}'
        info=np.stack([np.asarray(den),profile[:,:,min(a,len(A))-1,min(b0,len(B))-1]],-1)
        floors[name]=info
        f=floor(info)
        r['basis'][name]=f
        if best or f>.01:continue
        args=truncate(ops,a,b0)
        if search(r,refs,name,args,'Factor',64,True):
            best=(a,b0)
            search(r,refs,name,args,'Factor',32,True)
            r['choices']['Factor']=name
            for bits in (64,32):tune(r,refs,name,'Factor',args,bits)
    print('factor',best,flush=True)
    jax.clear_caches()
    total=r['timing']['Factor']
    previous=24
    for n in grid:
        begin=now()
        for k in range(previous,n,4):
            data=j.concatenate([data,compress(t.make_data(p,train[k:k+4]),X,V)])
            if k%24==0:print('training',k,flush=True)
        previous=n
        data.block_until_ready()
        total+=now()-begin
        begin=now()
        C=global_basis(data,min(4*n,max(levels))).block_until_ready()
        r['timing'][f'Global_{n}']=total+now()-begin
        R0=j.matmul(R,C.reshape(-1,R.shape[1],S.shape[1]))@S.T
        L=R0.reshape(len(C),-1)
        gram=L@L.T
        cross=c@L.T
        for rank in sorted({k for k in levels if k<=len(C)}|{len(C)}):
            name=f'Global_{n}_{rank}'
            info=projection(gram[:rank,:rank],cross[:,:,:rank],den)
            floors[name]=info
            r['basis'][name]=floor(info)
            print('global',name,r['basis'][name],flush=True)
            args=truncate(ops,X.shape[1],V.shape[1],C[:rank])
            if search(r,refs,name,args,'Global',64,True) and f'Global_{n}' not in r['choices']:
                r['choices'][f'Global_{n}']=name
                search(r,refs,name,args,'Global',32,True)
                for bits in (64,32):tune(r,refs,name,'Global',args,bits)
        jax.clear_caches()
    np.savez_compressed(OUT/'floors.npz',**floors)
    print('choices',r['choices'],flush=True)


@partial(jax.jit,static_argnames=('kind',))
def last(z,args,total,kind):
    h=state(z,args,total,1,kind)
    return output(z,h,args,kind,'dense')


def tune(r,refs,name,kind,args,bits,modes=('state','common','dense')):
    """Per-service integer thresholds for a frozen representation."""
    a=cast(args,bits)
    energies=np.stack([np.asarray(q[1]) for _,q in refs])
    label=name+'_'+str(bits)
    for mode in modes:
        key=label+'_'+mode
        trials={}
        def test(s):
            samples=[]
            for i,z in enumerate(r['params']):
                u=z.astype('d' if bits==64 else 'f')
                h,o=refs[i]
                if mode=='state':
                    y=last(u,a,s,kind)
                    block=np.asarray(w.blocks(y.astype(j.float64)-w.bg(z,N),h[-1:])).ravel()
                    norm=block.reshape(2,N).sum(1)
                    q=np.sqrt(norm[:1]/norm[1])
                else:
                    y,obs=simulate(u,a,s,kind)
                    block=np.asarray(score(y,obs,z,h,o))
                    e=values(block[None],energies[i:i+1])[0]
                    q=e[:4] if mode=='dense' else e[4:]
                if not np.isfinite(block).all() or not np.isfinite(q).all():break
                samples.append((block,q))
                if max(q)>.01:break
            scores=[b for _,b in samples]
            if scores:np.savez_compressed(OUT/(key+'_'+str(s)+'.npz'),blocks=np.stack([a for a,_ in samples]))
            trials[s]=scores
            return len(scores)==len(refs) and np.max(scores)<=.01
        lo,hi=0,64 if mode=='state' else 16
        if test(hi):
            while hi-lo>1:
                mid=(hi+lo)//2
                if test(mid):hi=mid
                else:lo=mid
        else:hi=None
        r.setdefault('tuning',{})[key]=dict(steps=hi,attempts=trials)
        print('tune',key,hi,flush=True)
