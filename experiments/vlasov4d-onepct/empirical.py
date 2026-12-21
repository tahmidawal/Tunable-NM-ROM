"""E1 operator-snapshot NNLS and Q-DEIM, physical position and conditional x-v."""
from time import perf_counter as now
import numpy as np
import scipy.linalg as la
import jax
import jax.numpy as j
import sites as s
import three as a
import wider as w
import wide_train as t
import empirical_grid as g

RANK={
 1:[(14,16),(16,16),(16,20),(20,20),(20,24),(24,32),(24,40)],
 2:[(64,56),(64,64),(64,80),(80,80),(80,96),(96,112),(112,144),(112,160)],
 3:[(112,192),(128,192),(128,224),(144,224),(160,256),(192,320)]}
POS={1:list(range(4,25)),2:sorted(set(range(24,241,24))|set(range(249,257))|{64,128,160,192,224,248}),
     3:[96,192,288,384,512,640,768,896,1024,1152,1280,1408,1536,1664]}
VEL={1:list(range(4,40,2))+[39],2:[32,64,96,128,160,192,256,320,384,512,640,768,896,1023],
     3:[96,192,288,384,512,640,768,1024,1280,1536,1792,2048,2304,2560,3072]}
ROM=('Full','Tensor','EQ','DEIM','JointEQ','JointDEIM','POD','PodEQ')

def active(K,b,ids):
    # Lawson-Hanson on a restricted, normalized Gram system. A small ridge
    # makes each passive solve unique in the presence of near-null columns.
    A=K[np.ix_(ids,ids)]
    A.flat[::len(A)+1]+=1.e-11
    z=b[ids]
    free=np.ones(len(ids),bool)
    x=np.zeros_like(z)
    for _ in range(80):
        x[~free]=0.
        x[free]=la.solve(A[np.ix_(free,free)],z[free],assume_a='pos',check_finite=False)
        if np.any(x<0):
            free[x<0]=False
            continue
        resid=z-A@x
        add=(~free)&(resid>1e-10*np.max(abs(z)))
        if not np.any(add):return x
        free[add]=True
    # Slow fallback only for cycling near the cone boundary.
    from scipy.optimize import nnls
    U=la.cholesky(A)
    return nnls(U,la.solve_triangular(U.T,z,lower=True),maxiter=10*len(z))[0]

def quadrature(gram,menu):
    """Column normalization, positive residual pivots and fully corrective NNLS."""
    d=np.sqrt(np.maximum(0,np.diag(gram)))
    d=np.maximum(d,np.max(d)*1.e-10)
    K=gram/d[:,None]/d[None,:]
    del gram
    b=K@d
    residual=b.copy()
    z=np.empty(0,dtype=int)
    weights=np.empty(0)
    for n in menu:
        # Keep productive pivots and add small blocks to amortize large solves.
        while len(z)<n:
            residual[z]=-np.inf
            if np.max(residual)<1e-12*np.max(b):break
            k=min(n-len(z),max(1,min(32,len(z)//16)))
            add=np.argsort(-residual)[:k]
            add=add[residual[add]>0]
            if not len(add):break
            z=np.r_[z,add]
            weights=active(K,b,z)
            residual=b-K[:,z]@weights
        good=weights>0
        ids=z[good]
        if not len(ids):break
        wgt=weights[good]/d[ids]
        yield n,ids,wgt
        if len(z)<n:break

def qdeim(U,menu):
    from scipy.linalg import qr
    for n in sorted({min(U.shape[1],k) for k in menu}):
        if n==0:continue
        H=U[:,:n]
        I=qr(H.T,pivoting=True,mode='r',check_finite=False)[1][:n]
        yield n,I,None

def projector(X,U,I,W):
    if W is not None:return X[I].T*W
    Q=U[:,:len(I)]
    return la.solve(Q[I].T,Q.T@X,check_finite=False).T

def system(P,F,method,velocity):
    # F is the force covariance for position, a thin factor for velocity.
    if method.endswith('EQ'):
        G=F@F.T if velocity else F
        return None,np.asarray((P@P.T)*G)
    if velocity:
        u,d,_=j.linalg.svd(F,full_matrices=False)
    else:
        d,u=j.linalg.eigh(F)
        d=j.sqrt(j.maximum(d[::-1],0.))
        u=u[:,::-1]
    d=np.asarray(d)
    n=int(np.sum(d>d[0]*(1.e-10 if velocity else 1.e-7)))
    return np.asarray(u[:,:n]),None

def library(p,ops,C):
    X,V=ops[0][:2]
    chunks=[]
    for z in np.array_split(a.training(p,24),12):
        y=t.make_data(p,z)
        chunks.append(a.compress(y,X,V).reshape(8,X.shape[1],V.shape[1]).block_until_ready())
    H=j.concatenate(chunks)
    if C is not None:H=((H.reshape(len(H),-1)@C.T)@C).reshape(H.shape)
    return H.block_until_ready()

def position(A,H):
    X,V,Z,B,U,D,G,L,C=A
    r,m=X.shape[1],V.shape[1]
    h=a.normalized(H[:,:r,:m])
    waves=j.stack([h[:,:,0]@g0.T for g0 in G])
    state=X@h
    y=sum(f[:,:,None]*(state@l.T) for f,l in zip(waves,L))
    norm=j.linalg.norm(y,axis=(1,2))
    y=(y/norm[:,None,None]).transpose(1,0,2).reshape(len(X),-1)
    return (y@y.T).block_until_ready(),(state,waves,norm)

def velocity(A,ops,ids):
    state,waves,norm=ops
    D=A[5]
    R=j.concatenate([state[:,ids]*g0[:,ids,None]/norm[:,None,None] for g0 in waves],axis=2)
    M=R.reshape(-1,R.shape[-1])
    d,u=j.linalg.eigh(M.T@M)
    return (j.concatenate(list(D),axis=1)@(u*j.sqrt(j.maximum(d,0.)))).block_until_ready()

def process(method,X,F,velocity0,menu,record=None):
    U,K=(None,None) if record is not None and 'w' in record else system(X,F,method,velocity0)
    x=np.asarray(X)
    if record is None:
        it=qdeim(U,menu) if U is not None else quadrature(K,menu)
    else:
        it=[(record['budget'],np.array(record['ids']),np.array(record['w']) if 'w' in record else None)]
    for budget,ids,wgt in it:
        t=projector(x,U,ids,wgt)
        rule=dict(budget=budget,ids=ids)
        if wgt is not None:rule.update(w=wgt)
        yield rule,j.asarray(t)

def assemble(ops,r,m,C,rule,T,vel=None):
    (X,V,Z,B,U,D,G,L,C),P,H=a.truncate(ops,r,m,C)
    I=np.array(rule['ids'])
    base=X[I],V,Z,B,U,D,G[:,I],L,C,X.T@G,T
    return ((*base,vel),P,H)

def rebuild(ops,C,H,spec,rule):
    method,r,m,n,bits=spec
    if method not in ('POD','PodEQ'):C=None
    if method in ('Full','Tensor','POD'):return s.model(ops,r,m,n,C)
    A=a.truncate(ops,r,m,C)[0]
    F,d=position(A,H)
    q,T=next(process(method,A[0],F,False,[],rule['x']))
    extra=None
    if 'v' in rule:
        extra=[]
        for a0,rv in enumerate(rule['v']):
            D=velocity(A,d,np.asarray(q['ids'])[a0::2])
            rec,Y=next(process(method,A[1],D,True,[],rv))
            extra.append((A[5][:,rec['ids']],Y))
    return assemble(ops,r,m,C,q,T,extra)

def joint(z,args,steps,frames):
    # Two groups of positions have different velocity stencils.
    X,V,Z,B,U,D,G,L,C,E,T,vel=args
    k,_,_,c=w.params(z)
    eq=w.bg(z,s.V).ravel()
    init=(c@Z).real[:,None]*(eq@V)
    df=-eq@D
    scale=z.dtype.type((12/s.V)**s.P*np.sqrt(len(V)))
    def rhs(h):
        h0=h[:,0]*(scale/k)
        field=G@h0
        exact=E@h0
        u=0.
        for i in range(s.P):
            u-=k*((B[i]@h)@U[i].T)
            u+=exact[i,:,None]*df[i]
        for group,(J,Y) in enumerate(vel):
            q=X[group::2]@h
            force=sum(field[i,group::2,None]*(q@J[i].T) for i in range(s.P))
            u+=T[:,group::2]@(force@Y.T)
        return u*j.asarray(w.T/(steps*frames),z.dtype)
    def step(_,y):
        l=rhs(y);m=rhs(y+.5*l);o=rhs(y+.5*m)
        return y+(l+2*m+2*o+rhs(y+o))/6
    def chunk(y,_):
        y=jax.lax.fori_loop(0,steps,step,y)
        return y,y
    return jax.lax.scan(chunk,init,None,length=frames)[1]

def install():
    # Reuse the existing decode and cost paths with explicit operator arguments.
    s.ROM=list(ROM)
    orig=s.march
    def derivative(z,args,count,frames):
        if len(args)==12 and args[-1] is not None:return joint(z,args,count,frames)
        return orig(z,args[:11],count,frames)
    s.march=derivative

def work(spec,rule,p,C=None):
    method,r,m,n,bits=spec
    count=len(rule['x']['ids']) if 'x' in rule else n**p
    total=count
    multiply=(2*count+p*0)*p*r*m+p*r*m*m
    if 'v' in rule:
        total=sum(len(rule['x']['ids'][k::2])*len(z['ids']) for k,z in enumerate(rule['v']))
        multiply=2*count*r*m+(p+1)*total*m
    return dict(positions=count,points=total,stage=multiply+p*r*m*(r+m)+(0 if C is None else 2*len(C)*r*m))

def floor(ops,refs,r,m):
    P,H=ops[1:]
    Q=j.linalg.qr(P[:,:r])[0];W=j.linalg.qr(H[:,:m])[0]
    data=[]
    for h,_ in refs:
        val=a.compress(h,Q,W)
        data.append(j.stack([j.sum(h*h,axis=tuple(range(1,h.ndim))),j.sum(val*val,axis=1)],1))
    proof=np.asarray(j.stack(data))
    return float(np.sqrt(np.maximum(0,1-proof[:,:,1]/proof[:,:,0])).max()),proof

def ident(spec):
    return s.name(spec[:-1])

def develop(search):
    install()
    r=search.r
    p=s.P
    pod=r['panel'].startswith('epod')
    r.update(trace_menu=POS[p],velocity_menu=VEL[p],attempts={},base_runs=s.POD[p][0] if pod else 24)
    ops,C,cost=s.fit(pod)
    start=now()
    H=library(p,ops,C)
    cost['snapshots']=now()-start
    r['cost']=cost
    size=ops[1].shape[1],ops[2].shape[1]
    ranks=[size] if pod else RANK[p]
    control='POD' if pod else 'Full'
    def tune(spec,args,target,rule,cost):
        info=work(spec,rule,p,C)
        r['rules'][ident(spec)]=dict(rule=rule,fit_seconds=cost,**info)
        for bits in (64,32):
            search.tune((*spec[:-1],bits),a.cast(args,bits),16,target)
    def screen(spec,args,target,rule):
        k=ident(spec)
        ok=search.test(spec,args,16,.8*target)
        r['attempts'][k]=work(spec,rule,p,C)
        return ok

    proofs={}
    for target in g.TARGETS:
        passed=[]
        for u,v in ranks:
            spec=(control,u,v,s.X,64)
            key=ident(spec)
            if not pod and key not in r['floors']:
                r['floors'][key],proofs[key]=floor(ops,search.refs,u,v)
            args=s.model(ops,u,v,s.X,C)
            if search.test(spec,args,16,.8*target,complete=True):
                passed.append((u,v))
                if max(search.memo[g.keys(spec,16)])<=.65*target:break
        if not passed:
            print('no full pass',target,flush=True)
            continue
        u,v=passed[-1] if max(search.memo[g.keys((control,*passed[-1],s.X,64),16)])<=.65*target else passed[0]
        print('fixed support',u,v,target,flush=True)
        spec=(control,u,v,s.X,64)
        begin=now()
        args=jax.block_until_ready(s.model(ops,u,v,s.X,C))
        tune(spec,args,target,{},now()-begin)
        if not pod:
            for l in range(4,s.X+1):
                spec=('Tensor',u,v,l,64)
                begin=now()
                args=jax.block_until_ready(s.model(ops,u,v,l))
                elapsed=now()-begin
                if screen(spec,args,target,{}):
                    tune(spec,args,target,{},elapsed)
                    break
        A=a.truncate(ops,u,v,C)[0]
        for method in (['PodEQ'] if pod else ['EQ','DEIM']):
            jax.clear_caches()
            start=now()
            F,d=position(A,H)
            it=process(method,A[0],F,False,POS[p])
            elapsed=0.
            while True:
                entry=next(it,None)
                if entry is None:break
                q,T=entry
                rule={'x':q}
                spec=(method,u,v,q['budget'],64)
                args=jax.block_until_ready(assemble(ops,u,v,C,q,T))
                elapsed+=now()-start
                if screen(spec,args,target,rule):
                    tune(spec,args,target,rule,elapsed)
                    break
                start=now()
            del it
            if entry is None or pod:continue
            xids=q['ids']
            start=now()
            iters=[process(method,A[1],velocity(A,d,xids[i::2]),True,VEL[p]) for i in range(2)]
            last=[None,None]
            while True:
                new=[next(it,None) for it in iters]
                if new==[None,None]:break
                last=[t if t is not None else l for t,l in zip(new,last)]
                if any(t is None for t in last):break
                vs=[t[0] for t in last]
                rule={'x':q,'v':vs}
                spec=('Joint'+method,u,v,q['budget']*10000+max(t['budget'] for t in vs),64)
                extra=[(A[5][:,rec['ids']],Y) for rec,Y in last]
                args=jax.block_until_ready(assemble(ops,u,v,C,q,T,extra))
                elapsed+=now()-start
                if screen(spec,args,target,rule):
                    tune(spec,args,target,rule,elapsed)
                    break
                start=now()
            del iters
    np.savez_compressed('output/span.npz',**proofs)
