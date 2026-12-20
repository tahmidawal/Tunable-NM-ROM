"""Learning and evaluation with oblique spatial modes and full velocity tensors."""
from functools import partial
from math import prod
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.linalg as la
import jax
import jax.numpy as j
import beams
import study as s
import physics as p
import schemes as g
import dimensions as dm
import cold
import real
import long_fit

SIDES=dm.SIDES
RULES=(6,8,10,12,14,16,18,20,24,28,32,40,48)
REF=(6,24,256)
FINE=(8,32)
TRAIN=(6,24,128)
DIMS=(1,2,3)
T=3.
ARMS=('FFT','Delta','FD8','Real')


def seeds(d,more=False):
    offset=100 if more else 0
    return dict(train=2026122100+d,dev=2026122110+d+offset,test=2026122120+d+offset,net=2026122130+d)


def cases(d,group,more=False):
    count=64 if more and group=='dev' else 4
    z=np.random.default_rng(seeds(d,more)[group]).random((16 if group=='train' else count,1+2*d))
    z[:,0]=.48+.04*z[:,0]
    z[:,1:d+1]=(.0008+.0004*z[:,1:d+1])/np.sqrt(d)
    z[:,1+d:]*=2*np.pi
    return z


def waves(d):
    q=np.ones((d,d))
    for i in range(1,d): q[i,i]=-1
    return q


def spatial(d,n):
    angles=np.indices((n,)*d).reshape(d,-1).T@(waves(d).T*(2*np.pi/n))
    return np.c_[np.cos(angles),np.sin(angles)]


def coefs(param):
    k=param[0]
    a,phi=np.split(param[1:],2)
    return k/np.sqrt(len(a)),np.r_[a*np.cos(phi),-a*np.sin(phi)]


@partial(jax.jit,static_argnames=('d','n','m','delta'))
def initial(d,n,m,delta,X,c):
    return ((0. if delta else 1.)+X@c).reshape((n,)*d+(1,)*d)*dm.background(d,m)


@partial(jax.jit,static_argnames=('arm',))
def operators(y,k,dt,arm):
    d=y.ndim//2
    n,m=len(y),y.shape[-1]
    h,l=g.symbols(n,arm=='FD8')
    w=j.exp(-.5j*dt*k*h[:,None]*beams.axes(m)[1])
    P=prod((w[:n//2+1] if i==d-1 else w).reshape((1,)*i+(-1,)+(1,)*(d-1)+(m,)+(1,)*(d-i-1))
           for i in range(d))
    lap=sum(dm.axis(l,i,d) for i in range(d)).at[(0,)*d].set(1.)
    grad=tuple(1j*dm.axis(h,i,d)/(k*lap) for i in range(d))
    kick=2j*j.pi/12*dt*g.symbols(m,arm=='FD8')[0]
    return dm.drift(y,P,d),(P,grad,kick,dt)


def reference(d,x,v,t,param,frames=4):
    k,c=coefs(param)
    f=initial(d,x,v,False,spatial(d,x),c)
    y=dm.solve(d,False,frames,*operators(f,k,T/t,'FFT'),t//frames)
    return f,y


@jax.jit
def project(y,X,F):
    z=y-F
    g=z.reshape(len(y),len(X),-1)
    h=(2/len(X))*j.matmul(X.T,g)
    amp=j.sum(g*g,axis=(1,2))*2/len(X)
    rem=j.sum((g-X@h)**2,axis=(1,2))*2/len(X)
    return h,amp,rem


def tx(a,P,d):
    # Last d axes are velocity axes.
    for _ in range(d): a=np.tensordot(a,P,axes=(-d,0))
    return a


def train(d,quick=False):
    start=perf_counter()
    x,v,t=TRAIN
    fields=[]
    params=cases(d,'train')
    if quick: params=params[:6]
    for z in params:
        f,y=reference(d,x,v,64 if quick else t,z,16)
        h,amp,_=jax.device_get(project(j.concatenate([f[None],y]),spatial(d,x),dm.background(d,v)))
        fields.append(h/np.sqrt(amp)[:,None,None])
        del y,f
    data=np.concatenate(fields).reshape(-1,2*d,*([v]*d))
    end=perf_counter()
    cov=np.zeros((v,v))
    for i in range(d):
        a=np.moveaxis(data,2+i,0).reshape(v,-1)
        cov+=a@a.T
    weights={}
    V=np.asarray(long_fit.fit_axis(cov,12,seeds(d)['net'],'v',weights,epochs=4 if quick else 1000))
    codes=tx(data,V,d).reshape(len(data),-1)
    u,sig,vt=la.svd(codes,full_matrices=False)
    core=vt[:min(48,len(vt))].reshape(-1,2*d,*([12]*d))
    weights.update(core=core,V=V)
    finish=perf_counter()
    meta=dict(data_seconds=end-start,fit_seconds=finish-end,frames=len(data),
              values=len(data)*(x*v)**d,projected=data.size,codes=codes.size,train=params)
    return weights,meta,dict(codes=codes,spectrum=sig,cov=cov)


def basis(bank,d,b,shift=0.):
    Q=cold.cardinal(len(bank['V']),b,shift)[0]@bank['V']
    return tx(bank['core'],Q.T,d).reshape(len(bank['core']),2*d,-1)


def tensors(bank,d,b):
    # All shifted Fourier moments form a unitary change of rows. Compute
    # their inner products by Parseval, with weak derivative on the tests.
    V=basis(bank,d,b,.375)
    v=12*(np.arange(b)+.375)/b-6
    H=np.exp(-v**2/2)/np.sqrt(2*np.pi)
    h=np.fft.fftfreq(b,12/b)
    h[b//2]=0.
    D=np.fft.ifft(2j*np.pi*h*np.fft.fft(H)).real
    coords=np.indices((b,)*d).reshape(d,-1)
    F=np.prod(H[coords],axis=0)
    dot=waves(d)@v[coords]
    deriv=waves(d)@np.stack([D[coords[i]]*np.prod(H[np.delete(coords,i,0)],axis=0) for i in range(d)])
    W=V.reshape(len(V),-1).T
    R=np.concatenate((V[:,d:],-V[:,:d]),axis=1)
    drift=-np.tile(dot,(2,1))*R
    force=np.tile(deriv,(2,1))*R.mean(-1,keepdims=True)*(12**d/d)
    mass=W.T@W
    L=W.T@drift.reshape(len(V),-1).T
    J=W.T@force.reshape(len(V),-1).T
    A=V@F
    return mass,A,L,J


def reduced(parts,w):
    M,A,L,J=parts
    M=M[:w,:w]
    cond=np.sqrt(np.linalg.cond(M))
    if not np.isfinite(cond) or cond>=1e6: return None
    # Symmetric square root via Cholesky is the thin-QR R factor.
    try: R=la.cholesky(M)
    except la.LinAlgError: return None
    return tuple(la.cho_solve((R,False),q) for q in (A[:w],L[:w,:w],J[:w,:w]))


@jax.jit
def encode(A,c):
    return A@c


@jax.jit
def march(z,L,J,k):
    B=(T/256)*(k*L+J/k)
    I=j.eye(len(z))
    U=j.linalg.solve(I-B,I+B)
    def block(c,_):
        nextc=jax.lax.fori_loop(0,32,lambda i,x:U@x,c)
        return nextc,nextc
    return jax.lax.scan(block,z,None,length=4)[1]


def forecast(op,params):
    result=[]
    for param in params:
        k,c=coefs(param)
        result.append(np.asarray(march(encode(op[0],c),*op[1:],k)))
    return np.stack(result)


def sweep(d,bank,params,dev,quick=False,archive=None):
    begin=perf_counter()
    outbasis={n:basis(bank,d,n) for n in dev}
    parts={}
    trials={}
    minimum={}
    for w in range(2,len(bank['core'])+1,2):
        for b in RULES:
            if d*b**d<w: continue
            key=f'w{w}b{b}'
            if b not in parts: parts[b]=tensors(bank,d,b)
            op=reduced(parts[b],w)
            if op is None:
                trials[key]=None
                continue
            C=forecast(op,params)
            if not np.isfinite(C).all():
                trials[key]=None
                continue
            trial={}
            if archive is not None: archive[key]=C
            for n,(h,amp,rem) in dev.items():
                V=outbasis[n][:w]
                pred=(C@V.reshape(w,-1)).reshape(h.shape)
                e=np.sqrt((np.sum((pred-h)**2,axis=(2,3))+rem)/amp)
                trial[n]=e
                if e.max()<=.01: minimum.setdefault(n,(w,b))
            trials[key]=trial
            if all(np.max(a)<=.01 for a in trial.values()):
                bank.update(width=np.array(w),rule=np.array(b),A=op[0],L=op[1],J=op[2])
                return dict(choice=[w,b],minima=minimum,trials=trials,seconds=perf_counter()-begin),C
        print('sweep',d,w,len(trials),minimum,flush=True)
    return dict(choice=None,minima=minimum,trials=trials,seconds=perf_counter()-begin),None


def projections(d,params,sides):
    data={n:[] for n in sides}
    for param in params:
        _,y=reference(d,*REF,param)
        for n in sides:
            f=dm.project(y,*dm.transfer(d,*REF[:2],n,n,'ref'))
            data[n].append(jax.device_get(project(f,spatial(d,n),dm.background(d,n))))
            del f
        del y
    return {n:tuple(map(np.stack,zip(*vals))) for n,vals in data.items()}


def development(r):
    for d in DIMS:
        s.burn()
        more=r['panel']=='morefitL'
        if more:
            bank=dict(np.load(f'bank{d}.npz'))
            meta=dict(train=cases(d,'train'))
        else:
            bank,meta,training=train(d)
        print(d,meta,flush=True)
        params=cases(d,'dev',more)
        if more:
            z=np.vstack([cases(d,'train'),cases(d,'dev'),cases(d,'test'),params])
            assert len(np.unique(z,axis=0))==len(z)
        start=perf_counter()
        dev=projections(d,params,SIDES)
        ref_seconds=perf_counter()-start
        archive={}
        study,C=sweep(d,bank,params,dev,archive=archive)
        np.savez_compressed(p.OUT/f'sweep{d}.npz',**archive)
        print('selected',d,study['choice'],flush=True)
        np.savez_compressed(p.OUT/f'bank{d}.npz',**bank)
        if not more: np.savez_compressed(p.OUT/f'fit{d}.npz',**training)
        for n,(h,amp,rem) in dev.items():
            for j0 in range(0,len(params),4):
                suffix=f'part{j0}' if more else ''
                sl=slice(j0,j0+4)
                np.savez_compressed(p.OUT/f'd{d}n{n}{suffix}.npz',h=h[sl],amp=amp[sl],rem=rem[sl])
        if C is not None: np.savez(p.OUT/f'coef{d}.npz',C=C)
        r['rows'].append(dict(d=d,params=params,meta=meta,ref_seconds=ref_seconds,**study))


def run(r,w):
    if r['panel']=='symL':
        return symmetry(r,w)
    r.update(family='oblique',T=T,frames=4,seeds={d:seeds(d,r['panel'].startswith('more')) for d in DIMS},
             reference=REF,fine=FINE,training=TRAIN,mesh=SIDES,steps=128,
             dimensions=[2*d for d in DIMS],rules=RULES,net=dict(rank=12,updates=1000))
    if r['panel'] in ('obfitL','morefitL'): development(r)
    else: evaluation(r)


def menu(n,sym):
    if sym:
        grids=[(x,v,t) for x,v in [(4,48),(6,48),(10,48),(n,n)] for t in (64,88)]
        linear=[(v,t) for v in (n,48,64) for t in (64,88)]
    else:
        grids=[(x,v,t) for x,v in [(4,12),(4,16),(6,16),(6,24),(8,24),(n,n)]
               for t in (8,16,32)]+[(8,32,32)]
        linear=list(dict.fromkeys((v,t) for _,v,t in grids))
    return ([('Bank',n,n,512 if sym else 128)]+
            [(a,*z) for a in ARMS+ (('Marg',) if sym else ()) for z in grids]+
            [(a,0,v,t) for a in ('Lin2','Lin4') for v,t in linear])


@partial(jax.jit,static_argnames=('d',))
def marginal_output(d,y,P,Q,F,G,h):
    g=dm.project(y,P,Q,F,G)-G
    return jax.lax.map(lambda z:dm.extend(z,h,d),g)


@jax.jit
def decode(C,X,V,core,F):
    d=F.ndim
    def one(c):
        a=j.tensordot(c,core,axes=1)
        for _ in range(d): a=j.tensordot(a,V,axes=(-d,1))
        return (X@a.reshape(2*d,-1)).reshape(F.shape*2)+F
    return jax.lax.map(one,C)


@partial(jax.jit,static_argnames=('d','m','fourth'))
def lin_init(d,m,fourth,c,k,dt,Q):
    v=beams.axes(m)[1]
    H=dm.H(m)
    D=j.fft.ifft(j.fft.fft(H)*(2j*j.pi/12)*beams.frequencies(m)).real
    F=dm.background(d,m)
    dot=sum(Q[:,i,None]*dm.axis(v,i,d).reshape(1,-1) if d==1 else
            Q[:,i].reshape((d,)+(1,)*d)*dm.axis(v,i,d) for i in range(d))
    deriv=sum(Q[:,i].reshape((d,)+(1,)*d)*prod(dm.axis(D if l==i else H,l,d)
                   for l in range(d)) for i in range(d))
    b=1j*dt*deriv.reshape(d,-1)*(12/m)**d/(k*d)
    phase=-1j*dt*k*dot.reshape(d,-1)
    w=1/(2-2**(1/3)) if fourth else 1.
    half=j.exp(.5*w*phase)
    mid=j.exp(.5*(1-w)*phase)
    h=(c[:d]-1j*c[d:])[:,None]*F.ravel()
    return h*half,(half,mid,w*b,(1-2*w)*b)


@partial(jax.jit,static_argnames=('fourth',))
def lin_solve(fourth,z,op,count):
    half,mid,b,c=op
    def kick(y,B): return y+B*j.sum(y,axis=1,keepdims=True)
    def step(_,y):
        y=kick(y,b)
        if fourth: y=kick(kick(y*mid,c)*mid,b)
        return y*half**2
    def block(y,_):
        z=jax.lax.fori_loop(0,count,step,y)
        return z,z*j.conj(half)
    return jax.lax.scan(block,z,None,length=4)[1]


@jax.jit
def linear_output(C,P,X,F):
    d=F.ndim
    def one(c):
        h=j.concatenate([c.real,-c.imag]).reshape((2*d,)+(P.shape[1],)*d)
        if P.shape[1]!=len(P):
            for _ in range(d): h=j.tensordot(h,P,axes=(-d,1))
        return (X@h.reshape(2*d,-1)).reshape(F.shape*2)+F
    return jax.lax.map(one,C)


def query(d,n,spec,param,bank,sym):
    arm,x,v,t=spec
    if sym:
        a,k=param
        if arm=='Bank' or arm.startswith('Lin'):
            return dm.query(d,n,spec,a,k,bank)
    else:
        k,c=coefs(param)
        c=jax.device_put(c)
    delta=arm=='Delta'
    if arm=='Bank':
        w=int(bank['width'])
        A,L,J=jax.device_put(tuple(bank[q] for q in ('A','L','J')))
        data=jax.device_put((spatial(d,n),cold.cardinal(24,n)[0]@bank['V'],
                              bank['core'][:w],dm.background(d,n)))
        init=lambda:encode(A,c)
        advance=lambda z:march(z,L,J,k)
        output=lambda y:decode(y,*data)
    elif arm=='Marg':
        data=dm.transfer(1,x,v,n,n,'ref')
        h=dm.H(n)
        init=lambda:dm.encode(1,x,v,'FFT',a,k,t)
        advance=lambda st:dm.solve(1,False,4,*st,t//4)
        output=lambda y:marginal_output(d,y,*data,h)
    elif arm.startswith('Lin'):
        fourth=arm=='Lin4'
        Q=jax.device_put(waves(d))
        data=jax.device_put((cold.cardinal(v,n)[0],spatial(d,n),dm.background(d,n)))
        init=lambda:lin_init(d,v,fourth,c,k,T/t,Q)
        advance=lambda st:lin_solve(fourth,*st,t//4)
        output=lambda y:linear_output(y,*data)
    else:
        if not sym: X=jax.device_put(spatial(d,x))
        def init():
            if sym and arm!='Real': return dm.encode(d,x,v,arm,a,k,t)
            f=dm.initial(d,x,v,a) if sym else initial(d,x,v,delta,X,c)
            dt=(16. if sym else T)/t
            return real.init(f,k,dt) if arm=='Real' else operators(f,k,dt,arm)
        advance=lambda st:real.solve(4,*st,t//4) if arm=='Real' else dm.solve(d,delta,4,*st,t//4)
        data=dm.transfer(d,x,v,n,n,'Delta' if delta else 'FFT')
        output=lambda y:dm.project(y,*data) if (x,v)!=(n,n) or delta else y
    def invoke():
        start=perf_counter()
        z=jax.block_until_ready(init())
        u=perf_counter()
        y=jax.block_until_ready(advance(z))
        v=perf_counter()
        f=output(y).block_until_ready()
        end=perf_counter()
        return [end-start,u-start,v-u,end-v],f,y if arm in ('Marg','Bank','Lin2','Lin4') else None
    return invoke


def refcheck(d,param,y,archive):
    checks={}
    for tag,x,v,t in [('fine',*FINE,REF[2]),('half',*REF[:2],REF[2]//2)]:
        _,f=reference(d,x,v,t,param)
        u,z=(dm.project(y,*dm.transfer(d,*REF[:2],x,v,'ref')),f) if tag=='fine' else (f,y)
        e,b,_,sm=jax.device_get(dm.evidence(u,z,dm.background(d,v)))
        archive[tag]=b
        checks[tag]=e
        del f,u,z
    return checks


def panel(d,n,i,param,bank,sym,y,ref,r,rng):
    dest=dm.project(y,*dm.transfer(d,*ref[:2],n,n,'ref'))
    sl=(slice(None),)+(slice(None,None,n//4),)*(2*d)
    sample=np.asarray(dest[sl])
    F=np.asarray(dm.background(d,4))
    store=dict(truth=sample)
    if sym:
        store['proj'],store['amp']=jax.device_get(dm.project_wave(dest,dm.background(d,n),dm.H(n)))
    else:
        store['h'],store['amp'],store['rem']=jax.device_get(project(dest,spatial(d,n),dm.background(d,n)))
    result={}
    options=r['menu'][str(n)]
    for index in rng.permutation(len(options)):
        spec=options[index]
        tag='_'.join(map(str,spec))
        invoke=query(d,n,spec,param,bank,sym)
        cell=dm.measure(d,n,invoke,dest,store,tag)
        def norm(x): return np.linalg.norm(x.reshape(len(x),-1),axis=1)
        cell['sample_score']=norm(store[tag+'_sample']-sample)/norm(sample-F)
        print(i,d,n,tag,max(cell['error'][:,0]),np.median(cell['times'],0)[0],flush=True)
        result[tag]=cell
        del invoke
    np.savez_compressed(p.OUT/f'c{i}d{d}n{n}.npz',**store)
    return result


def symmetry(r,w):
    Z,core,spec,data=dm.fit(w)
    ops,meta=dm.assemble(Z,core,*dm.PRIMARY)
    bank=(Z,core,ops)
    np.savez_compressed(p.OUT/'readout.npz',Z=Z,core=core,spectrum=spec,coordinates=data)
    r.update(seeds=dict(train=2026121801,net=20261218,test=2026121975,shuffle=2026122140),
             family='L',T=16.,frames=4,steps=512,width=24,rule=96,settings=meta,
             reference=[6,48,1024],mesh=SIDES,dimensions=[2,4,6],
             menu={str(n):menu(n,True) for n in SIDES})
    r['params']=np.random.default_rng(r['seeds']['test']).uniform(*p.KINDS['L'][1:3],(4,2))
    rng=np.random.default_rng(r['seeds']['shuffle'])
    for i,param in enumerate(r['params']):
        for d in DIMS:
            y=dm.truth(d,*r['reference'],*param)
            entry={n:panel(d,n,i,param,bank,True,y,r['reference'],r,rng) for n in SIDES}
            r['rows'].append(dict(case=i,pairs=d,panels=entry))
            del y


def evaluation(r):
    more=r['panel']=='moretestL'
    r.update(shuffle=2026122141+100*int(more),menu={str(n):menu(n,False) for n in SIDES},settings={})
    rng=np.random.default_rng(r['shuffle'])
    for d in DIMS:
        bank=dict(np.load(f'bank{d}.npz'))
        r['settings'][d]=dict(width=int(bank['width']),rule=int(bank['rule']))
        params=cases(d,'test',more)
        z=np.vstack([cases(d,'train'),cases(d,'dev'),params]+
                    ([cases(d,'dev',True),cases(d,'test')] if more else []))
        assert len(np.unique(z,axis=0))==len(z)
        for i,param in enumerate(params):
            _,y=reference(d,*REF,param)
            archive={}
            checks=refcheck(d,param,y,archive)
            np.savez_compressed(p.OUT/f'ref{i}d{d}.npz',**archive)
            entry={n:panel(d,n,i,param,bank,False,y,REF,r,rng) for n in SIDES}
            r['rows'].append(dict(case=i,pairs=d,param=param,checks=checks,panels=entry))
            del y
