"""Reuse frozen Galerkin banks. Keep only sufficient statistics, cuts and charge maps."""
import sys, hashlib
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
from signal_check import factors, energy, one_frame, rates

D=Path(__file__).resolve().parent
OUT=Path('output')

def dense_reference(p,kind,N):
    # Same Strang update as physics.solve. Retain density every 16 steps, full f every 256.
    @jax.jit
    def run(a,k):
        dt=p.T/1024
        h=p.vp.frequencies(N)
        w=j.exp(-.5j*dt*k*h[:,None]*p.vp.axes(N)[1])
        half=w[:,None,:,None]*w[None,:,None,:]
        kick=1j*dt*2*j.pi/12*h
        def step(_,g):
            ex,ey=p.field(g,k)
            fx=j.exp(ex[...,None]*kick)
            fy=j.exp(ey[...,None]*kick)
            f=j.fft.ifft2(j.fft.fft2(g)*fx[..., :,None]*fy[...,None,:]).real
            return p.vp.drift(f,half*half)
        def sub(g,_):
            g=jax.lax.fori_loop(0,16,step,g)
            f=p.vp.drift(g,j.conj(half))
            return g,f.sum((2,3))*(12/N)**2
        def block(g,_):
            g,rho=jax.lax.scan(sub,g,None,length=16)
            return g,(p.vp.drift(g,j.conj(half)),rho)
        init=p.initial(kind,N,N,a)
        _,(f,rho)=jax.lax.scan(block,p.vp.drift(init,half),None,length=4)
        return f,rho.reshape(64,N,N)
    return run

def dense_march(steps,tol):
    # cost-split/plasma.make_march, saving additional coefficients
    @jax.jit
    def run(c,k,ops):
        L,J,H=ops
        h=8./steps
        B=h*(k*L+J/k)
        A=j.eye(len(B))-B
        inv=j.linalg.inv(A)
        Q=h*H/k
        def quad(x):return (Q@x)@x
        def step(c,_):
            base=c+B@c+quad(c)
            scale=j.linalg.norm(c)
            def residual(x):return base+quad(x)-A@x
            def update(state):
                x,res,it=state
                y=x+inv@res
                return y,residual(y),it+1
            def more(state):
                x,res,it=state
                return (j.linalg.norm(res)>tol*scale)&(it<60)
            x,res,it=jax.lax.while_loop(more,update,(c,residual(c),0))
            return x,(x,it,j.linalg.norm(res)/scale)
        _,(W,it,err)=jax.lax.scan(step,c,None,length=steps)
        return W[steps//64-1::steps//64],err.max(),it.sum()
    return run

@jax.jit
def diagnostic(f,y,bg):
    return j.linalg.norm(f-y)/j.linalg.norm(y-bg),f.sum((2,3))*(12/f.shape[-1])**2

def setup(tag,c):
    beam=tag=='beam'
    if beam:
        sys.path.insert(0,str(D/'beam'))
        import physics as p, neural as net
        params=p.cases('test')
        files=[D/'beam/weights.npz']
        arms=[('accuracy',0,48,1e-10)]
        n,m=c['ref']
        kind=None
        bg=p.eq(m)
    else:
        import plasma
        p,net=plasma.p,plasma.net
        kind='L' if tag=='landau' else 'T'
        params=p.cases(kind,True)
        files=[plasma.ROOT/'runs'/c['ck']/'weights.npz',plasma.ROOT/'runs'/c['acc']/'output/weights.npz']
        arms=[('timed',0,64,1e-10),('steps',0,2048,1e-10),('tight',0,2048,1e-13),('accuracy',1,2048,1e-13)]
        n=m=c['side']
        bg=p.eq(kind,m)
    assert len(params)==6
    r=c['width']
    banks=[]
    for f,h in zip(files,c['hashes']):
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
        w=dict(np.load(f))
        args=() if beam else (kind,)
        ops,meta=net.operators(w,*args,r,c['rule'],net.select(w,r))
        data=net.decode_data(w,n,m,r) if beam else net.decode_data(w,kind,n,r)
        banks.append((jax.device_put(ops),data,factors(w,tag,n,m,r),meta))
    return beam,p,net,kind,n,m,bg,params,banks,arms

def run(tag,c,res,gate):
    beam,p,net,kind,n,m,bg,params,banks,arms=setup(tag,c)
    res.update(parameters=params,setup=[b[-1] for b in banks],arms=arms)
    b=8 if beam else 4
    q=1 if beam else 4
    if not beam:reference=dense_reference(p,kind,n)
    for arm,index,steps,tol in arms:
        ops,data,_,meta=banks[index]
        if not beam:fn=dense_march(steps,tol)
        for i,(a,k) in enumerate(params):
            start=ops[0][:,0]+a*ops[0][:,1]
            if beam:W,err,it=net.evolve(ops[1:],start,k,steps,tol)
            else:
                W,err,it=fn(start,k,ops[1:])
                orig,_,_=net.evolve(ops,a,k,steps,tol)
                np.testing.assert_allclose(W[15::16],orig,atol=1e-12,rtol=1e-10)
            assert float(err)<=tol
            np.savez(OUT/f'{arm}{i}.npz',W=W,start=start,residual=err,iterations=it)
    for i,(a,k) in enumerate(params):
        print('reference',i,flush=True)
        init=p.initial(n,m,a) if beam else p.initial(kind,n,m,a)
        ref_iter=(piece[0] for piece in p.stream((n,m),a,k,48)) if beam else None
        if not beam:
            truth,rho=reference(a,k)
            ref_iter=iter(truth)
        ridx=m*3//4 if beam else (m//2 if kind=='L' else round(m*(6+1.9)/12))
        def cut(x):return np.asarray(x[:,0,:,ridx])
        def density(x):return np.asarray(x.sum((2,3))*(12/m)**2)
        record=dict(case=i,arms={})
        values={'ref':[cut(init)],'density':[density(init)],'slice_index':ridx}
        stats={}
        for arm,index,steps,tol in arms:
            st=dict(np.load(OUT/f'{arm}{i}.npz'))
            other=(i+1)%(4 if (not beam and i<4) else len(params))
            with np.load(OUT/f'{arm}{other}.npz') as z:
                alt=z['W'][-1::-len(st['W'])//b][::-1].copy()
            W=st['W'][len(st['W'])//b-1::len(st['W'])//b]
            stats[arm]=dict(W=W,alt=alt,blocks=[],scores=[],sample=[],slices=[],density=[])
            if not beam:
                X,V,core=banks[index][2]
                ys=np.stack([np.sum(np.einsum('i,irxy->rxy',w,core)*np.outer(V.sum(0),V.sum(0)),axis=(1,2)) for w in st['W']])
                values[arm+'_dense']=(ys@X.T+np.asarray(bg).sum()).reshape(-1,n,n)*(12/m)**2
        for t,y in enumerate(ref_iter):
            host=np.asarray(y)
            values['ref'].append(cut(y))
            values['density'].append(density(y))
            for arm,index,steps,tol in arms:
                s=stats[arm]
                W=s['W']
                _,data,fact,_=banks[index]
                f=net.decode(data,j.asarray(W[t:t+1] if beam else W[t])).reshape(n,n,m,m)
                err,den=diagnostic(f,y,bg)
                vals=one_frame(*fact,W[t],s['alt'][t],W[t-1],W[t-1 if beam else (t-2)%b],host,np.asarray(f),np.asarray(bg),q)
                s['blocks'].append(vals)
                s['scores'].append(float(err))
                s['sample'].append(float(diagnostic(f[::q,::q,::q,::q],y[::q,::q,::q,::q],bg[::q,::q])[0]))
                s['slices'].append(cut(f))
                s['density'].append(np.asarray(den))
                del f
            del host,y
        if not beam:
            values['ref_dense']=np.asarray(rho)
            np.testing.assert_allclose(values['ref_dense'][15::16],values['density'][1:],atol=1e-10)
        for arm,index,steps,tol in arms:
            s=stats[arm]
            scores=np.array(s['scores'])
            sample=np.array(s['sample'])
            values[arm]=s['slices']
            values[arm+'_rho']=s['density']
            if not beam:np.testing.assert_allclose(values[arm+'_dense'][15::16],s['density'],atol=1e-10)
            values[arm+'_blocks']=s['blocks']
            record['arms'][arm]=dict(scores=scores,sample=sample)
        path=OUT/f'case{i}.npz'
        np.savez_compressed(path,**values)
        with np.load(path) as z:
            for arm,row in record['arms'].items():
                R=rates(z[arm+'_blocks'])
                for jx,key in enumerate(('scores','sample')):
                    idx=slice(1,None,2) if (jx and not beam) else slice(None)
                    e=row[key][idx]
                    rr=R[idx,jx,:]
                    delta=max(np.max(abs(rr[:,0]-e)),np.max(rr[:,1]))
                    row[key+'_gate']=gate(delta,*np.max(abs(rr[:,2:]-e[:,None]),axis=0))
                    if (arm=='accuracy' and not jx) or (arm=='timed' and jx and i<4):
                        target=c['accuracy' if arm=='accuracy' and not beam else 'target'][i]
                        row['historical']=np.max(abs(e-target))
                print(i,arm,row['scores'].max(),row.get('historical'),flush=True)
        res['rows'].append(record)
