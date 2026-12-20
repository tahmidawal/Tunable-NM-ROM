"""Recompute wide-family scores without JAX."""
import numpy as np


def norm(b):
    a=b.sum(-1)
    return np.sqrt(a[:,0]/a[:,1])


def diagnostic(z,row,d,gate):
    B=z['B']
    E=(z['A']-2*B[:,:2*d].sum(1)-B[:,2*d])/z['A']
    gate.compare(E,row['outside'])
    return E


def pilot(out,r,gate):
    summary={}
    for d in (1,2,3):
        data=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(2)]
        entries=[]
        for i,z in enumerate(data):
            row=r['rows'][2*d+i-2]
            info=dict(outside=diagnostic(z,row,d,gate))
            for name in ('space','half','lin'):
                e=norm(z[name+'b'])
                gate.compare(e,row[name])
                info[name]=max(e)
            gate.compare(z['raw'],data[1-i]['raw'],'swap')
            gate.compare(np.roll(z['raw'],1,axis=0),z['raw'],'shift')
            entries.append(info)
        summary[d]=entries
    return summary


def physical(z):
    p=(len(z)-4)//4
    q=np.eye(p)
    q=np.vstack((q,2*q[0],q[:-1]+q[1:]))
    b=(.6+.8*z[4:4+2*p])*np.where(np.sum(q*q,1)==1,1.,.5)
    k=.085+.05*z[1]
    A=k*(.33+.16*z[0])
    c=b*A*np.exp(2j*np.pi*z[4+2*p:])/np.linalg.norm(b/np.linalg.norm(q,axis=1))
    assert abs(c).sum()<1
    return q,k,c


def feat(z):
    c=physical(z)[2]
    return np.r_[2*z[:4]-1,c.real/.04,c.imag/.04]


def memory(train,params):
    X=np.stack(list(map(feat,train)))
    Y=np.stack(list(map(feat,params)))
    def distance(a,b):return ((a[:,None]-b)**2).sum(2)
    t=distance(X,X)
    U=np.c_[np.ones(len(X)),X]
    A=np.linalg.pinv(U)
    I=np.eye(len(X))
    out=np.c_[np.ones(len(Y)),Y]@A
    L=np.exp(-distance(Y,X)/np.median(t))
    return dict(Affine=out,Kernel=out+L@np.linalg.solve(np.exp(-t/np.median(t))+1.e-8*I,I-U@A),
                Quadratic=(1+Y@X.T/X.shape[1])**2@np.linalg.inv((1+X@X.T/X.shape[1])**2+1.e-8*I))


def field(rho,z):
    p=rho.ndim-1
    n=rho.shape[1]
    g=np.fft.fftfreq(n,d=1/n)
    h=np.indices((n,)*p)
    lap=(g[h]**2).sum(0)
    lap.flat[0]=1
    g[n//2]=0.
    k=physical(z)[1]
    R=np.fft.fftn(rho,axes=tuple(range(1,p+1)),norm='forward')
    return ((abs(R)**2*(g[h]**2).sum(0)/(k*lap)**2).reshape(len(rho),-1)).sum(-1)/2


def extra(y,a):
    def norm(v):return np.linalg.norm(v.reshape(len(v),-1),axis=1).max()
    return [norm(b-c)/norm(c) for b,c in zip(y,a)]


def development(out,r,gate):
    p=r['d']
    n=r['mesh'][0]
    train,dev=[np.random.default_rng(2026122600+p+10*s).random((size,4+4*p)) for s,size in enumerate((24,8))]
    if 'extension' in r:dev=np.concatenate((dev,np.random.default_rng(2026122630+p).random((16,4+4*p))))
    gate.compare(train,r['train'])
    gate.compare(dev,r['params'])
    table=memory(train,dev)
    refs=[dict(np.load(out/f'c{i}.npz')) for i in range(len(dev))]
    peaks={m:[] for m in ['lin','space','half',*table]}
    for i,z in enumerate(refs):
        row=r['rows'][i]
        diagnostic(z,row,p,gate)
        gate.compare(field(z['rho'],dev[i]),z['energy'])
        gate.compare(np.roll(z['view'],1,axis=0),z['view'],'shift')
        gate.compare(refs[i-1]['view'],z['view'],'swap')
        for m in peaks:
            e=norm(z[m+'b'])
            gate.compare(e,row[m])
            if m in table:gate.compare(table[m][i],z[m])
            peaks[m].append(e.max())
    bank=dict(np.load(out/'bank.npz'))
    ids=bank['ids']
    pod=r.get('architecture')=='pod'
    if pod:
        gate.compare(ids.T@ids/len(ids),np.eye(len(ids)))
        U=ids[:,1:]/np.sqrt(len(ids))
        Q=U.T@bank['stats']@U
        gate.compare(Q,np.diag(np.diag(Q)))
        assert max(np.diff(Q.diagonal()))<1e-12
    else:
        scores=bank['stats'].copy()
        for i in range(p):
            scores=np.maximum.accumulate(np.flip(scores,i),axis=i)
            scores=np.flip(scores,i)
        assert np.all(np.diff(scores[tuple(ids.T)])<=0)
        seen=set()
        for a in ids:
            for i in range(p):
                if a[i]:assert tuple(a-np.eye(p,dtype=int)[i]) in seen
            seen.add(tuple(a))
    trials=dict(np.load(out/'trials.npz')) if (out/'trials.npz').exists() else {f.stem[6:]:np.load(f)['a'] for f in out.glob('trial_*.npz')}
    passing={}
    for label,errors in r['trials'].items():
        if errors is None:continue
        method,x,m,b=label.split('_')
        if method=='Tensor' and not pod:assert int(b)==ids[:int(m)].max()+1
        for i,val in enumerate(trials[label]):
            q=val[8*n:-4].reshape(refs[i]['rho'].shape)
            e=val[-4:]
            gate.compare(field(q,dev[i]),e)
            gate.compare(np.r_[norm(val[:8*n].reshape(4,2,n)),extra((q,e),(refs[i]['rho'],refs[i]['energy']))],errors[i])
        if len(errors)==len(dev) and np.max(errors)<=.01:passing[method]=dict(x=int(x),m=int(m),b=int(b))
    for m,z in passing.items():
        assert all(r['choices'][m][k]==v for k,v in z.items())
    f=trials['floor']
    floor=np.sqrt(np.maximum(0,1-f[:,:,1:]/f[:,:,:1])).max((0,1))
    return dict(peaks=peaks,floor=floor,linear=np.median(peaks['lin']),choice=r['choices'],
                space=max(peaks['space']),temporal=max(peaks['half'])/15,
                table={m:max(peaks[m]) for m in table})

