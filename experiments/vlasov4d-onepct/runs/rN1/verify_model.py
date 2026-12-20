"""CPU-only verification of complete model norms, field diagnostics and rates."""
import numpy as np
from scipy.optimize import root, least_squares
from scipy.special import wofz
from audit import axis,interp,space,background,CKPT
from pathlib import Path


def energy(kind,rho,k):
    n=rho.shape[-1]
    h=np.fft.fftfreq(n)*n
    den=np.add.outer(h*h,h*h)
    den[0,0]=1
    h[n//2]=0
    spec=np.fft.fft2(rho,norm='forward')
    q=(12,1) if kind=='N' else (1,0)
    lam=k/13 if kind=='N' else k
    E=.5*np.sum(abs(spec)**2*np.add.outer(h*h,h*h)/(lam*den)**2,axis=(-2,-1))
    return np.stack((2*spec[...,q[0],q[1]].real,E,spec[...,0,0].real),axis=-1)


def factors(kind,w,n):
    if kind=='N':
        x=interp(axis(w,n,'x'),n)
        X=np.einsum('ai,bj,ijr->abr',x,x,w['spatial'],optimize=True).reshape(n*n,-1)
        V=interp(axis(w,n,'v'),n)
    else:
        X=space(n)
        V=interp(axis(w,64),n)
    return X,V


def proof(d,w,kind,n,gate,other):
    X,V=factors(kind,w,n)
    R,U=d['R'],d['U']
    gate.compare(R.T@R/(n*n),X.T@X/(n*n))
    gate.compare(U.T@U/n,V.T@V/n)
    def decode(C):
        core=w['core'][:C.shape[1]]*(1 if kind=='N' else 64)
        m=np.tensordot(C,core,axes=1)
        projected=np.einsum('ax,txij->taij',R,U@m@U.T,optimize=True)
        e=np.hypot(d['orth'],np.linalg.norm((projected-d['proj']).reshape(len(C),-1),axis=1))/d['amp']
        return m,e
    m,e=decode(d['C'])
    gate.compare(e,d['e'][:,0])
    gate.compare(decode(other)[1],e,'swap')
    gate.compare(decode(np.roll(d['C'],1,0))[1],e,'shift')
    l=max(1,n//16)
    b=max(1,n//4)
    sample=X.reshape(n,n,-1)[::b,::b]
    predicted=np.einsum('abx,txij->tabij',sample,V[::l]@m@V[::l].T,optimize=True)
    gate.compare(predicted+background(kind,n)[::l,::l],d['slice'])
    avg=V.mean(0)
    wave=np.einsum('txij,i,j->tx',m,avg,avg,optimize=True)
    density=144*((wave@X.T).reshape(len(m),n,n)+background(kind,n).mean())
    gate.compare(density,d['rho'])


def root_rate(kind,k):
    s,u,guess=(1.,0.,[1.4,-.15]) if kind=='L' else (.65,1.9,[0.,.28])
    def dielectric(z):
        t=((z[0]+1j*z[1])/k-np.array([u,-u]))/(s*np.sqrt(2))
        g=1+np.mean(1+1j*np.sqrt(np.pi)*wofz(t)*t)/(k*s)**2
        return [g.real,g.imag]
    sol=root(dielectric,guess)
    assert np.linalg.norm(sol.fun)<1e-9
    return sol.x[1]


def slope(kind,t,y):
    if kind=='L':
        i=t>=2
        u=t[i]
        f=y[i]/np.max(abs(y))
        def residual(x):
            return np.exp(x[0]*u)*(x[1]*np.cos(x[2]*u)+x[3]*np.sin(x[2]*u))-f
        return least_squares(residual,[-.15,1,1.415,0]).x[0]
    i=t>=10 if kind=='T' else t>0
    return np.polyfit(t[i],np.log(abs(y[i])),1)[0]


def cold_linear(k):
    # Linear initial-value response. Integrate the free-streaming kernel by parts.
    t=np.linspace(0,.3,1025)
    u=t*k/13
    g=np.prod([np.exp(-.5*(.128*q*u)**2)*np.cos(3*q*u) for q in (12,1)],axis=0)
    kernel=t*g
    h=g.copy()
    for i in range(1,len(t)):
        h[i]-=t[1]*(kernel[i:0:-1]@h[:i]-.5*kernel[i])
    return slope('N',t[128::128],h[128::128])


def rates(kind,w,ref,d,k,gate):
    if kind=='N':
        t=np.arange(1,9)*.3/8
        return [slope(kind,t,d[key][:,0]) for key in ('moment','reference')]+[cold_linear(k)]
    C=ref['rate_C']
    gate.compare(C[31::32],d['C'])
    v=axis(w,64).mean(0)
    signal=144*np.sqrt(2)*64*(C@(v@w['core'][:,1]@v))
    rho=ref['rate_rho']
    true=2*np.fft.fft2(rho,norm='forward')[:,1,0].real
    t=np.arange(1,129)/8
    return [slope(kind,t,data) for data in (signal,true)]+[root_rate(kind,k)]


def block_score(d):
    num,den,total=d.sum(-1).T
    assert np.min(num)>=0 and np.min(den)>0 and np.min(total)>0
    return np.sqrt(num[:,None]/np.stack((den,total),1))


def validate(cell,d,k,kind,gate):
    e=block_score(d['blocks'])
    gate.compare(e,cell['error'])
    gate.compare(e,d['e'])
    for a,b in [('rho','moment'),('rr','reference'),('rho0','init')]:
        gate.compare(energy(kind,d[a],k),cell[b])
        gate.compare(d[b],cell[b])
    t=np.array(cell['times'])
    assert t.shape==(3,4) and np.all(t[:,0]>0) and np.all(t[:,1:]>=0)
    gate.compare(t[:,0],t[:,1:].sum(1))
    W=d['reference'][:,1]
    field=max(abs(d['moment'][:,1]-W))/max(max(W),d['init'][1])
    return dict(error=e[:,0].max(),full=e[:,1].max(),energy=field,ms=np.median(t,axis=0)*1000,
                outliers=int(np.sum(t[:,0]>3*np.median(t[:,0]))))


def replay(out,r,gate):
    kind=r['family']
    w=dict(np.load(out.parent/'weights.npz'))
    seed={'L':2026121971,'T':2026121972,'N':2026121973}[kind]
    assert r['mesh']==list(range(32,161,16))
    assert r['params']==np.random.default_rng(seed).uniform(*r['box'],(4,2)).tolist()
    assert r['steps']==(48 if kind=='N' else 512)
    assert r['width']==(16 if kind=='N' else 40)
    assert r['rule']==(192 if kind=='N' else 96)
    assert len(r['rows'])==4
    checks=[]
    rates_all=[]
    sides={}
    for i,row in enumerate(r['rows']):
        a,k=r['params'][i]
        ref=dict(np.load(out/f'ref{i}.npz'))
        for tag in ('fine','half'):
            gate.compare(block_score(ref[tag+'_blocks'])[:,0],row['checks'][tag])
        checks.append([max(row['checks']['fine']),max(row['checks']['half'])/3])
        for n in r['mesh']:
            cell=row['grids'][str(n)]
            d=dict(np.load(out/f'c{i}n{n}.npz'))
            with np.load(out/f'c{(i+1)%4}n{n}.npz') as other:
                proof(d,w,kind,n,gate,other['C'])
            assert cell['info'][0]<=1e-10
            sides.setdefault(n,[]).append(validate(cell,d,k,kind,gate))
            if n==160: rates_all.append(rates(kind,w,ref,d,k,gate))
    worst=np.max(checks,axis=0)
    ok=bool(worst[0]<.0025 and worst[1]<.001)
    for n,items in sides.items():
        metrics=np.array([[x[k] for k in ('error','full','energy')] for x in items])
        sides[n]=dict(cases=items,median=np.median(metrics,axis=0),worst=metrics.max(0),
                      ms=np.median([x['ms'] for x in items],axis=0),
                      misses=int((metrics[:,0]>.01).sum()),outliers=sum(x['outliers'] for x in items))
        print(n,sides[n]['median'],sides[n]['worst'][0])
        ok=ok and sides[n]['misses']==0
    return dict(grids=sides,rates=rates_all,rate_median=np.median(rates_all,axis=0),
                checks=checks,ref_worst=worst,qualified=ok)
