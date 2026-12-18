"""Long-horizon rectangular 2x2v Strang flows. All sizes and schedules explicit."""
from functools import partial
from pathlib import Path
import numpy as np
import vp
import jax
import jax.numpy as j

OUT = Path('output')
T = 16.
KINDS = {'L': ('Landau', [.0008,.48], [.0012,.52], 2026121801),
         'T': ('Two-stream', [.0003,.30], [.0006,.33], 2026121811)}
STEPS = (64,128,256,512,1024,2048)
WIDTHS = (8,16,24,32,40)
RULES = (24,32,40,48,64,80,96)
TOLS = (1e-10,1e-13)


def cases(kind, test):
    _, lo, hi, seed = KINDS[kind]
    return np.random.default_rng(seed+int(test)).uniform(lo,hi,(6 if test else 10,2))


def maxwell(kind, v, xp=j):
    def gaussian(u, s):
        return xp.exp(-.5*(u/s)**2)/(s*np.sqrt(2*np.pi))
    return (gaussian(v,1.) if kind=='L' else .5*(gaussian(v-1.9,.65)+gaussian(v+1.9,.65)))


def eq(kind,n):
    h = maxwell(kind, vp.axes(n)[1])
    return j.outer(h,h)


def initial(kind,n,m,a):
    z = j.cos(vp.axes(n)[0])
    return (1+a*(z[:,None]+z))[:,:,None,None]*eq(kind,m)


def field(g,k):
    n,m = g.shape[0],g.shape[-1]
    rho = g.sum((2,3))*(12/m)**2
    h = vp.frequencies(n)
    l = j.fft.fftfreq(n,d=1/n)**2
    phi = 1j*j.fft.fft2(rho)/(k*(l[:,None]+l).at[0,0].set(1.))
    return j.fft.ifft2(phi*h[:,None]).real,j.fft.ifft2(phi*h).real


@partial(jax.jit,static_argnames=('kind','n','m','fd','frames'))
def solve(kind,n,m,a,k,steps,fd=False,frames=4):
    dt = T/steps
    def symbol(size):
        h = vp.frequencies(size)
        return j.sin(2*j.pi*h/size)*size/(2*j.pi) if fd else h
    w = j.exp(-.5j*dt*k*symbol(n)[:,None]*vp.axes(m)[1])
    half = w[:,None,:,None]*w[None,:,None,:]
    kick = 1j*dt*(2*j.pi/12)*symbol(m)
    def advance(_,g):
        ex,ey = field(g,k)
        px,py = j.exp(ex[...,None]*kick),j.exp(ey[...,None]*kick)
        f = j.fft.ifft2(j.fft.fft2(g)*px[..., :, None]*py[...,None,:]).real
        return vp.drift(f, half*half)
    def block(g,_):
        g = jax.lax.fori_loop(0,steps//frames,advance,g)
        return g, vp.drift(g,j.conj(half))
    g = vp.drift(initial(kind,n,m,a),half)
    return jax.lax.scan(block,g,None,length=frames)[1]


def restrict(x,side=16):
    return x[:,::x.shape[1]//side,::x.shape[1]//side,::x.shape[3]//side,::x.shape[3]//side]


@jax.jit
def norms(x):
    return j.linalg.norm(x.reshape(len(x),-1),axis=1)


@jax.jit
def metrics(y,ref,e):
    d = norms(y-ref)
    return j.stack([d/norms(ref-e),d/norms(ref)],1)


@jax.jit
def tail(f,e):
    z = f-e
    def axis(i):
        coeff = j.moveaxis(j.fft.fft(z,axis=i),i,-1)
        weights = (abs(j.fft.fftfreq(64)*64)>=16)
        spectrum = (abs(coeff)**2).sum((1,2,3))
        return spectrum, j.sqrt((spectrum@weights.astype(float))/spectrum.sum(1))
    return jax.tree.map(lambda a,b:j.stack((a,b)),axis(1),axis(2))


@jax.jit
def statistics(f,k,e):
    ex,ey = jax.vmap(field,(0,None))(f,k)
    return j.stack([144*f.mean((1,2,3,4)), norms(f-e), .5*(ex**2+ey**2).mean((1,2))],axis=1)


def reference(kind,a,k,row,d):
    f = solve(kind,64,64,a,k,1024)
    e = eq(kind,64)
    stats = statistics(j.concatenate((initial(kind,64,64,a)[None],f)),k,e)
    spec,t = tail(f,e)
    row.update(stats=np.asarray(stats), tail=np.asarray(t), scores={})
    d.update(spectra=np.asarray(spec), ref=np.asarray(restrict(f)))
    half = solve(kind,64,64,a,k,512)
    fine = solve(kind,32,128,a,k,1024)[:,:,:,::2,::2]
    for tag,x,y in [('velocity',fine,f[:,::2,::2]), ('time',half,f)]:
        row['scores'][tag] = np.asarray(metrics(x,y,e))
        # Separate differences and denominators, spatial blocks retained for checking.
        d[tag+'_blocks'] = np.asarray(j.stack([((x-y)**2).sum((2,3,4)),
                     ((y-e)**2).sum((2,3,4)),(y*y).sum((2,3,4))]))
    d['base'] = np.asarray(restrict(half))
    e16 = eq(kind,16)
    for name in ('fft','fd'):
        for n in [16,32,48]:
            label = f'{name}N{n}'
            d[label] = np.asarray(restrict(solve(kind,n,n,a,k,512,name=='fd')))
            row['scores'][label] = np.asarray(metrics(d[label],d['base'],e16))
        for s in (32,64,128,256,512,1024):
            d[f'{name}S{s}'] = (d[f'{name}N32'] if s==512 else
                   np.asarray(restrict(solve(kind,32,32,a,k,s,name=='fd'))))
        for s in (32,64,128,256,512):
            label = f'{name}S{s}'
            ref = d[f'{name}S1024']
            row['scores'][label] = np.asarray(metrics(d[label],ref,e16))
            row['scores']['half'+label] = np.asarray(norms(j.asarray(d[label])-d[f'{name}S{s*2}'])/norms(ref-e16))


def run(r):
    panel, kind = r['panel'][:-1],r['panel'][-1]
    name,lo,hi,seed = KINDS[kind]
    r.update(T=T,kind=kind,family=name,lo=lo,hi=hi,train=cases(kind,False),test=cases(kind,True),
             seeds=dict(train=seed,test=seed+1,network=20261218),steps=STEPS,widths=WIDTHS,
             reference=[64,1024],rules=RULES,tolerances=TOLS,rows=[])
    if panel != 'ref':
        import measure
        return measure.run(r,panel,kind)
    r.update(width=None,spatial=[16,32,48],temporal=[32,64,128,256,512],velocity_check=[32,128])
    for i,(a,k) in enumerate(r['test']):
        row,d = dict(case=i),dict(params=[a,k])
        reference(kind,a,k,row,d)
        np.savez_compressed(OUT/f'case{i}.npz',**d)
        r['rows'].append(row)
        print('reference case',i,row['scores']['velocity'][:,0],row['stats'][-1]/row['stats'][0],flush=True)


if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    for kind in KINDS:
        f=solve(kind,8,16,.001,.5,32)
        assert float(j.max(abs(f.mean((1,2,3,4))/f[0].mean()-1)))<1e-12
    g = solve('L',16,16,.001,.5,80)
    # The pilot's entire horizon is the first fifth of the new one.
    h = solve('L',16,16,.001,.5,80,frames=5)
    np.testing.assert_allclose(h[0],vp.solve(16,.001,.5,16)[-1],atol=1e-13)
    print('rectangular flow and pilot agreement passed')
