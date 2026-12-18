"""V2-A3. Nonlinear perturbation evolution and real-spectrum prolongation."""
from functools import partial
import time
import jax
import jax.numpy as j
import numpy as np
import physics as p


def menu(original):
    cells = [('delta',x,v,s) for method,x,v,s in original if method=='real']
    extra = [(80,m) for m in [80,88,96,100,104,108,112,116,124]]
    extra += [(x,m) for x in (72,76,78,84,96) for m in (112,120)]
    extra += [(x,128) for x in (76,78,84)]
    return list(dict.fromkeys(cells+[('delta',x,v,8) for x,v in extra]))


def mixture(z):
    # Periodic continuation of the analytic two-peak density.
    z = z-12*j.floor((z+6)/12)
    return sum(j.exp(-.5*((z-c)/p.SIGMA)**2) for c in (-3.,3.))/(2*p.SIGMA*j.sqrt(2*j.pi))


@partial(jax.jit,static_argnames=('n','m'))
def encode(n,m,a,k,steps,F):
    dt = p.T/steps
    v = p.axes(m)[1]
    w = j.exp(-.5j*dt*k/p.K0*p.frequencies(n)[:,None]*v)
    phase = w[:,None,:,None]*w[None,:n//2+1,None,:]
    g = (a*p.wave(n))[:,:,None,None]*F
    return p.drift(g,phase),(phase,k,dt,F)


def kick(g,op):
    _,k,dt,F = op
    ex,ey = p.field(g,k)
    m = g.shape[-1]
    v = p.axes(m)[1]
    ux,uy = dt*ex[...,None],dt*ey[...,None]
    h = 2j*j.pi/12*p.frequencies(m)
    px,py = j.exp(ux*h),j.exp(uy*h[:m//2+1])
    adv = j.fft.irfft2(j.fft.rfft2(g)*px[..., :,None]*py[...,None,:])
    hx,hy = mixture(v+ux),mixture(v+uy)
    return adv + (hx[..., :,None]*hy[...,None,:]-F)


@partial(jax.jit,static_argnames=('frames',))
def solve(g,op,count,frames):
    half = op[0]
    phase = half*half

    def step(_,f):
        return p.drift(kick(f,op),phase)

    def block(f,_):
        f = jax.lax.fori_loop(0,count-1,step,f)
        # The end drift and next initial drift share a forward FFT.
        q = j.fft.rfft2(kick(f,op),axes=(0,1))*half
        return j.fft.irfft2(q*half,axes=(0,1)),q
    return jax.lax.scan(block,g,None,length=frames)


def padded_inverse(q,dst):
    """Input starts with a 2-D Hermitian half-spectrum, both source sides even."""
    n,h = q.shape[:2]
    b = n//2
    assert n%2==dst%2==0 and h==b+1 and n<=dst
    if n!=dst:
        # The negative y partner is implicit in irfft2. Both signs of x are explicit.
        q = q*j.where(j.arange(h)==b,.5,1.)[:,None,None]
        ny = q[b:b+1]*.5
        zeros = j.zeros((dst-n-1,)+q.shape[1:],q.dtype)
        q = j.concatenate((q[:b],ny,zeros,ny,q[b+1:]),axis=0)*(dst/n)**2
    return j.fft.irfft2(q,s=(dst,dst),axes=(0,1))


def unpack(q,n,m):
    g = padded_inverse(q,n)
    if g.shape[-1]!=m:
        freq = j.fft.rfft2(g).transpose(2,3,0,1)
        g = padded_inverse(freq,m).transpose(2,3,0,1)
    return g


@partial(jax.jit,static_argnames=('dest',))
def decode(q,dest,F):
    return jax.lax.map(lambda frame: unpack(frame,*dest)+F,q)


def query(spec,dest,frames,a,k):
    _,n,m,s = spec
    assert s%frames==0
    F,G = jax.block_until_ready((p.eq(m),p.eq(dest[1])))

    def invoke():
        t0 = time.perf_counter()
        g,op = jax.block_until_ready(encode(n,m,a,k,s,F))
        t1 = time.perf_counter()
        _,q = jax.block_until_ready(solve(g,op,s//frames,frames))
        t2 = time.perf_counter()
        y = decode(q,dest,G).block_until_ready()
        t3 = time.perf_counter()
        return [t3-t0,t1-t0,t2-t1,t3-t2],y,None,None
    return invoke


def frames(grid,dest,a,k):
    g,op = encode(*grid,a,k,p.FRAMES,p.eq(grid[1]))
    F = p.eq(dest[1])
    for _ in range(p.FRAMES):
        g,q = solve(g,op,1,1)
        yield q,decode(q,dest,F)[0]


def validate(r):
    r.update(width=None,validation_grid=p.FINE,interpolation_grid=(80,112),
             validation_steps=p.FRAMES,rows=[])
    for i,(a,k) in enumerate(p.cases('pilot')):
        row = dict(case=i,params=[a,k])
        orig = p.initial(*p.FINE,a)
        stats = [jax.device_get(p.diagnostics(orig,k))]
        del orig
        full = []
        for piece in p.stream(p.FINE,a,k,p.FRAMES):
            full.append(np.asarray(piece[0]))
            stats.append(jax.device_get(p.diagnostics(piece[0],k)))
        del piece
        data = {}
        values = []
        for t,(q,f) in enumerate(frames(p.FINE,p.FINE,a,k)):
            values.append(jax.device_get(p.score(f,j.asarray(full[t]))))
            stats.append(jax.device_get(p.diagnostics(f,k)))
        row['fine'],data['fine'] = map(np.stack,zip(*values))
        row['stats'],data['rho'],data['mean'],data['sq'] = map(np.stack,zip(*stats))
        del q,f,full,stats
        table = p.maps(r['interpolation_grid'],p.REF)
        values = []
        for q,f in frames(r['interpolation_grid'],p.REF,a,k):
            native = j.fft.irfft2(q[0],axes=(0,1))
            dense = p.prolong(native,*table)+p.eq(p.REF[1])
            values.append(jax.device_get(p.score(f,dense)))
        row['pad'],data['pad'] = map(np.stack,zip(*values))
        del q,f,native,dense
        np.savez(p.OUT/f'validation{i}.npz',**data)
        r['rows'].append(row)
        print('validation',i,max(row['fine']),max(row['pad']),flush=True)


def smoke():
    assert jax.default_backend()=='gpu'
    n,m = 32,24
    f = j.asarray(np.random.default_rng(73).normal(size=(n,n,m,m)))
    q = j.fft.rfft2(f,axes=(0,1))
    for dst in [(n,m),(36,m),(n,30),(36,30)]:
        y = decode(q[None],dst,p.eq(dst[1]))[0]-p.eq(dst[1])
        np.testing.assert_allclose(y,p.prolong(f,*p.maps((n,m),dst)),atol=1e-12)
    a,k = .032,.5
    g,op = encode(n,m,a,k,16,p.eq(m))
    jax.block_until_ready(g)
    b,series = solve(g,op,2,2)
    y = decode(series,(n,m),p.eq(m))
    np.testing.assert_allclose(p.drift(b,j.conj(op[0]))+p.eq(m),y[-1],atol=1e-12)
    np.testing.assert_allclose(mixture(p.axes(m)[1])[:,None]*mixture(p.axes(m)[1]),p.eq(m),atol=1e-13)
    print('Real FFT split-Nyquist interpolation, combined drift, analytic background passed')


if __name__=='__main__':
    smoke()
