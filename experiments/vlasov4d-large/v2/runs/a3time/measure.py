"""Paired cost, full-field scores, diagnostics and audit inputs. Adapted from v2 measure.py."""
from functools import partial
import hashlib
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
import neural as net
import linear
import physics as p

B, CHECK_B, S, TOL = 192, 240, 48, 1e-10
SIDES = [(96,120),(100,120),(108,128),(120,128),(128,144)]
REPS = 3


def menu(scale):
    if scale:
        return [(arm,x,v,s) for x,v in SIDES for arm,s in [('real',16),('w16',S)]]
    def add(method,grids,steps):
        return [(method,x,v,s) for x,v in grids for s in steps]
    large = [(80,128),(96,128),p.REF]
    return (add('fft',p.LADDER,[48])
          + add('fft',[(80,112),(96,120),(96,128),p.REF],[8,16])
          + add('fft',[p.REF],[32,48])
          + add('real',[(64,128),(72,128),(80,120),(96,120)]+large,[8])
          + add('real',large,[16,32])+add('real',[p.REF],[48])
          + add('fd',[(96,120),p.REF],[16])
          + [(method,*p.REF,s) for method,counts in linear.METHODS for s in counts]
          + [('w'+str(w),*p.REF,S) for w in net.WIDTHS])


def label(spec):
    return '_'.join(map(str, spec))


@jax.jit
def interpolate(frames, A, B):
    return jax.lax.map(lambda f: p.prolong(f, A, B), frames)


def evaluation_matrix(n, dst):
    if n <= dst:
        return p.interpolation(n, dst)
    # Evaluation of the reference Fourier series on the requested coarse lattice.
    delta = 2*np.pi*(np.arange(dst)[:, None]/dst-np.arange(n)/n)
    return j.asarray((1+2*sum(np.cos(i*delta) for i in range(1, n//2))
                      +np.cos(n//2*delta))/n)


def qr(A):
    Q,R = np.linalg.qr(A)
    return Q*np.sqrt(len(Q)),R/np.sqrt(len(Q))


@jax.jit
def compress(truth,X,V):
    def one(f):
        n,m = len(f),f.shape[-1]
        g = (f-p.eq(m)).reshape(n*n,m*m)
        proj = V.T@(X.T@g).reshape(-1,m,m)@V/(n*m)**2
        fit = X@(V@proj@V.T).reshape(proj.shape[0],-1)
        return proj,j.linalg.norm(g-fit),j.linalg.norm(g)
    return jax.lax.map(one, truth)


def witness(truth,weights,n,m,scale):
    U,V,S0,core,P,Q,_ = net.decode_data(weights,n,m,16)
    U = np.asarray(P)@np.asarray(U)
    X = net.spatial(U,U,np.asarray(S0))
    V = np.asarray(Q)@np.asarray(V)
    X,R = qr(X)
    V,T = qr(V)
    proj,orth,amp = jax.device_get(compress(truth,X,V))
    data = dict(proj=proj,orth=orth,amp=amp,R=R,T=T)
    if not scale:
        X = j.asarray(linear.space(n))
        pro,rem,_ = jax.device_get(jax.lax.map(lambda f: linear.project(f,X),truth))
        data.update(lin=pro,rem=rem)
    return data


@jax.jit
def assess(output, truth, k):
    def one(pair):
        f, ref = pair
        e, blocks = p.score(f, ref)
        stats, rho, mean, sq = p.diagnostics(f, k)
        n = len(f)
        # An independent Parseval check for the electric energy and signal.
        freq = j.fft.fftfreq(n)*n
        h = freq.at[n//2].set(0.)
        spectrum = j.fft.fft2(rho, norm='forward')
        lap = (freq[:, None]**2+freq**2).at[0, 0].set(1.)
        ef = abs(spectrum)**2*(h[:, None]**2+h**2)/(k/p.K0*lap)**2
        rows = j.stack([mean.mean(0), mean.mean(1), sq.mean(1)])
        witness = f[:2, :2, ::9, ::9]
        return e, blocks, stats, rows, ef.sum(1), spectrum[12, 1].real, witness
    return jax.lax.map(one, (output.reshape(truth.shape), truth))


def burn():
    x = j.ones((1536, 1536), j.float64)
    (x@x).block_until_ready()
    end = time.perf_counter()+.2
    while time.perf_counter() < end:
        (x@x).block_until_ready()


def prepare(r, weights, scale):
    settings = [(16, B)] if scale else [(w, B) for w in net.WIDTHS]+[(16, CHECK_B)]
    ops, tests = {}, {}
    r['settings'] = {}
    for w, b in settings:
        idx, coverage = net.select(weights, w)
        operators, meta = net.operators(weights, w, b, (idx, coverage))
        r['settings'][f'{w}_{b}'] = meta
        tests[str(w)] = idx
        ops[w, b] = jax.device_put(operators)
        print('assembled', w, b, meta, flush=True)
    np.savez(p.OUT/'tests.npz', **tests)
    return ops


def query(spec, dest, frames, weights, ops, a, k):
    arm, n, m, steps = spec
    assert steps % frames == 0
    model = arm.startswith('w')
    is_linear = arm in ('linear', 'fourth')
    fourth = arm == 'fourth'
    if model:
        w = int(arm[1:])
        cold, *system = ops[w, B]
        tables = net.decode_data(weights, n, m, w)
        assert steps % p.FRAMES == p.FRAMES % frames == 0
    elif is_linear:
        X = j.asarray(linear.space(n))
        F = p.eq(m).reshape(-1)
    elif (n, m) != dest:
        A, D = p.maps((n, m), dest)

    def invoke():
        C = stats = None
        t0 = time.perf_counter()
        if model:
            c0 = net.encode(cold, a).block_until_ready()
            t1 = time.perf_counter()
            C, err, it = jax.block_until_ready(net.evolve(system, c0, k, steps, TOL))
            t2 = time.perf_counter()
            y = net.decode(tables, C[p.FRAMES//frames-1::p.FRAMES//frames]).block_until_ready()
            t3 = time.perf_counter()
            stats = [float(err), int(it)]
        elif is_linear:
            g, op = jax.block_until_ready(linear.linear_encode(a, k, m, steps, fourth))
            t1 = time.perf_counter()
            C = linear.linear_solve(g, op, steps//frames, frames, fourth).block_until_ready()
            t2 = time.perf_counter()
            y = linear.linear_decode(X, F, C).block_until_ready()
            t3 = time.perf_counter()
        else:
            g, op = jax.block_until_ready(p.encode(n, m, a, k, steps, arm == 'fd', arm == 'real'))
            t1 = time.perf_counter()
            _, y = jax.block_until_ready(p.evolve(g, op, steps//frames, frames))
            t2 = time.perf_counter()
            if (n, m) != dest:
                y = interpolate(y, A, D).block_until_ready()
                t3 = time.perf_counter()
            else:
                t3 = t2
        return [t3-t0, t1-t0, t2-t1, t3-t2], y, C, stats
    return invoke


def block(fn, truth, k, row, d, key):
    fn()  # compiled warm-up
    times, scores, stats = [], [], []
    for rep in range(REPS):
        burn()
        elapsed, y, coef, diag = fn()
        times.append(elapsed)
        stats.append(diag)
        vals = jax.device_get(assess(y, j.asarray(truth), k))
        scores.append(vals[0])
        if rep == 0:
            saved = vals
            if coef is not None:
                d[key+'_C'] = np.asarray(coef)
        else:
            for x, z in zip(vals, saved):
                assert np.array_equal(x, z), (key, 'nondeterministic measurements')
            if coef is not None:
                assert np.array_equal(d[key+'_C'], np.asarray(coef))
        del y, coef
    for suffix, v in zip(['blocks', 'stats', 'rows', 'ef', 'mode', 'sample'], saved[1:]):
        d[key+'_'+suffix] = v
    row[key] = dict(times=times, scores=scores, solver=stats)
    print(key, 'median ms', 1000*np.median(times, 0), 'peak', max(scores[0]), flush=True)


def run(r):
    scale = r['panel'] == 'scale'
    count, frames = (3, 2) if scale else (6, p.FRAMES)
    weights = dict(np.load('weights.npz'))
    ops = prepare(r, weights, scale)
    r.update(menu=menu(scale), reps=REPS, requested=frames, stages=['total', 'encode', 'solve', 'decode'],
             weight_sha=hashlib.sha256(Path('weights.npz').read_bytes()).hexdigest(),
             tolerance=TOL, rule=B, finer=CHECK_B, rows=[], width=[16] if scale else net.WIDTHS)
    if r['panel']=='a3':
        import delta
        r['menu'] += delta.menu(r['menu'])
    rng = np.random.default_rng(p.SEEDS['shuffle'])
    for i, (a, k) in enumerate(p.cases('test')[:count]):
        print('case', i, flush=True)
        row = dict(case=i, params=[a, k], results={})
        ref = next(p.stream(p.REF, a, k, p.STEPS, frames=frames, chunk=frames))
        a, k = jax.device_put((a, k))
        dests = [SIDES[i] for i in rng.permutation(len(SIDES))] if scale else [p.REF]
        for dest in dests:
            n, m = dest
            if scale:
                truth = interpolate(ref, evaluation_matrix(p.REF[0], n), evaluation_matrix(p.REF[1], m))
            else:
                truth = ref
            prefix = p.OUT/f'c{i}x{n}'
            evidence = witness(truth,weights,n,m,scale)
            np.savez(prefix.with_suffix('.npz'), **evidence,
                     sample=np.asarray(truth[:, :2, :2, ::9, ::9]), params=np.asarray([a, k]))
            if not scale:
                # A1: keep reference off device during the timed call.
                truth = np.asarray(truth)
                ref = None
            candidates = [s for s in r['menu'] if not scale or s[1:3] == dest]
            for idx in rng.permutation(len(candidates)):
                spec = candidates[idx]
                key = label(spec)
                if spec[0]=='delta':
                    fn = delta.query(spec,dest,frames,a,k)
                else:
                    fn = query(spec, dest, frames, weights, ops, a, k)
                d = {}
                block(fn, truth, k, row['results'], d, key)
                np.savez(p.OUT/f'c{i}_{key}.npz', **d)
                del d, fn
            if not scale:
                cold, *system = ops[16, CHECK_B]
                C, err, it = net.evolve(system, net.encode(cold, a), k, S, TOL)
                tables = net.decode_data(weights, n, m, 16)
                u = net.decode(tables, C)
                values = jax.device_get(assess(u, j.asarray(truth), k))
                row['fine'] = dict(scores=values[0], solver=[float(err), int(it)])
                np.savez(p.OUT/f'fine{i}.npz', C=np.asarray(C), sample=values[-1])
                del tables, u
            del truth
        del ref
        r['rows'].append(row)


def smoke():
    assert jax.default_backend() == 'gpu'
    rng = np.random.default_rng(42)
    w = {}
    for n,r,t in [(32,12,'x'),(24,6,'v')]:
        net.fit_axis(np.eye(n),r,9,t,w,3)
    w['spatial'] = np.linalg.qr(rng.normal(size=(144,10)))[0].reshape(12,12,10)
    w['core'] = np.linalg.qr(rng.normal(size=(360,4)))[0].T.reshape(4,10,6,6)
    ops,meta = net.operators(w,4,36,net.select(w,4))
    c0 = net.encode(ops[0],.03)
    C,err,_ = net.evolve(ops[1:],c0,.5,48,1e-10)
    assert err <= 1e-10
    n,m = 40,32
    z = net.decode(net.decode_data(w,n,m,4),C)
    a,k = .032,.49
    test = next(p.stream((n,m),a,k,8,chunk=8))
    ev = witness(test,w,n,m,False)
    check = assess(z,test,k)
    np.testing.assert_allclose(2*check[5],check[2][:,0],atol=1e-11)
    h = ev['T']@np.tensordot(C,w['core'],axes=1)@ev['T'].T
    y = np.einsum('ij,tjkl->tikl',ev['R'],h)
    num = np.linalg.norm((y-ev['proj']).reshape(8,-1),axis=1)
    np.testing.assert_allclose(np.hypot(n*m*num,ev['orth'])/ev['amp'],check[0],atol=1e-11)
    print('Synthetic weak solve, interpolated decode, projected and direct scores passed',meta)
    print('planned menu sizes',len(menu(False)),len(menu(True)))


if __name__ == '__main__':
    smoke()
