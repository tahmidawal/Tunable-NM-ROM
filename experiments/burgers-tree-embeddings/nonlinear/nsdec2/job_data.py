"""Generate scalar vorticity training leaves from independent seeded flows.

Full trajectories remain on the device and are not committed. Stored training
arrays live only in this job's shared data directory. Development files are not
read. Polynomial coefficients come from overintegrated Gauss projection of a
cubic interpolant of the spectral field; qualification measures interpolation,
polynomial representation, and resolution separately.
"""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
import common as C
import jax
import jax.numpy as jnp
import nsgen as G
import nsspec as S
from bench import ns_spectral as NR
jax.config.update('jax_enable_x64', True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--ntrain', type=int, default=96)
    ap.add_argument('--nval', type=int, default=8)
    ap.add_argument('--N', type=int, default=1024)
    ap.add_argument('--q', type=int, default=16)
    ap.add_argument('--perframe', type=int, default=128)
    ap.add_argument('--check', type=int, default=4)
    ap.add_argument('--rates', action='store_true', help='store independently generated physical vorticity rates too')
    ap.add_argument('--storage', choices=['float32','float64'], default='float32')
    a = ap.parse_args()
    dst = C.SHARED / 'data' / a.tag
    assert not dst.exists(), f'Refuse to overwrite {dst}'
    dst.mkdir(parents=True)
    t0 = time.perf_counter()
    result = dict(meta=C.metadata(), config=vars(a), seed=G.SEED, status='running',
                  source='nonlinear/nsdec/nsgen.py', times=G.TIMES, cases=[], checks=[], files=[])
    rng = np.random.default_rng(2026120501)
    x, w, B = C.quadrature(a.q, 2*a.q)
    xx = np.stack(np.meshgrid(x, x, indexing='ij'), -1)
    Bt = B.T * w
    data = {s: {l: [] for l in C.LEVELS} for s in ('train', 'val')}
    rates = {s: {l: [] for l in C.LEVELS} for s in ('train', 'val')}
    extras = {s: {l: [] for l in C.LEVELS} for s in ('train', 'val')}
    kx,ky=map(jnp.asarray,NR.wavenumbers(a.N));k2=kx*kx+ky*ky
    inv=jnp.where(k2>0,1/jnp.maximum(k2,1),0.)
    cut=(jnp.abs(kx)<=2*np.pi*(a.N//3))&(jnp.abs(ky)<=2*np.pi*(a.N//3))
    @jax.jit
    def physical_rate(wh,nu):
        ir=lambda z:jnp.fft.irfft2(z,(a.N,a.N))
        u,v=ir(1j*ky*inv*wh),ir(-1j*kx*inv*wh)
        wx,wy=ir(1j*kx*wh),ir(1j*ky*wh)
        return ir(-(cut*jnp.fft.rfft2(u*wx+v*wy))-nu*k2*wh)
    ids = list(range(a.ntrain)) + list(range(1000, 1000+a.nval))
    for ci in ids:
        case = G.case(ci)
        split = 'train' if ci < 1000 else 'val'
        W = S.solve(lambda X,Y: G.vorticity(X,Y,case), case['nu'], a.N, G.TIMES)
        enstrophy = np.array([float(jnp.sum(jnp.abs(wh)**2) + jnp.sum(jnp.abs(wh[:,1:-1])**2)) for wh in W])
        assert np.isfinite(enstrophy).all() and (np.diff(enstrophy) <= 1e-10*enstrophy[0]).all(), case
        floor = []
        for ti, wh in enumerate(W):
            f = np.asarray(jnp.fft.irfft2(wh, (a.N, a.N)))
            fs = spline_filter(f, order=3, mode='grid-wrap')
            if a.rates:
                rs=spline_filter(np.asarray(physical_rate(wh,case['nu'])),order=3,mode='grid-wrap')
            for l in C.LEVELS:
                n = 2**l
                ix = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing='ij'), -1).reshape(-1,2)
                # Select only from the training solution, with a floor for smooth leaves.
                m = a.N // n
                blocks = f.reshape(n,m,n,m).transpose(0,2,1,3).reshape(n*n,m,m)
                sd = blocks.std((1,2))
                prob = np.maximum(sd, .02*sd.max())
                sel = rng.choice(n*n, min(a.perframe,n*n), replace=False, p=prob/prob.sum())
                pts = (ix[sel,None,None,:]+xx[None])*a.N/n
                vals = map_coordinates(fs, pts.reshape(-1,2).T, order=3,
                                       mode='grid-wrap', prefilter=False).reshape(len(sel),len(x),len(x))
                coef = np.einsum('ax,nxy,by->nab', Bt, vals, Bt, optimize=True)
                reco = np.einsum('xa,nab,yb->nxy', B, coef, B, optimize=True)
                err = np.sum((vals-reco)**2*w[None,:,None]*w[None,None,:], axis=(1,2))
                floor.append((l, float(err.sum()), float(np.sum(vals**2*w[None,:,None]*w[None,None,:]))))
                data[split][l].append(coef.astype(a.storage))
                if a.rates:
                    rv=map_coordinates(rs,pts.reshape(-1,2).T,order=3,mode='grid-wrap',prefilter=False).reshape(vals.shape)
                    rc=np.einsum('ax,nxy,by->nab',Bt,rv,Bt,optimize=True)
                    rates[split][l].append(rc.astype(a.storage))
                extras[split][l].append(np.tile([ci,ti,case['nu']], (len(sel),1)))
        case['coefficient_floor_relative_l2'] = {
            str(l): float(np.sqrt(sum(r[1] for r in floor if r[0]==l)/sum(r[2] for r in floor if r[0]==l))) for l in C.LEVELS}
        result['cases'].append(case)
        C.save(Path(a.out)/'data.json', result)
        print(ci, 'seconds', round(time.perf_counter()-t0), 'floor', case['coefficient_floor_relative_l2'], flush=True)
    for split in data:
        for l in C.LEVELS:
            arrays=[(f'{split}_L{l}',data[split][l]),(f'info_{split}_L{l}',extras[split][l])]
            if a.rates:arrays.append((f'rate_{split}_L{l}',rates[split][l]))
            for name, chunks in arrays:
                path = dst / (name+'.npy')
                np.save(path, np.concatenate(chunks))
                result['files'].append(dict(path=str(path), sha256=C.sha(path), bytes=path.stat().st_size))
    hard = sorted([r for r in result['cases'] if int(r['case'][-4:])<1000], key=lambda c: -max(c['rho1'],c['rho2'])/np.sqrt(c['nu']))[:a.check]
    for case in hard:
        args = (lambda X,Y: G.vorticity(X,Y,case), case['nu'])
        lo = S.solve(*args, a.N, G.TIMES)
        hi = S.solve(*args, 2*a.N, G.TIMES)
        ew=[]; eu=[]
        for wa,wb in zip(lo,hi):
            wb = jnp.asarray(NR.truncate(np.asarray(wb), 2*a.N, a.N))
            fa = jnp.fft.irfft2(wa, (a.N,a.N)); fb = jnp.fft.irfft2(wb, (a.N,a.N))
            ew.append(float(jnp.linalg.norm(fa-fb)/jnp.linalg.norm(fb)))
            ua,ub = S.velocity(wa,a.N),S.velocity(wb,a.N)
            eu.append(float(jnp.linalg.norm(ua-ub)/jnp.linalg.norm(ub)))
        result['checks'].append(dict(case=case['case'], vorticity_errors=ew, velocity_errors=eu))
        C.save(Path(a.out)/'data.json', result)
        print('resolution', case['case'], max(ew), max(eu), flush=True)
    result.update(status='complete', seconds=time.perf_counter()-t0, data_dir=str(dst))
    C.save(Path(a.out)/'data.json', result)


if __name__ == '__main__':
    main()
