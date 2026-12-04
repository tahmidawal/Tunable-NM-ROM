"""Stage 0 (cluster driver): per-leaf residuals of every representation on uniform tilings of HELD-OUT development fields
(and of a few training cases, for the train/held-out gap). No time stepping.

  python eval3.py --out DIR --what base [--pod 10,18,34]            polynomial p0-p3 at levels 2-6, linear POD control at levels 2-5
  python eval3.py --out DIR --what dec --models A.pkl,B.pkl         trained decoders at levels 2-5 (encoder guess and Levenberg-Marquardt fit)

Fields: development references (stored 127^3 sine coefficients, evaluated exactly on cell-centre grids), t = .05 .. .25.
All residuals are saved as INTEGRALS of the squared error over the leaf (sum over voxels times voxel volume), so they add across levels:
  polynomials: least-squares fit on the 512^3 grid (a level-6 leaf is 8 voxels across);
  decoder: (z, a, s) = k + 2 numbers per leaf fitted on at most 16^3 points of the leaf, residual measured on ALL voxels of the 256^3 grid;
  POD: raw training leaves of the level (validation cases excluded), k + 2 modes, measured on the level's training grid.
"""
import argparse, json, os, pickle, time
import numpy as np, jax, jax.numpy as jnp
import common3 as C, model3 as M, cases3 as K3
from train3 import val_cases

TRAIN_PICKS = [0, 1, 2, 12, 17, 22]                 # two of each family; validation-split cases are skipped


def eval_sets(modes, quick=False):
    """{name: (split, {time index 1..5: coefficients})}."""
    out = {}
    for c in C.DEV_CASES[1:2] if quick else C.DEV_CASES:
        b = C.dev_coefficients(c); out[c] = ('dev', {k: b[k] for k in ([3] if quick else range(1, 6))})
    if not quick:
        cases = K3.cohort(); v = set(val_cases(len(cases)).tolist())
        for i in [i for i in TRAIN_PICKS if i not in v][:4]:
            b = np.asarray(C.solve_case(cases[i], modes)); out[cases[i]['case']] = ('train', {k: b[2*k] for k in (2, 4)})
    return out


def poly_resid(u, m, p):
    """u: (nx*m, G, G) slab; per-leaf integral-of-square residual of the best tensor degree-p polynomial, on the slab's leaves."""
    x = (np.arange(m)+.5)/m; Q = jnp.asarray(np.linalg.qr(np.polynomial.legendre.legvander(2*x-1, p))[0]); g = u.shape[1]; n = g//m
    Pq = u.reshape(-1, m, n, m, n, m); Cq = jnp.einsum('aibjck,ix,jy,kz->abcxyz', Pq, Q, Q, Q)
    return (Pq**2).sum((1, 3, 5))-(Cq**2).sum((3, 4, 5))


def base(a):
    out = {}; meta = {}; t0 = time.time(); G = 512; sets = eval_sets(a.modes, a.quick); pr = jax.jit(poly_resid, static_argnums=(1, 2))
    pod = {}
    if a.pod:
        cases = np.load(f'{a.data}/src_L2.npy'); vc = val_cases(int(cases.max())+1)
        for l in C.LEVELS:
            X = np.load(f'{a.data}/train_L{l}.npy'); s = np.load(f'{a.data}/src_L{l}.npy'); X = jnp.asarray(X[~np.isin(s, vc)].reshape(-1, X.shape[-1]**3)); r = max(a.pod)+30
            Q = jnp.linalg.qr(X.T@(X@jax.random.normal(jax.random.PRNGKey(l), (X.shape[1], r), X.dtype)))[0]
            for _ in range(3): Q = jnp.linalg.qr(X.T@(X@Q))[0]
            U, S, _ = jnp.linalg.svd((X@Q).T@(X@Q)); pod[l] = np.asarray(Q@U, np.float64); print('POD level', l, X.shape, f'{time.time()-t0:.0f}s', flush=True); del X
    for name, (split, fields) in sets.items():
        meta[name] = split
        for k, b in fields.items():
            u256 = np.asarray(C.synth(b, 256)); out[f'{name}|t{k}|energy'] = np.array((u256**2).mean())
            res = {(l, p): [] for l in range(2, 7) for p in range(4)}
            for s0 in range(0, G, 128):
                u = C.synth(b, G, (s0, s0+128))
                for l in range(2, 7):
                    for p in range(4): res[(l, p)].append(np.asarray(pr(u, G >> l, p)))
            for (l, p), v in res.items(): out[f'{name}|t{k}|L{l}|poly_p{p}'] = np.maximum(np.concatenate(v).ravel(), 0)/G**3
            for l in pod:
                g = C.GRID[l]; F = C.patches(np.asarray(C.synth(b, g)), l).reshape((1 << l)**3, -1)
                for r in a.pod:
                    U = np.linalg.qr(pod[l][:, :r])[0]; out[f'{name}|t{k}|L{l}|pod_{r}'] = np.maximum((F**2).sum(1)-((F@U)**2).sum(1), 0)/g**3
        print(name, split, f'{time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(f'{a.out}/leaf_base.npz', **out); json.dump(meta, open(f'{a.out}/eval_cases.json', 'w'), indent=1)


def make_fit(params, cfg, l, FT, iters):
    """Jitted (leaves on the fit grid (B, mf, mf, mf), leaves on the 256 grid (B, m, m, m)) -> residual integrals (encoder guess, fitted), theta."""
    K = cfg['k']; m = 256 >> l; mf = C.GRID[l] >> l; st = max(1, mf//16); c = float(C.cfeat(l)); xf = jnp.asarray(M.grid(mf, st), FT); xa = jnp.asarray(M.grid(m), FT)
    pfit = jax.tree_util.tree_map(lambda x: jnp.asarray(x, FT), params['dec']); penc = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), params['enc'][str(l)])
    model = lambda th, x: th[K]+th[K+1]*M.decode(pfit, th[:K], c, x)

    def fit1(th, y):
        res = lambda t: model(t, xf)-y; cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
        def body(carry, _):
            t, lam, f = carry; r = res(t).astype(jnp.float64); J = jax.jacfwd(res)(t).astype(jnp.float64); A = J.T@J; g = J.T@r
            d = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -g); tn = t+d.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
            return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
        (t, _, _), _ = jax.lax.scan(body, (th, 1e-2, cost(th)), None, length=iters)
        return t

    @jax.jit
    def run(Pf, Pa):
        a0 = Pa.mean((1, 2, 3)); s0 = Pa.std((1, 2, 3))+1e-12; nrm = lambda Pq: (Pq-a0[:, None, None, None])/s0[:, None, None, None]; Yf = nrm(Pf); Ya = nrm(Pa).reshape(len(Pa), -1)
        z = M.encode(penc, Yf.astype(jnp.float32)).astype(FT); th0 = jnp.concatenate([z, jnp.zeros((len(Pa), 1), FT), jnp.ones((len(Pa), 1), FT)], 1)
        th = jax.vmap(fit1)(th0, Yf[:, st//2::st, st//2::st, st//2::st].reshape(len(Pa), -1).astype(FT))
        r = lambda t: ((jax.vmap(lambda tt: model(tt, xa))(t).astype(jnp.float64)-Ya)**2).sum(1)*s0**2/256.**3
        return r(th0), r(th), th
    return run


def dec(a):
    FT = jnp.float64 if a.fit64 else jnp.float32; sets = eval_sets(a.modes, a.quick); chunk = {2: 16, 3: 64, 4: 64, 5: 512}; t0 = time.time()
    for path in a.models.split(','):
        mdl = pickle.load(open(path, 'rb')); cfg = mdl['cfg']; tag = os.path.basename(path)[6:-4]; out = {}; runs = {l: make_fit(mdl['params'], cfg, l, FT, a.iters) for l in C.LEVELS}; K = cfg['k']
        for name, (split, fields) in sets.items():
            for k, b in fields.items():
                grids = {g: np.asarray(C.synth(b, g)) for g in (128, 256)}; E = (grids[256]**2).mean()
                for l in C.LEVELS:
                    Pa = C.patches(grids[256], l); Pf = C.patches(grids[C.GRID[l]], l); n = len(Pa); pad = (-n) % chunk[l]; idx = np.concatenate([np.arange(n), np.zeros(pad, int)])
                    re = np.zeros(n); rd = np.zeros(n); lat = np.zeros((n, K+2), np.float32)
                    for s in range(0, len(idx), chunk[l]):
                        i = idx[s:s+chunk[l]]; e, d, th = runs[l](jnp.asarray(Pf[i]), jnp.asarray(Pa[i])); e = np.asarray(e); d = np.asarray(d)
                        re[i] = e; rd[i] = np.where(np.isfinite(d), np.minimum(d, e), e); lat[i] = np.asarray(th)
                    out[f'{name}|t{k}|L{l}|enc_{tag}'] = re; out[f'{name}|t{k}|L{l}|dec_{tag}'] = rd; out[f'{name}|t{k}|L{l}|lat_{tag}'] = lat
                    print(f'{name:18s} {split:5s} t{k} L{l} {tag}: encoder {100*np.sqrt(re.sum()/E):7.3f}%  fitted {100*np.sqrt(rd.sum()/E):7.3f}%  ({time.time()-t0:.0f}s)', flush=True)
            np.savez_compressed(f'{a.out}/leaf_dec_{tag}.npz', **out)
        json.dump(dict(tag=tag, cfg=cfg, cost=K+2, seconds=time.time()-t0, fit_iters=a.iters, fit_precision='double' if a.fit64 else 'single (network), double (normal equations, residual)',
                       gpu=str(jax.devices()[0].device_kind), job=os.environ.get('SLURM_JOB_ID')), open(f'{a.out}/eval_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--what', default='base'); ap.add_argument('--models', default=''); ap.add_argument('--data', default=C.DATA)
    ap.add_argument('--pod', type=lambda x: [int(v) for v in x.split(',') if v], default=[10, 18, 34]); ap.add_argument('--modes', type=int, default=0); ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--quick', type=int, default=0); ap.add_argument('--fit64', type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if not a.modes:
        mp = f'{a.data}/data_meta.json'; a.modes = json.load(open(mp))['modes'] if os.path.exists(mp) else 128
    {'base': base, 'dec': dec}[a.what](a)
