"""Stage 0 (cluster driver): how well do the leaf representations hold the HELD-OUT development velocity fields? No solve.

  python job_eval0.py --out DIR --models k8,k16 [--burgers 1 --pod 1]

Per case, time (0, .3, .6, .9, 1.2) and level, the squared residual of every leaf (summed over the leaf's pixels of the 1024^2 scoring grid and both
velocity components) is saved for:
  poly_p{2,3,5}   best tensor polynomial per component, levels 2-7                         2 (p+1)^2 numbers per leaf
  dec_{tag}       trained vector decoder, fitted (nsfit.py) from the encoder guess, levels 2-5   k + 3
  enc_{tag}       the encoder guess without the fit                                             k + 3
  pod_{n}         linear control: n - 2 principal vector modes of training leaves of that level (with the same symmetry copies) + 2 constants, levels 2-5
  burgers_k8      the 2D Burgers decoder (nonlinear/out/model_k8.pkl), zero-shot, fitted to u and v separately, levels 3-6    20
Level 2 and 3 fits use every 4th / 2nd point of the leaf (as the training leaves); residuals of the polynomial and decoder rows are on all pixels;
POD residuals are measured on the fit samples and scaled by the pixel ratio.
Also: p3 residual of the incompressible pressure (the field r - 1 follows in the weakly compressible solver), and the same uniform tilings for four
training flows and two validation flows (gap check).
"""
import argparse, json, os, pickle, time
import numpy as np, jax, jax.numpy as jnp, scipy.linalg
import nscommon as C, nsgen as G, nsspec as S, nsmodel as M, nsfit as F
from bench import ns_cases as NSC, ns_spectral as NR
from bench.util import meta, save

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--models', default='k8'); ap.add_argument('--burgers', type=int, default=1); ap.add_argument('--pod', type=int, default=1)
ap.add_argument('--gap', type=int, default=1); ap.add_argument('--iters', type=int, default=20); ap.add_argument('--chunk', type=float, default=1.); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); t0 = time.time(); Z = {}; res = dict(meta=meta(), status='running', device=str(jax.devices()[0]), cost={}, uniform={}, split={})
N = C.N; FULL = {l: N >> l for l in range(2, 8)}; CH = {l: max(1, int(a.chunk*v)) for l, v in {2: 16, 3: 32, 4: 64, 5: 256, 6: 512}.items()}

# ---- representations -------------------------------------------------------------------------------------------------------
tags = [t for t in a.models.split(',') if t]; dec = {}
for t in tags:
    d = pickle.load(open(f'{C.SHARED}/models/model_{t}.pkl', 'rb')); dec[t] = (d, F.make(M.decode, d['params']['dec'], d['k'], 2, a.iters)); res['cost'][f'dec_{t}'] = res['cost'][f'enc_{t}'] = d['k']+3
for p in (2, 3, 5): res['cost'][f'poly_p{p}'] = 2*(p+1)**2
PODN = sorted({dec[t][0]['k']+3 for t in tags} | {32}) if a.pod else []; POD = {}
if a.pod:
    rng = np.random.default_rng(0); res['pod'] = {}
    for l in C.LEVELS:
        P = np.load(f'{C.SHARED}/data/train_L{l}.npy', mmap_mode='r'); i = np.sort(rng.choice(len(P), min(len(P), 40000), replace=False)); P = np.asarray(P[i]); D = P[0].size; cov = jnp.zeros((D, D)); key = jax.random.PRNGKey(l)
        for s in range(0, len(P), 2000):
            X = jnp.asarray(P[s:s+2000], jnp.float64); key, sk = jax.random.split(key); X = jnp.concatenate([X, M.augment(X, sk)]); X = (X-X.mean((1, 2), keepdims=True)).reshape(len(X), D); cov = cov+X.T@X
        ev, V = scipy.linalg.eigh(np.asarray(cov), subset_by_index=[D-30, D-1]); POD[l] = V[:, ::-1].copy(); tot = float(jnp.trace(cov))
        res['pod'][l] = dict(leaves=2*len(P), captured={n: float(ev[::-1][:n-2].sum()/tot) for n in PODN}); print('pod', l, res['pod'][l], f'{time.time()-t0:.0f}s', flush=True)
    for n in PODN: res['cost'][f'pod_{n}'] = n
if a.burgers:
    import model as MB                                              # nonlinear/model.py (the 2D Burgers decoder)
    pb = pickle.load(open(f'{C.NONLIN}/out/model_k8.pkl', 'rb')); bfit = F.make(lambda p, z, c, x: MB.decode(p, z, c, x)[:, None], pb['dec'], 8, 1, a.iters); res['cost']['burgers_k8'] = 20
    benc = jax.jit(lambda l, Y: MB.encode(jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pb['enc'][str(l)]), Y.astype(jnp.float32)), static_argnums=0)


def evaluate(name, k, cc, nd, nu, split, full=True):
    """All per-leaf residuals of one velocity field (cc: cell centres, nd: nodes)."""
    E = float((cc**2).sum()); Z[f'{name}|t{k}|energy'] = np.float64(E); out = {}
    def put(l, rep, r): Z[f'{name}|t{k}|L{l}|{rep}'] = np.asarray(r, np.float32); out.setdefault(rep, {})[l] = float(np.sqrt(np.sum(r)/E))
    for l in range(2, 8):
        for p in ((2, 3, 5) if full else (3,)): put(l, f'poly_p{p}', C.poly_resid(C.patches(cc, l), p))
    if full:
        pr = S.pressure(cc); Z[f'{name}|t{k}|penergy'] = np.float64(((pr-pr.mean())**2).sum())
        for l in range(2, 8): Z[f'{name}|t{k}|L{l}|press_p3'] = C.poly_resid(C.patches(pr[..., None], l), 3).astype(np.float32)
    for l in C.LEVELS:
        Pf = C.sample_leaves(cc, nd, l); Pa = C.patches(cc, l); n = len(Pf); m = C.PX[l]; mf = FULL[l]; cf = float(C.cfeat(l, nu))
        Y, av, sv = map(np.asarray, M.normalize(jnp.asarray(Pf))); Ya = (Pa-av[:, None, None])/sv[:, None, None, None]; xf = F.grid(m); xa = F.grid(mf)
        for t, (d, run) in dec.items():
            K = d['k']; enc = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), d['params']['enc'][str(l)]); re = np.zeros(n); rd = np.zeros(n); lat = np.zeros((n, K+3), np.float32)
            for s in range(0, n, CH[l]):
                i = np.arange(s, min(s+CH[l], n)); j = np.concatenate([i, np.full(CH[l]-len(i), i[0])]); cv = jnp.full(len(j), cf)
                z0 = M.encode(enc, jnp.asarray(Y[j], jnp.float32), cv.astype(jnp.float32)).astype(jnp.float64); th0 = jnp.concatenate([z0, jnp.zeros((len(j), 2)), jnp.ones((len(j), 1))], 1)
                e, f, th = run(th0, cv, xf, jnp.asarray(Y[j]).reshape(len(j), -1, 2), xa, jnp.asarray(Ya[j]).reshape(len(j), -1, 2)); e = np.asarray(e)[:len(i)]*sv[i]**2; f = np.asarray(f)[:len(i)]*sv[i]**2
                re[i] = e; rd[i] = np.where(np.isfinite(f), np.minimum(f, e), e); lat[i] = np.asarray(th)[:len(i)]
            put(l, f'enc_{t}', re); put(l, f'dec_{t}', rd)
            if full: Z[f'{name}|t{k}|L{l}|lat_{t}'] = lat
        if a.pod and full:
            X = (Pf-av[:, None, None]).reshape(n, -1); cf2 = (X@POD[l])**2; tot = (X**2).sum(1)
            for nn in PODN: put(l, f'pod_{nn}', np.maximum(tot-cf2[:, :nn-2].sum(1), 0)*(mf/m)**2)
    if a.burgers and full:
        for l in (3, 4, 5, 6):
            mf = FULL[l]; st = 2 if l == 3 else 1; xf = F.grid(mf, st); xa = F.grid(mf); n = 4**l; tot = np.zeros(n); ch = CH[min(l, 6)]; cb = float(MB.cfeat(l))
            for comp in (0, 1):
                P = C.patches(cc[..., comp], l); Yn, _, sv = map(np.asarray, MB.normalize(jnp.asarray(P)))
                for s in range(0, n, ch):
                    i = np.arange(s, min(s+ch, n)); j = np.concatenate([i, np.full(ch-len(i), i[0])]); z0 = benc(l, jnp.asarray(Yn[j])).astype(jnp.float64); th0 = jnp.concatenate([z0, jnp.zeros((len(j), 1)), jnp.ones((len(j), 1))], 1)
                    e, f, _ = bfit(th0, jnp.full(len(j), cb), xf, jnp.asarray(Yn[j][:, st//2::st, st//2::st]).reshape(len(j), -1, 1), xa, jnp.asarray(Yn[j]).reshape(len(j), -1, 1)); e = np.asarray(e)[:len(i)]; f = np.asarray(f)[:len(i)]
                    tot[i] += np.where(np.isfinite(f), np.minimum(f, e), e)*sv[i]**2
            put(l, 'burgers_k8', tot)
    res['uniform'].setdefault(name, {})[k] = out; res['split'][name] = split
    print(name, k, {r: {l: round(100*v, 3) for l, v in d.items()} for r, d in out.items() if r.startswith(('dec', 'poly_p3', 'burgers', 'pod'))}, f'{time.time()-t0:.0f}s', flush=True); save(f'{a.out}/eval0.json', res)


# ---- held-out development cases --------------------------------------------------------------------------------------------
for c in NSC.CASES:
    z = np.load(f"{C.NS_REFS}/{c['case']}.npz"); K = int(z['store'])
    for k in range(5):
        w = jnp.asarray(z['vorticity_hat'][k]); assert K == N; evaluate(c['case'], k, np.asarray(S.velocity(w, N, .5)), np.asarray(S.velocity(w, N, 0.)), c['nu'], 'dev')
# ---- gap check: training and validation flows (uniform tilings only) -------------------------------------------------------
if a.gap:
    for i in (0, 1, 2, 3, 1000, 1001):
        c = G.case(i); W = S.solve(lambda X, Y: G.vorticity(X, Y, c), c['nu'], N, [0., .3, .6, .9, 1.2])
        for k in range(1, 5): evaluate(c['case'], k, np.asarray(S.velocity(W[k], N, .5)), np.asarray(S.velocity(W[k], N, 0.)), c['nu'], 'train' if i < 1000 else 'val', full=False)
np.savez_compressed(f'{a.out}/leaf.npz', **{k: v for k, v in Z.items() if k.split('|')[0] in C.DEV})
res.update(status='complete', seconds=time.time()-t0); save(f'{a.out}/eval0.json', res)
