"""Step A (cluster driver): solve the training family with the spectral reference scheme and cut training leaves.

  python job_data.py --out DIR [--ntrain 256 --nval 16 --N 1024 --check 6]

Writes DIR/data.json (generator, seeds, every case's parameters, accuracy checks, leaf counts) and, under SHARED/data/ (large, not committed),
{train,val}_L{l}.npy leaves (n, m, m, 2) float32 with rel_/src_/nu_/tix_ companions.
Leaf selection as in nonlinear/build_data.py: keep with probability THIN[level] * clip(10 s/s_max, 0.02, 1) if s > 1e-3 s_max (s = leaf standard deviation of the
velocity, s_max its largest value over that field's leaves at that level); rel = s/s_max is stored as the loss weight.
The development cases are solved here only to test this scheme against the stored reference; no development leaf is written.
"""
import argparse, json, os, time
import numpy as np, jax, jax.numpy as jnp
import nscommon as C, nsgen as G, nsspec as S
from bench import ns_cases as NSC, ns_spectral as NR
from bench.util import meta, save

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--ntrain', type=int, default=256); ap.add_argument('--nval', type=int, default=16)
ap.add_argument('--N', type=int, default=1024); ap.add_argument('--check', type=int, default=6); ap.add_argument('--budget', default='2:60000,3:100000,4:150000,5:250000'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dst = f'{C.SHARED}/data'; os.makedirs(dst, exist_ok=True); N = a.N; assert N == C.N
BUD = {int(k): int(v) for k, v in (x.split(':') for x in a.budget.split(','))}; t0 = time.time()
res = dict(meta=meta(), status='running', generator='nonlinear/nsdec/nsgen.py', seed=G.SEED, N=N, times=G.TIMES, shared=dst, checks={}); rel = lambda A, B: float(jnp.sqrt(((A-B)**2).sum()/(B**2).sum()))

# ---- 1. this scheme against the stored development reference (2048 grid, release solver) ---------------------------------------
for c in NSC.CASES:
    z = np.load(f"{C.NS_REFS}/{c['case']}.npz"); K = int(z['store']); d = G.dev_like(c); W = S.solve(lambda X, Y: G.vorticity(X, Y, d), d['nu'], N, [0.]+NSC.OUTPUTS)
    e = []
    for k in range(5):
        u, v, _ = NR.velocity_grid(z['vorticity_hat'][k], K, N); e.append(rel(S.velocity(W[k], N), jnp.stack([jnp.asarray(u), jnp.asarray(v)], -1)))
    res['checks'][f"dev_reproduced_{c['case']}"] = e; print('dev check', c['case'], e, flush=True)

def solve_checked(c, n=None):
    """Solve; accept only if finite and the enstrophy never grows (it cannot in 2D); retry otherwise (guards against a transient device fault)."""
    for attempt in range(4):
        W = S.solve(lambda X, Y: G.vorticity(X, Y, c), c['nu'], n or N, G.TIMES); z = np.asarray([float((jnp.abs(w)**2).sum()+(jnp.abs(w[:, 1:-1])**2).sum()) for w in W])          # enstrophy (the half spectrum counts interior columns twice)
        if np.isfinite(z).all() and (np.diff(z) <= 1e-12*z[0]).all(): return W
        RETRY.append(dict(case=c['case'], what='solve', enstrophy=[float(v) if np.isfinite(v) else None for v in z])); print('retry solve', c['case'], z, flush=True)
    raise FloatingPointError(c['case'])


def vel_checked(w, shift):
    """Evaluate twice and accept when both agree to 1e-10 (same guard)."""
    for attempt in range(6):
        A = np.asarray(S.velocity(w, N, shift)); B = np.asarray(S.velocity(w, N, shift))
        if np.isfinite(A).all() and np.abs(A-B).max() < 1e-10: return A
        RETRY.append(dict(what='velocity')); print('retry velocity', flush=True)
    raise FloatingPointError('velocity')


RETRY = []; THIN = {2: 1., 3: .7, 4: .3, 5: .14}        # thinning so that the selected leaves fit in memory (about the budgets)
# ---- 2. the training family --------------------------------------------------------------------------------------------------
ids = list(range(a.ntrain))+list(range(1000, 1000+a.nval)); cases = [G.case(i) for i in ids]; rng = np.random.default_rng(0)
keep = {s: {l: dict(P=[], rel=[], src=[], nu=[], tix=[]) for l in C.LEVELS} for s in ('train', 'val')}; avail = {l: 0 for l in C.LEVELS}; norms = []
for i, c in zip(ids, cases):
    W = solve_checked(c); split = 'train' if i < 1000 else 'val'; c['velocity_rms'] = []; c['max_speed'] = []
    for k, w in enumerate(W):
        cc = vel_checked(w, .5); nd = vel_checked(w, 0.); c['velocity_rms'].append(float(np.sqrt((cc**2).sum(-1).mean()))); c['max_speed'].append(float(np.abs(cc).max()))
        for l in C.LEVELS:
            P = C.sample_leaves(cc, nd, l); s = np.sqrt(((P-P.mean((1, 2), keepdims=True))**2).mean((1, 2, 3))); r = s/s.max(); sel = (r > 1e-3) & (rng.random(len(r)) < THIN[l]*np.clip(10*r, .02, 1)); avail[l] += len(r) if split == 'train' else 0
            d = keep[split][l]; d['P'].append(P[sel].astype(np.float32)); d['rel'].append(r[sel].astype(np.float32)); d['src'].append(np.full(sel.sum(), i, np.int32)); d['nu'].append(np.full(sel.sum(), c['nu'], np.float32)); d['tix'].append(np.full(sel.sum(), k, np.int8))
    # spectral tail: share of enstrophy in the outer third of the retained band at the last time (resolution indicator)
    wh = np.abs(np.asarray(W[-1]))**2; kx, ky = NR.wavenumbers(N); km = np.maximum(np.abs(kx), np.abs(ky))/(2*np.pi); c['enstrophy_tail'] = float(wh[(km > 2*(N//3)/3)].sum()/wh.sum())
    if len(norms) % 16 == 0: print(i, c['case'], f"nu {c['nu']:.2e} rho {c['rho1']:.0f}/{c['rho2']:.0f} tail {c['enstrophy_tail']:.1e} {time.time()-t0:.0f}s", {l: sum(map(len, keep['train'][l]['rel'])) for l in C.LEVELS}, flush=True)
    norms.append(0)
res['cases'] = cases; res['retries'] = RETRY; res['available_train_leaves'] = avail; res['kept'] = {}
for split in ('train', 'val'):
    for l in C.LEVELS:
        d = {k: np.concatenate(v) for k, v in keep[split][l].items()}; n = len(d['rel']); cap = BUD[l] if split == 'train' else 4096
        if n > cap:
            j = np.sort(rng.choice(n, cap, replace=False)); d = {k: v[j] for k, v in d.items()}
        np.save(f'{dst}/{split}_L{l}.npy', d['P'])
        for k in ('rel', 'src', 'nu', 'tix'): np.save(f'{dst}/{k}_{split}_L{l}.npy', d[k])
        res['kept'][f'{split}_L{l}'] = dict(leaves=len(d['rel']), selected_before_cap=n, cases=int(len(np.unique(d['src']))))
        keep[split][l] = None
save(f'{a.out}/data.json', res); print('kept', res['kept'], f'{time.time()-t0:.0f}s', flush=True)

# ---- 3. accuracy of the training solutions: the hardest cases and some random ones again on the 2N grid -------------------------
tr = [c for c in cases if c['case'] < 'nstrain1000']; hard = sorted(tr, key=lambda c: -max(c['rho1'], c['rho2'])/np.sqrt(c['nu']))[:a.check]
hard += sorted(tr, key=lambda c: c['nu'])[:a.check//2]; hard += [tr[j] for j in np.random.default_rng(1).choice(len(tr), a.check//2, replace=False)]; seen = set(); res['checks']['train_vs_2N'] = []
for c in hard:
    if c['case'] in seen: continue
    seen.add(c['case']); W = solve_checked(c); W2 = solve_checked(c, 2*N)
    e = [rel(S.velocity(w, N), S.velocity(jnp.asarray(NR.truncate(np.asarray(w2), 2*N, N)), N)) for w, w2 in zip(W, W2)]
    res['checks']['train_vs_2N'].append(dict(case=c['case'], nu=c['nu'], rho1=c['rho1'], rho2=c['rho2'], worst=max(e), by_time=e)); print('2N check', c['case'], f"nu {c['nu']:.2e} worst {max(e):.2e}", flush=True)
    save(f'{a.out}/data.json', res)
res.update(status='complete', seconds=time.time()-t0); save(f'{a.out}/data.json', res)
