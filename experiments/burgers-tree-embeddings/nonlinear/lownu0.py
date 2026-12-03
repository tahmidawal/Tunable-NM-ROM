"""Stage 1c (a): zero-shot representation at an UNSEEN viscosity (0.00025), k = 8 decoder exactly as trained at 0.001.

The decoder's leaf-size input is c = log2(nu / h) (scaled). Levels 5-8 at viscosity 0.00025 give the same c as the trained levels
3-6 at 0.001, so only those levels are inside the trained range; they are the ones tested. Fields are evaluated on a 4096^2
cell-centre grid, so a level l leaf has as many pixels as a level l-2 leaf had in stage 0 and the level l-2 encoder is used.
Polynomial p3 leaves at levels 3-9. Per leaf: encoder guess everywhere; Levenberg-Marquardt fit on the leaves that carry all but
1e-8 of the field energy of the encoder-guess error (the rest keep the encoder guess: at most 0.01% extra error for the decoder).
Then the same tiling search as stage 0. -> out/lownu/leaf.npz, out/lownu/stage0_lownu.json
"""
import json, pickle, time, os, sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, model as M

NU = 2.5e-4; N = 4096; HARD = '/home/tahmid/Dev/patch-tree-refs/burgers2d_hard'; K = 8; DL = [5, 6, 7, 8]; PL = [3, 4, 5, 6, 7, 8, 9]; CASES = ['devB_pulse', 'devC_ridge', 'devD_two_pulses', 'devA_smooth']
def patches(u, l): n = 1 << l; m = u.shape[0] >> l; return u.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(n*n, m, m)
if not os.path.exists(f'{C.HERE}/out/lownu/leaf.npz') or 'redo' in sys.argv:
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), pickle.load(open(f'{C.HERE}/out/model_k{K}.pkl', 'rb'))); pf = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), params)
    def make(l):
        m = N >> l; le = l-2; st = 2 if m == 128 else 1; c = float(M.cfeat(l, NU)); x = (np.arange(m)+.5)/m; xs = x[st//2::st]
        g = lambda v: jnp.asarray(np.stack([a.ravel() for a in np.meshgrid(v, v, indexing='ij')], -1)); xa = g(x); xf = g(xs).astype(jnp.float32)
        def fit1(th, y):
            res = lambda t: t[K]+t[K+1]*M.decode(pf['dec'], t[:K], c, xf)-y; cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
            def body(carry, _):
                t, lam, f = carry; r = res(t).astype(jnp.float64); J = jax.jacfwd(res)(t).astype(jnp.float64); A = J.T@J
                d = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -(J.T@r)); tn = t+d.astype(jnp.float32); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
                return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
            return jax.lax.scan(body, (th, 1e-2, cost(th)), None, length=20)[0][0]
        resid = lambda t, Ya, s: ((jax.vmap(lambda tt: tt[K]+tt[K+1]*M.decode(params['dec'], tt[:K], c, xa))(t)-Ya)**2).sum(1)*s**2
        @jax.jit
        def enc(P):
            Y, a, s = M.normalize(P); z = M.encode(pf['enc'][str(le)], Y.astype(jnp.float32)).astype(jnp.float64); t0 = jnp.concatenate([z, jnp.zeros((len(P), 1)), jnp.ones((len(P), 1))], 1)
            return t0, resid(t0, Y.reshape(len(P), -1), s)
        @jax.jit
        def fit(P, t0):
            Y, a, s = M.normalize(P); t = jax.vmap(fit1)(t0.astype(jnp.float32), Y[:, st//2::st, st//2::st].reshape(len(P), -1).astype(jnp.float32)).astype(jnp.float64)
            return resid(t, Y.reshape(len(P), -1), s)
        return enc, fit, {5: 32, 6: 128, 7: 512, 8: 2048}[l]
    fns = {l: make(l) for l in DL}; out = {}; t0 = time.time(); x = (np.arange(N)+.5)/N
    for case in CASES:
        b = np.load(f'{HARD}/{case}_nu0.00025.npz')['coefficients']; S = np.sin(np.pi*np.outer(x, np.arange(1, b.shape[-1]+1)))
        for k in range(1, 6):
            u = S@b[k]@S.T; E = (u**2).sum(); out[f'{case}|t{k}|energy'] = np.array(E)
            for l in PL: out[f'{case}|t{k}|L{l}|poly_p3'] = C.poly_resid(patches(u, l), 3)
            for l in DL:
                enc, fit, ch = fns[l]; P = patches(u, l); n = len(P); re = np.zeros(n); th = np.zeros((n, K+2))
                for a in range(0, n, ch): t_, r_ = enc(jnp.asarray(P[a:a+ch])); th[a:a+ch] = np.asarray(t_); re[a:a+ch] = np.asarray(r_)
                o = np.argsort(re); sel = np.sort(o[np.cumsum(re[o]) > 1e-8*E]); pad = (-len(sel)) % ch; idx = np.concatenate([sel, np.full(pad, sel[0])]) if len(sel) else sel; rd = re.copy()
                for a in range(0, len(idx), ch):
                    i = idx[a:a+ch]; d = np.asarray(fit(jnp.asarray(P[i]), jnp.asarray(th[i]))); rd[i] = np.where(np.isfinite(d), np.minimum(d, re[i]), re[i])
                out[f'{case}|t{k}|L{l}|dec_k8'] = rd; out[f'{case}|t{k}|L{l}|enc_k8'] = re
                print(f'{case} t{k} L{l}: p3 {100*np.sqrt(out[f"{case}|t{k}|L{l}|poly_p3"].sum()/E):.3f}%  encoder {100*np.sqrt(re.sum()/E):.3f}%  fitted {100*np.sqrt(rd.sum()/E):.3f}%  ({len(sel)} of {n} leaves fitted, {time.time()-t0:.0f}s)', flush=True)
        np.savez_compressed(f'{C.HERE}/out/lownu/leaf.npz', **out)
Z = dict(np.load(f'{C.HERE}/out/lownu/leaf.npz')); T = range(1, 6); COST = {'poly_p3': 16, 'dec_k8': 10}; LV = PL[::-1]

def tiling(c, k, options, lam):
    best = None
    for l in LV:
        n = 1 << l; cur = None if best is None else {a: v.reshape(n, 2, n, 2).sum((1, 3)) for a, v in best.items()}
        for r in options.get(l, []):
            new = dict(res=Z[f'{c}|t{k}|L{l}|{r}'].reshape(n, n), cost=np.full((n, n), float(COST[r])), nl=np.full((n, n), float(COST[r])*(r != 'poly_p3')))
            if cur is None: cur = new; continue
            take = new['res']+lam*new['cost'] < cur['res']+lam*cur['cost']; cur = {a: np.where(take, new[a], cur[a]) for a in cur}
        best = cur
    return best

def solve(c, k, options, tol):
    E = float(Z[f'{c}|t{k}|energy']); b0 = tiling(c, k, options, 0.); floor = float(np.sqrt(b0['res'].sum()/E))
    if b0['res'].sum() > tol**2*E: return None, floor
    lo, hi, found = -16., 4., b0
    for _ in range(36):
        mid = .5*(lo+hi); b = tiling(c, k, options, 10.**mid*E)
        if b['res'].sum() <= tol**2*E: found = b; lo = mid
        else: hi = mid
    return dict(unknowns=float(found['cost'].sum()), share=float(found['nl'].sum()/found['cost'].sum())), floor

variants = {'(i) polynomial p3 only (levels 3-9)': {l: ['poly_p3'] for l in PL}, '(ii) trained decoder k=8 only (levels 5-8)': {l: ['dec_k8'] for l in DL},
            '(iii) mix: decoder (levels 5-8) or polynomial p3 (levels 3-9), per leaf': {l: ['poly_p3']+(['dec_k8'] if l in DL else []) for l in PL}}
res = dict(uniform={c: {r: {l: max(float(np.sqrt(Z[f'{c}|t{k}|L{l}|{r}'].sum()/Z[f'{c}|t{k}|energy'])) for k in T) for l in PL if f'{c}|t1|L{l}|{r}' in Z} for r in ['poly_p3', 'dec_k8', 'enc_k8']} for c in CASES}, adaptive={})
for c in CASES:
    res['adaptive'][c] = {}
    for v, opt in variants.items():
        res['adaptive'][c][v] = {}
        for tol in [.03, .01, .003]:
            rows = [solve(c, k, opt, tol) for k in T]; d = dict(floor=max(f for _, f in rows), reached=all(r is not None for r, _ in rows))
            if d['reached']:
                d.update(unknowns=max(r['unknowns'] for r, _ in rows), nonlinear_share=float(np.mean([r['share'] for r, _ in rows])))
                for cap in sorted(opt):
                    rc = [solve(c, k, {l: o for l, o in opt.items() if l <= cap}, tol)[0] for k in T]
                    if all(r is not None for r in rc): d.update(cap=cap, cap_unknowns=max(r['unknowns'] for r in rc)); break
            res['adaptive'][c][v][str(tol)] = d; print(c, v, tol, d, flush=True)
json.dump(res, open(f'{C.HERE}/out/lownu/stage0_lownu.json', 'w'), indent=1)
