"""Fit the trained decoder leaf by leaf on uniform tilings (levels 3-6) of held-out development fields and of 8 training cases.

usage: evaluate.py K   -> out/leaf_dec_k{K}.npz (per-leaf squared residuals; 'enc' = encoder guess only, 'dec' = after fitting)
Per leaf the unknowns are (z, a, s): k + 2 numbers. Fit = Levenberg-Marquardt on all leaf pixels (every second pixel at level 3)
started from the encoder guess (network evaluations inside the fit in single precision for speed, the small normal equations and
the final residual in double precision; FIT64=1 runs the whole fit in double), which is what a solver would have to do when it projects a field onto a decoder leaf.
The residual is always measured on all pixels of the leaf. The flattest leaves, which together would add at most 0.001% error if each were
replaced by its mean, are not fitted: they are scored as a constant (and still charged k + 2 numbers).
"""
import os, sys, json, time, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, model as M

K = int(sys.argv[1]); ITERS = 20; QUICK = bool(os.environ.get('QUICK')); FT = jnp.float64 if os.environ.get('FIT64') else jnp.float32
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), pickle.load(open(f'{C.HERE}/out/model_k{K}.pkl', 'rb')))


pfit = jax.tree_util.tree_map(lambda x: x.astype(FT), params['dec'])


def grid(m, st=1):
    x = (np.arange(m)+.5)/m; x = x[st//2::st]; X, Y = np.meshgrid(x, x, indexing='ij'); return jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1))


def make(l):
    m = C.N >> l; st = 2 if l == 3 else 1; xf = grid(m, st).astype(FT); xa = grid(m); c = float(M.cfeat(l))
    def model(p, th, x): return th[K]+th[K+1]*M.decode(p, th[:K], c, x)
    def fit1(th, y):
        res = lambda t: model(pfit, t, xf)-y
        cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
        def body(carry, _):
            t, lam, f = carry; r = res(t).astype(jnp.float64); J = jax.jacfwd(res)(t).astype(jnp.float64); A = J.T@J; g = J.T@r
            d = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -g); tn = t+d.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
            return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
        (t, _, _), _ = jax.lax.scan(body, (th, 1e-2, cost(th)), None, length=ITERS)
        return t
    @jax.jit
    def run(P):
        Y, a, s = M.normalize(P); z = M.encode(params['enc'][str(l)], Y); th0 = jnp.concatenate([z, jnp.zeros((len(P), 1)), jnp.ones((len(P), 1))], 1)
        Yf = Y[:, st//2::st, st//2::st].reshape(len(P), -1); Ya = Y.reshape(len(P), -1)
        th = jax.vmap(fit1)(th0.astype(FT), Yf.astype(FT)).astype(jnp.float64); r = lambda t: ((jax.vmap(lambda tt: model(params['dec'], tt, xa))(t)-Ya)**2).sum(1)*s**2
        return r(th0), r(th), th
    return run


runs = {l: make(l) for l in C.LEVELS}; chunk = {3: 32, 4: 128, 5: 256, 6: 512}; out = {}; t0 = time.time()
sets = C.eval_sets(); keep = [c for c in sets if sets[c][0] == 'dev']+([] if os.environ.get('DEVONLY') else [c for c in sets if sets[c][0] == 'train'][:4])
for name in keep:
    split, fields = sets[name]
    for k, u in enumerate(fields, 1):
        if QUICK and (name != 'devB_pulse' or k != 3): continue
        for l in C.LEVELS:
            P = C.patches(u, l); v = P.var((1, 2)); o = np.argsort(v); act = np.sort(o[np.cumsum(v[o]) > 1e-10*(u**2).mean()*len(v)]); pad = (-len(act)) % chunk[l]; idx = np.concatenate([act, np.full(pad, act[0])])
            re = np.zeros(len(P)); rd = np.zeros(len(P)); lat = np.zeros((len(P), K+2))
            flat = ((P-P.mean((1, 2), keepdims=True))**2).sum((1, 2)); re[:] = flat; rd[:] = flat               # skipped leaves: constant only
            for a in range(0, len(idx), chunk[l]):
                i = idx[a:a+chunk[l]]; e, d, th = runs[l](jnp.asarray(P[i])); e = np.asarray(e); d = np.asarray(d)
                re[i] = e; rd[i] = np.where(np.isfinite(d), np.minimum(d, e), e); lat[i] = np.asarray(th)
            out[f'{name}|t{k}|L{l}|enc_k{K}'] = re; out[f'{name}|t{k}|L{l}|dec_k{K}'] = rd; out[f'{name}|t{k}|L{l}|lat_k{K}'] = lat.astype(np.float32)
            E = (u**2).sum(); print(f'{name:18s} {split:5s} t{k} L{l} k={K}: encoder {100*np.sqrt(re.sum()/E):7.3f}%  fitted {100*np.sqrt(rd.sum()/E):7.3f}%  ({len(act)} leaves fitted, {time.time()-t0:.0f}s)', flush=True)
np.savez_compressed(f'{C.HERE}/out/leaf_dec_k{K}{"_quick" if QUICK else ""}.npz', **out)
