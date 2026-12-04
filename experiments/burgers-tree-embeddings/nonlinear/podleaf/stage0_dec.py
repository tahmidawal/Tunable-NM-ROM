"""Stage 0, decoder side: reconstruction error of the trained k = 8 decoder on training-distribution leaves (one short GPU run).

Per level 3..6: 2048 leaves of the 25 validation cases (never used to fit either model's weights or modes) and 2048 random training
leaves. Per leaf, as nonlinear/evaluate.py: encoder guess, then a Levenberg-Marquardt fit of (z, a, s) (20 iterations, network in
single precision, every second pixel at level 3); the residual is measured on all pixels in double precision and stored as a share
of the leaf's variance. Writes out/stage0_dec.npz (with the leaf indices, which stage0.py reuses for the POD bases).
"""
import pickle, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import podcommon as PC
import model as M
C = PC.C; K = 8; ITERS = 20; FT = jnp.float32; NS = 2048
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb'))); pfit = jax.tree_util.tree_map(lambda x: x.astype(FT), params['dec'])


def grid(m, st=1):
    x = (np.arange(m)+.5)/m; x = x[st//2::st]; X, Y = np.meshgrid(x, x, indexing='ij'); return jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1))


def make(l):
    m = C.N >> l; st = 2 if l == 3 else 1; xf = grid(m, st).astype(FT); xa = grid(m); c = float(M.cfeat(l))
    def model(p, th, x): return th[K]+th[K+1]*M.decode(p, th[:K], c, x)
    def fit1(th, y):
        res = lambda t: model(pfit, t, xf)-y; cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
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
        th = jax.vmap(fit1)(th0.astype(FT), Yf.astype(FT)).astype(jnp.float64); r = lambda t: ((jax.vmap(lambda tt: model(params['dec'], tt, xa))(t)-Ya)**2).mean(1)
        return r(th0), r(th)
    return run


out = {}; t0 = time.time(); chunk = {3: 32, 4: 128, 5: 256, 6: 512}
for l in C.LEVELS:
    P, w, isv = PC.train_split(l); run = make(l); iv = np.flatnonzero(isv)[:NS]; it = np.sort(np.random.default_rng(7+l).choice(np.flatnonzero(~isv), NS, replace=False))
    for name, idx in (('val', iv), ('train', it)):
        e = np.zeros(len(idx)); d = np.zeros(len(idx))
        for a in range(0, len(idx), chunk[l]):
            i = idx[a:a+chunk[l]]; pad = chunk[l]-len(i); Pb = np.asarray(P[np.concatenate([i, np.full(pad, i[0])])], np.float64); ee, dd = run(jnp.asarray(Pb)); ee = np.asarray(ee)[:len(i)]; dd = np.asarray(dd)[:len(i)]
            e[a:a+len(i)] = ee; d[a:a+len(i)] = np.where(np.isfinite(dd), np.minimum(dd, ee), ee)
        out[f'{name}|L{l}|idx'] = idx; out[f'{name}|L{l}|w'] = w[idx]; out[f'{name}|L{l}|enc'] = e; out[f'{name}|L{l}|dec'] = d
        print(f'level {l} {name}: {len(idx)} leaves, unexplained share of leaf variance: encoder {e.mean():.3e}, fitted {d.mean():.3e} (weighted {(w[idx]*d).sum()/w[idx].sum():.3e})  {time.time()-t0:.0f}s', flush=True)
np.savez_compressed(f'{PC.HERE}/out/stage0_dec.npz', **out)
