"""Train the shared patch decoder + per-level encoders as an autoencoder on training-case leaves (levels 3-6 together).

usage: train.py K STEPS [BATCH]      -> out/model_k{K}.pkl, out/train_k{K}.json
Training runs in SINGLE precision (double is ~10x slower on this GPU: 320 vs 35 ms per step); the saved weights are used in
double precision everywhere else (fits, scoring). Loss: weighted mean squared error of the normalized leaf, at 256 random pixels per leaf; weight = clip(s/s_max, .05, 1).
5% of the training CASES are held aside as a validation split for monitoring (the development cases are never read here).
"""
import sys, json, time, pickle
import numpy as np, jax, jax.numpy as jnp, optax
jax.config.update('jax_enable_x64', True)
import common as C, model as M

K = int(sys.argv[1]); STEPS = int(sys.argv[2]); B = int(sys.argv[3]) if len(sys.argv) > 3 else 192; NP = 256; DT = jnp.float32
rng = np.random.default_rng(K); data = {}; val = {}
nfiles = len(C.train_files()); vfiles = np.random.default_rng(123).choice(nfiles, nfiles//20, replace=False)
for l in C.LEVELS:
    P = np.load(f'{C.HERE}/data/train_L{l}.npy', mmap_mode='r'); r = np.load(f'{C.HERE}/data/rel_L{l}.npy'); s = np.load(f'{C.HERE}/data/src_L{l}.npy')
    P = np.asarray(P); isv = np.isin(s, vfiles); data[l] = (P[~isv], r[~isv]); iv = np.flatnonzero(isv)[:2048]; val[l] = (P[iv], r[iv])
    print('level', l, 'train', len(data[l][0]), 'val', len(iv), flush=True)
cf = {l: float(M.cfeat(l)) for l in C.LEVELS}


def batch_loss(params, l, P, w, key, augment):
    """P (B, m, m) raw leaves."""
    m = P.shape[-1]; k1, k2, k3 = jax.random.split(key, 3)
    if augment:
        P = jnp.where(jax.random.bernoulli(k2), jnp.swapaxes(P, 1, 2), P)            # x <-> y symmetry of the equation
        P = jnp.where(jax.random.bernoulli(k3), -P[:, ::-1, ::-1], P)                 # u(x, y) -> -u(1-x, 1-y) symmetry
    Y, a, s = M.normalize(P); z = M.encode(params['enc'][str(l)], Y)
    idx = jax.random.randint(k1, (P.shape[0], NP), 0, m*m); xi = jnp.stack([(idx//m+.5)/m, (idx % m+.5)/m], -1).astype(P.dtype)
    y = jnp.take_along_axis(Y.reshape(P.shape[0], -1), idx, 1)
    g = jax.vmap(lambda zz, xx: M.decode(params['dec'], zz, cf[l], xx))(z, xi)
    e = ((g-y)**2).mean(1)
    return (w*e).sum()/w.sum(), e.mean()


def loss(params, batches, key, augment=True):
    ks = jax.random.split(key, len(C.LEVELS)); tot = 0.; per = []
    for kk, l in zip(ks, C.LEVELS):
        a, b = batch_loss(params, l, batches[l][0], batches[l][1], kk, augment); tot += a; per.append(b)
    return tot/len(C.LEVELS), jnp.stack(per)


sched = optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 500, STEPS, 1e-5)
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
params = jax.tree_util.tree_map(lambda x: x.astype(DT), M.init(jax.random.PRNGKey(K), K)); state = opt.init(params)


@jax.jit
def step(params, state, batches, key):
    (lv, per), g = jax.value_and_grad(loss, has_aux=True)(params, batches, key)
    up, state = opt.update(g, state); return optax.apply_updates(params, up), state, lv, per


vloss = jax.jit(lambda p, b, k: loss(p, b, k, False))
def get(d, n=None):
    out = {}
    for l in C.LEVELS:
        P, r = d[l]; i = rng.integers(0, len(P), n) if n else slice(None)
        out[l] = (jnp.asarray(P[i], DT), jnp.asarray(np.clip(r[i], .05, 1), DT))
    return out


key = jax.random.PRNGKey(1000+K); t0 = time.time(); log = []; run = None
vb = {l: (jnp.asarray(val[l][0][:512], DT), jnp.asarray(np.clip(val[l][1][:512], .05, 1), DT)) for l in C.LEVELS}
for it in range(STEPS+1):
    key, sk = jax.random.split(key); params, state, lv, per = step(params, state, get(data, B), sk)
    run = np.asarray(per) if run is None else .98*run+.02*np.asarray(per)
    if it % 2000 == 0 or it == STEPS:
        _, vp = vloss(params, vb, jax.random.PRNGKey(0)); vp = np.asarray(vp)
        log.append(dict(step=it, minutes=(time.time()-t0)/60, train_nmse=run.tolist(), val_nmse=vp.tolist()))
        print(f'{it:6d} {(time.time()-t0)/60:5.1f}min  train rms/level {np.sqrt(run).round(4)}  val rms/level {np.sqrt(vp).round(4)}', flush=True)
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(f'{C.HERE}/out/model_k{K}.pkl', 'wb'))
        json.dump(dict(k=K, steps=STEPS, batch_per_level=B, points_per_leaf=NP, train_leaves={l: len(data[l][0]) for l in C.LEVELS},
                       train_cases=nfiles-len(vfiles), val_cases=len(vfiles), minutes=(time.time()-t0)/60, log=log,
                       n_params=int(sum(x.size for x in jax.tree_util.tree_leaves(params))), n_decoder_params=int(sum(x.size for x in jax.tree_util.tree_leaves(params['dec'])))),
                  open(f'{C.HERE}/out/train_k{K}.json', 'w'), indent=1)
