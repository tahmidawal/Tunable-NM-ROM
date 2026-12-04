"""Train the shared velocity decoder + per-level encoders as an autoencoder on training-flow leaves (levels 2-5 together). Cluster driver.

  python job_train.py --out DIR --k 8 --steps 60000 [--batch 192 --H 128 --H1 48 --tag k8]

As nonlinear/train.py: single precision; loss = weighted mean squared error of the normalized leaf at 256 random samples per leaf, weight
clip(s/s_max, .05, 1); random symmetry of the square per leaf. Validation = leaves of the 16 validation flows (monitoring only).
The development cases are never read here. Writes DIR/model_{tag}.pkl, DIR/train_{tag}.json and a copy of the weights under SHARED/models/.
"""
import argparse, json, os, pickle, shutil, time
import numpy as np, jax, jax.numpy as jnp, optax
import nscommon as C, nsmodel as M

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--k', type=int, default=8); ap.add_argument('--steps', type=int, default=60000)
ap.add_argument('--batch', type=int, default=192); ap.add_argument('--H', type=int, default=128); ap.add_argument('--H1', type=int, default=48); ap.add_argument('--HT', type=int, default=256)
ap.add_argument('--tag', default=None); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--max-minutes', type=float, default=220); a = ap.parse_args()
K, STEPS, B, NP, DT = a.k, a.steps, a.batch, 256, jnp.float32; tag = a.tag or f'k{K}'; os.makedirs(a.out, exist_ok=True); src = f'{C.SHARED}/data'
rng = np.random.default_rng(K); data = {}; val = {}
for l in C.LEVELS:
    for split, d in (('train', data), ('val', val)):
        P = np.load(f'{src}/{split}_L{l}.npy'); r = np.load(f'{src}/rel_{split}_L{l}.npy'); nu = np.load(f'{src}/nu_{split}_L{l}.npy')
        d[l] = (P, np.clip(r, .05, 1).astype(np.float32), C.cfeat(l, nu.astype(np.float64)).astype(np.float32))
    print('level', l, 'train', len(data[l][0]), 'val', len(val[l][0]), 'c range', data[l][2].min(), data[l][2].max(), flush=True)


def batch_loss(params, l, P, w, c, key, aug):
    k1, k2 = jax.random.split(key); m = P.shape[1]
    if aug: P = M.augment(P, k2)
    Y, _, _ = M.normalize(P); z = M.encode(params['enc'][str(l)], Y, c)
    idx = jax.random.randint(k1, (P.shape[0], NP), 0, m*m); xi = jnp.stack([(idx//m+.5)/m, (idx % m+.5)/m], -1).astype(P.dtype)
    y = jnp.take_along_axis(Y.reshape(P.shape[0], m*m, 2), idx[..., None], 1)
    g = jax.vmap(lambda zz, cc, xx: M.decode(params['dec'], zz, cc, xx))(z, c, xi)
    e = ((g-y)**2).mean((1, 2))
    return (w*e).sum()/w.sum(), e.mean()


def loss(params, batches, key, aug=True):
    ks = jax.random.split(key, len(C.LEVELS)); tot = 0.; per = []
    for kk, l in zip(ks, C.LEVELS):
        x, y = batch_loss(params, l, *batches[l], kk, aug); tot += x; per.append(y)
    return tot/len(C.LEVELS), jnp.stack(per)


sched = optax.warmup_cosine_decay_schedule(1e-5, a.lr, 500, STEPS, 1e-5); opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
params = jax.tree_util.tree_map(lambda x: x.astype(DT), M.init(jax.random.PRNGKey(K), K, C.LEVELS, C.PX, H=a.H, H1=a.H1, HT=a.HT)); state = opt.init(params)


@jax.jit
def step(params, state, batches, key):
    (lv, per), g = jax.value_and_grad(loss, has_aux=True)(params, batches, key)
    up, state = opt.update(g, state); return optax.apply_updates(params, up), state, lv, per


vloss = jax.jit(lambda p, b, k: loss(p, b, k, False))
def get(d, n=None):
    out = {}
    for l in C.LEVELS:
        P, r, c = d[l]; i = np.sort(rng.integers(0, len(P), n)) if n else slice(0, 512)
        out[l] = (jnp.asarray(P[i], DT), jnp.asarray(r[i], DT), jnp.asarray(c[i], DT))
    return out


key = jax.random.PRNGKey(1000+K); t0 = time.time(); log = []; run = None; vb = get(val); nd = lambda t: int(sum(x.size for x in jax.tree_util.tree_leaves(t)))
for it in range(STEPS+1):
    key, sk = jax.random.split(key); params, state, lv, per = step(params, state, get(data, B), sk)
    run = np.asarray(per) if run is None else .98*run+.02*np.asarray(per); stop = (time.time()-t0)/60 > a.max_minutes
    if it % 2000 == 0 or it == STEPS or stop:
        _, vp = vloss(params, vb, jax.random.PRNGKey(0)); vp = np.asarray(vp)
        log.append(dict(step=it, minutes=(time.time()-t0)/60, train_nmse=run.tolist(), val_nmse=vp.tolist()))
        print(f'{it:6d} {(time.time()-t0)/60:5.1f}min  train rms/level {np.sqrt(run).round(4)}  val rms/level {np.sqrt(vp).round(4)}', flush=True)
        pickle.dump(dict(params=jax.tree_util.tree_map(np.asarray, params), k=K, levels=C.LEVELS, px=C.PX, arch=dict(H=a.H, H1=a.H1, HT=a.HT)), open(f'{a.out}/model_{tag}.pkl', 'wb'))
        json.dump(dict(tag=tag, k=K, steps=STEPS, steps_done=it, stopped_by_time_limit=bool(stop and it < STEPS), batch_per_level=B, points_per_leaf=NP, arch=dict(H=a.H, H1=a.H1, HT=a.HT),
                       train_leaves={l: len(data[l][0]) for l in C.LEVELS}, val_leaves={l: len(val[l][0]) for l in C.LEVELS}, minutes=(time.time()-t0)/60, log=log, device=str(jax.devices()[0]),
                       job=os.environ.get('SLURM_JOB_ID'), commit=os.environ.get('SOURCE_COMMIT'), n_params=nd(params), n_decoder_params=nd(params['dec'])), open(f'{a.out}/train_{tag}.json', 'w'), indent=1)
    if stop: break
os.makedirs(f'{C.SHARED}/models', exist_ok=True); shutil.copy(f'{a.out}/model_{tag}.pkl', f'{C.SHARED}/models/model_{tag}.pkl'); print('done', flush=True)
