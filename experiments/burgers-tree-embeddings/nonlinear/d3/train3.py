"""Stage B (cluster driver): train the shared 3D decoder + per-level encoders as an autoencoder on training leaves (levels 2-5).

  python train3.py --out DIR --k 8 [--H1 48 --H 128 --HT 256] [--steps 60000] [--minutes 100] [--tag NAME]

Single-precision training (the weights are used in double precision for fits and scoring). Loss: weighted mean squared error of the
normalized leaf at NP random voxels per leaf; weight = clip(s/s_max, .05, 1). Augmentation by the symmetries of the equation:
any permutation of the axes (one per batch), and u(x) -> -u(1 - x) (per leaf).
5% of the training CASES are a validation split for monitoring. The development cases are never read here.
If the measured speed would not finish `steps` within `minutes`, the number of steps is reduced before the schedule is built.
"""
import argparse, itertools, json, os, pickle, time
import numpy as np, jax, jax.numpy as jnp, optax
import common3 as C, model3 as M

BATCH = {2: 96, 3: 96, 4: 192, 5: 256}; NP = 512; DT = jnp.float32; PERMS = list(itertools.permutations(range(3)))


def val_cases(count):
    return np.random.default_rng(123).choice(count, max(1, count//20), replace=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--k', type=int, default=8); ap.add_argument('--steps', type=int, default=60000); ap.add_argument('--minutes', type=float, default=100.)
    for w in M.DEFAULT: ap.add_argument(f'--{w}', type=int, default=M.DEFAULT[w])
    ap.add_argument('--tag'); ap.add_argument('--data', default=C.DATA); ap.add_argument('--batchscale', type=float, default=1.); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg = dict(k=a.k, H1=a.H1, H=a.H, HT=a.HT); tag = a.tag or f'k{a.k}'; t00 = time.time()
    data = {}; val = {}; sizes = {}; ncase = 0
    for l in C.LEVELS:
        Pq = np.load(f'{a.data}/train_L{l}.npy'); r = np.load(f'{a.data}/rel_L{l}.npy'); s = np.load(f'{a.data}/src_L{l}.npy'); ncase = max(ncase, int(s.max())+1); sizes[l] = Pq.shape[-1]
        data[l] = (Pq, r, s)
    vc = val_cases(ncase)
    for l in C.LEVELS:
        Pq, r, s = data[l]; isv = np.isin(s, vc); iv = np.flatnonzero(isv)[:{2: 256, 3: 256}.get(l, 512)]
        val[l] = (jnp.asarray(Pq[iv], DT), jnp.asarray(np.clip(r[iv], .05, 1), DT)); data[l] = (jnp.asarray(Pq[~isv]), jnp.asarray(np.clip(r[~isv], .05, 1), DT))        # training leaves live on the GPU
        print('level', l, 'train', len(data[l][0]), 'val', len(iv), 'voxels across', sizes[l], flush=True)
    cf = {l: float(C.cfeat(l)) for l in C.LEVELS}; B = {l: max(2, int(BATCH[l]*a.batchscale)) for l in C.LEVELS}

    def batch_loss(params, l, Pq, w, key, augment):
        m = Pq.shape[-1]; k1, k2, k3 = jax.random.split(key, 3)
        if augment:
            Pq = jax.lax.switch(jax.random.randint(k2, (), 0, 6), [lambda x, p=p: jnp.transpose(x, (0,)+tuple(1+i for i in p)) for p in PERMS], Pq)
            Pq = jnp.where(jax.random.bernoulli(k3, .5, (Pq.shape[0], 1, 1, 1)), -Pq[:, ::-1, ::-1, ::-1], Pq)
        Y, _, _ = M.normalize(Pq); z = M.encode(params['enc'][str(l)], Y)
        idx = jax.random.randint(k1, (Pq.shape[0], NP), 0, m**3); xi = jnp.stack([(idx//(m*m)+.5)/m, ((idx//m) % m+.5)/m, (idx % m+.5)/m], -1).astype(Pq.dtype)
        y = jnp.take_along_axis(Y.reshape(Pq.shape[0], -1), idx, 1)
        g = jax.vmap(lambda zz, xx: M.decode(params['dec'], zz, cf[l], xx))(z, xi); e = ((g-y)**2).mean(1)
        return (w*e).sum()/w.sum(), e.mean()

    def loss(params, key, augment=True, batches=None):
        ks = jax.random.split(key, 2*len(C.LEVELS)); tot = 0.; per = []
        for j, l in enumerate(C.LEVELS):
            if batches is None:
                i = jax.random.randint(ks[2*j], (B[l],), 0, data[l][0].shape[0]); Pq, w = data[l][0][i].astype(DT), data[l][1][i]
            else: Pq, w = batches[l]
            x, y = batch_loss(params, l, Pq, w, ks[2*j+1], augment); tot += x; per.append(y)
        return tot/len(C.LEVELS), jnp.stack(per)

    def make(steps):
        sched = optax.warmup_cosine_decay_schedule(1e-5, 1e-3, min(500, steps//10), steps, 1e-5); opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
        @jax.jit
        def step(params, state, key):
            (lv, per), g = jax.value_and_grad(loss, has_aux=True)(params, key); up, state = opt.update(g, state); return optax.apply_updates(params, up), state, lv, per
        return opt, step

    p0 = jax.tree_util.tree_map(lambda x: x.astype(DT), M.init(jax.random.PRNGKey(a.k), cfg, sizes))
    opt, step = make(1000); st = opt.init(p0); key = jax.random.PRNGKey(7); q = p0                       # speed probe (discarded)
    for i in range(25):
        if i == 5: jax.block_until_ready(q); t1 = time.time()
        key, sk = jax.random.split(key); q, st, _, _ = step(q, st, sk)
    jax.block_until_ready(q); rate = 20/(time.time()-t1); left = a.minutes*60-(time.time()-t00)-240
    STEPS = int(min(a.steps, .95*left*rate)); print(f'{rate:.1f} steps/s; training {STEPS} steps (asked {a.steps})', flush=True)
    opt, step = make(STEPS); params = p0; state = opt.init(params); vloss = jax.jit(lambda p, k: loss(p, k, False, val))
    key = jax.random.PRNGKey(1000+a.k); t0 = time.time(); log = []; run = None; nd = lambda t: int(sum(x.size for x in jax.tree_util.tree_leaves(t)))
    for it in range(STEPS+1):
        key, sk = jax.random.split(key); params, state, lv, per = step(params, state, sk)
        if it % 50 == 0: run = np.asarray(per) if run is None else .9*run+.1*np.asarray(per)
        if it % 2000 == 0 or it == STEPS:
            _, vp = vloss(params, jax.random.PRNGKey(0)); vp = np.asarray(vp)
            log.append(dict(step=it, minutes=(time.time()-t0)/60, train_nmse=run.tolist(), val_nmse=vp.tolist()))
            print(f'{it:6d} {(time.time()-t0)/60:5.1f}min  train rms/level {np.sqrt(run).round(4)}  val rms/level {np.sqrt(vp).round(4)}', flush=True)
            pickle.dump(dict(cfg=cfg, sizes=sizes, params=jax.tree_util.tree_map(np.asarray, params)), open(f'{a.out}/model_{tag}.pkl', 'wb'))
            json.dump(dict(tag=tag, cfg=cfg, steps=STEPS, steps_asked=a.steps, steps_per_second=rate, batch_per_level=B, points_per_leaf=NP, train_leaves={l: int(data[l][0].shape[0]) for l in C.LEVELS},
                           train_cases=int(ncase-len(vc)), val_cases=int(len(vc)), minutes=(time.time()-t0)/60, log=log, n_params=nd(params), n_decoder_params=nd(params['dec']),
                           gpu=str(jax.devices()[0].device_kind), job=os.environ.get('SLURM_JOB_ID'), commit=os.environ.get('SOURCE_COMMIT')), open(f'{a.out}/train_{tag}.json', 'w'), indent=1)
