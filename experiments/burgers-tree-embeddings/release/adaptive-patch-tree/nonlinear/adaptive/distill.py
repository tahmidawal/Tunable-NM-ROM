"""Distil the k = 8 decoder into a narrower coordinate network with the same interface (hypernetwork (z, c) -> first-layer weights and
layer scalings; same latents, same encoders).

usage: distill.py NAME H1 H HT STEPS      -> out/student_NAME.pkl (dict(dec=student, enc=teacher encoders)), out/distill_NAME.json

The student is trained to reproduce the teacher's VALUE and SPATIAL GRADIENT at random points of TRAINING-case leaves only
(nonlinear/data/train_L*.npy, built by build_data.py from common.train_files(); 5% of the training cases held aside for monitoring,
the same split as train.py). The latents are the teacher encoder's, half of them perturbed (the solver's latents leave the
encoder's distribution). Development and test cases are never read. Single precision, as the teacher's training.
"""
import sys, os, json, time, pickle
import numpy as np, jax, jax.numpy as jnp, optax
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import common as C, model as M, smodel as SM

name, H1, H, HT, STEPS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); B = 96; NP = 192; K = 8; DT = jnp.float32
teacher = jax.tree_util.tree_map(lambda x: jnp.asarray(x, DT), pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')))
nfiles = len(C.train_files()); vfiles = np.random.default_rng(123).choice(nfiles, nfiles//20, replace=False); rng = np.random.default_rng(7); data = {}; val = {}
for l in C.LEVELS:
    P = np.load(f'{C.HERE}/data/train_L{l}.npy', mmap_mode='r'); s = np.load(f'{C.HERE}/data/src_L{l}.npy'); isv = np.isin(s, vfiles); data[l] = (P, np.flatnonzero(~isv)); val[l] = np.asarray(P[np.sort(np.flatnonzero(isv)[:256])])
cf = {l: float(M.cfeat(l)) for l in C.LEVELS}
M.H1, M.H, M.HT = H1, H, HT; student = jax.tree_util.tree_map(lambda x: x.astype(DT), M.init_decoder(jax.random.PRNGKey(11), K)); M.H1, M.H, M.HT = 48, 128, 256
vgrad = lambda dec, z, c, xi: jax.vmap(jax.value_and_grad(lambda x: SM.point(dec, SM.hyper(dec, z, c), x)))(xi)


def loss(student, batches, key, noise=True):
    tot = 0.; ev = []; eg = []
    for kk, l in zip(jax.random.split(key, len(C.LEVELS)), C.LEVELS):
        k1, k2, k3 = jax.random.split(kk, 3); Y = M.normalize(batches[l])[0]; z = M.encode(teacher['enc'][str(l)], Y)
        if noise: z = z+jax.random.normal(k2, z.shape, DT)*jnp.where(jax.random.bernoulli(k3, .5, (z.shape[0], 1)), .5, 0.)
        xi = jax.random.uniform(k1, (z.shape[0], NP, 2), DT); xi = jnp.where(jax.random.bernoulli(k3, .1, xi.shape), jnp.round(xi), xi)   # some points on the faces
        gt, dt_ = jax.vmap(lambda zz, xx: vgrad(teacher['dec'], zz, cf[l], xx))(z, xi); gs, ds = jax.vmap(lambda zz, xx: vgrad(student, zz, cf[l], xx))(z, xi)
        a = ((gs-gt)**2).mean()/((gt-gt.mean(1, keepdims=True))**2).mean(); b = ((ds-dt_)**2).mean()/(dt_**2).mean(); tot += a+b; ev.append(a); eg.append(b)
    return tot/len(C.LEVELS), (jnp.stack(ev), jnp.stack(eg))


sched = optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 500, STEPS, 1e-5); opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched)); state = opt.init(student)


@jax.jit
def step(student, state, batches, key):
    (lv, aux), g = jax.value_and_grad(loss, has_aux=True)(student, batches, key); up, state = opt.update(g, state); return optax.apply_updates(student, up), state, lv, aux


vloss = jax.jit(lambda s, b, k: loss(s, b, k, False)[1]); vb = {l: jnp.asarray(val[l], DT) for l in C.LEVELS}
def get():
    out = {}
    for l in C.LEVELS:
        P, ok = data[l]; i = np.sort(ok[rng.integers(0, len(ok), B)]); out[l] = jnp.asarray(P[i], DT)
    return out


key = jax.random.PRNGKey(5); t0 = time.time(); log = []; os.makedirs(f'{HERE}/out', exist_ok=True)
for it in range(STEPS+1):
    key, sk = jax.random.split(key); student, state, lv, aux = step(student, state, get(), sk)
    if it % 2000 == 0 or it == STEPS:
        ev, eg = (np.sqrt(np.asarray(o)) for o in vloss(student, vb, jax.random.PRNGKey(0)))
        log.append(dict(step=it, minutes=(time.time()-t0)/60, val_relative_value_error_by_level=ev.tolist(), val_relative_gradient_error_by_level=eg.tolist()))
        print(f'{it:6d} {(time.time()-t0)/60:5.1f}min  val rel value err/level {ev.round(4)}  rel gradient err/level {eg.round(4)}', flush=True)
        pickle.dump(dict(dec=jax.tree_util.tree_map(np.asarray, student), enc=jax.tree_util.tree_map(np.asarray, teacher['enc'])), open(f'{HERE}/out/student_{name}.pkl', 'wb'))
        json.dump(dict(name=name, H1=H1, H=H, HT=HT, steps=STEPS, batch_per_level=B, points_per_leaf=NP, minutes=(time.time()-t0)/60, log=log, teacher=dict(H1=48, H=128, HT=256),
                       n_decoder_params=int(sum(x.size for x in jax.tree_util.tree_leaves(student))), n_teacher_decoder_params=int(sum(x.size for x in jax.tree_util.tree_leaves(teacher['dec'])))), open(f'{HERE}/out/distill_{name}.json', 'w'), indent=1)
