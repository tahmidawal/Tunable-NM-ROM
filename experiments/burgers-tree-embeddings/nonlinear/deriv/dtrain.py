"""Train the shared leaf decoder with a derivative-aware (Sobolev-type) loss. Cluster driver.

  python dtrain.py --out DIR --name RUN [--wg 1 --wl 0.1 --wt 0] [--h1 48 --hid 128] [--steps 40000] [--minutes 215]

Same as nonlinear/train.py in everything but the loss and where the targets come from: same training cases, levels 3-6, same
selected leaves and per-leaf weights, same 5% validation cases, same initial weights (seed K), optimiser, schedule, 40,000 steps,
192 leaves per level and 256 points per leaf per step, single precision. Targets are exact (ddata.py): the encoder sees the
native-resolution pixel leaf; the loss is evaluated on a jittered 16 x 16 tensor grid of points inside each leaf.

Per leaf, with y = (u - a)/s the normalised leaf (a, s = pixel mean and standard deviation), xi in [0,1]^2 the leaf coordinate
(so d/dxi = h d/dx: the leaf width h scales every derivative), g the decoder output and <.> the mean over the leaf's points:

  e_v = <(g - y)^2>                                                   (the old loss)
  e_g = <|grad_xi g - grad_xi y|^2> / <|grad_xi y|^2>                 relative gradient error
  e_l = <(Lap_xi g - Lap_xi y)^2> / (<(Lap_xi y)^2> + <|grad_xi y|^2>) relative Laplacian error (the gradient term is a floor for leaves with no curvature)
  e_t = |r - Pi r|^2 / |r|^2,  r = -u (u_x + u_y) + nu Lap u  the true time rate, Pi = projection on span{dg/dz_1..8, 1, g} at the points
  loss = sum_leaves w (e_v + wg e_g + wl e_l + wt e_t) / sum w,  w = clip(s / s_max, .05, 1)  (as before), averaged over the four levels.

State is checkpointed every 2000 steps under $PTB_SHARED/dv/RUN and a resubmission with the same --name resumes.
Writes DIR/model.pkl (also $PTB_SHARED/dv/RUN/model.pkl) and DIR/train.json.
"""
import sys, os, json, time, pickle, argparse
import numpy as np, jax, jax.numpy as jnp, optax
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ddata as DD, dmodel as DM
from ddata import C
M = DM.M

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--wg', type=float, default=0.); ap.add_argument('--wl', type=float, default=0.); ap.add_argument('--wt', type=float, default=0.)
ap.add_argument('--h1', type=int, default=48); ap.add_argument('--hid', type=int, default=128); ap.add_argument('--steps', type=int, default=40000); ap.add_argument('--batch', type=int, default=192)
ap.add_argument('--minutes', type=float, default=215.); ap.add_argument('--k', type=int, default=8); ap.add_argument('--share', default=os.environ.get('PTB_SHARED', '')+'/dv'); ap.add_argument('--every', type=int, default=2000); ap.add_argument('--maxfid', type=int, default=0, help='tests only: use the first N fields')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); K, STEPS, B, NS, DT = a.k, a.steps, a.batch, 16, jnp.float32; T0 = time.time()
rd = f'{a.share}/{a.name}'; os.makedirs(rd, exist_ok=True); log_ = lambda *s: print(*s, flush=True)
ix = DD.get_index(f'{a.share}/index.npz', log_); ihash = DD.index_hash(ix); nfiles = int(ix['nfiles']); assert nfiles == len(C.train_files()) == 504, nfiles
vfiles = np.random.default_rng(123).choice(nfiles, nfiles//20, replace=False); rng = np.random.default_rng(K); data, val = {}, {}
for l in C.LEVELS:
    isv = np.isin(ix[f'src_L{l}'], vfiles); n = 1 << l; ok_ = (ix[f'fid_L{l}'] < a.maxfid) if a.maxfid else np.ones(len(isv), bool); g = lambda s: (ix[f'fid_L{l}'][s], ix[f'leaf_L{l}'][s]//n, ix[f'leaf_L{l}'][s] % n, np.clip(ix[f'rel_L{l}'][s], .05, 1))
    data[l] = g(~isv & ok_); val[l] = g(np.flatnonzero(isv & ok_)[:512]); log_('level', l, 'train', len(data[l][0]), 'val', len(val[l][0]))
bank = jnp.asarray(DD.load_bank(a.maxfid)); assert a.maxfid or bank.shape[0] == int(ix['nfields']); ev = DD.make_eval(); log_('bank', bank.shape, f'{time.time()-T0:.0f}s', 'index', ihash[:16])
cf = {l: float(M.cfeat(l)) for l in C.LEVELS}; WG, WL, WT = a.wg, a.wl, a.wt; NEED_D = True


def level_terms(params, bank, l, batch, key, augment, full):
    """Per-leaf error terms (B,) for one level. `full`: compute every term (monitoring) whatever the weights are."""
    fid, lx, ly, w = batch; m = C.N >> l; h = 2.0**-l; k1, k2, k3, k4 = jax.random.split(key, 4); nb = fid.shape[0]
    xs = (jnp.arange(NS)+jax.random.uniform(k1, (nb, NS), jnp.float64))/NS; ys = (jnp.arange(NS)+jax.random.uniform(k4, (nb, NS), jnp.float64))/NS
    pix, U, UX, UY, LP = ev(bank, fid, lx, ly, xs, ys, l, m)
    if augment:
        sw = jax.random.bernoulli(k2); T = lambda A: jnp.swapaxes(A, 1, 2)                        # x <-> y symmetry of the equation
        pix, U, UX, UY, LP, xs, ys = (jnp.where(sw, p, q) for p, q in ((T(pix), pix), (T(U), U), (T(UY), UX), (T(UX), UY), (T(LP), LP), (ys, xs), (xs, ys)))
        fl = jax.random.bernoulli(k3)                                                             # u(x, y) -> -u(1-x, 1-y)
        pix, U, LP, xs, ys = (jnp.where(fl, p, q) for p, q in ((-pix[:, ::-1, ::-1], pix), (-U, U), (-LP, LP), (1-xs, xs), (1-ys, ys)))
    Y, am, s = M.normalize(pix.astype(DT)); z = M.encode(params['enc'][str(l)], Y); a3 = am[:, None, None].astype(jnp.float64); s3 = s[:, None, None].astype(jnp.float64)
    fl_ = lambda A: A.reshape(nb, -1).astype(DT); y = fl_((U-a3)/s3); yx = fl_(h*UX/s3); yy = fl_(h*UY/s3); yl = fl_(h*h*LP/s3); r = fl_(h*(-U*(UX+UY)+C.NU*LP)/s3)
    xi = jnp.stack([jnp.broadcast_to(xs[:, :, None], (nb, NS, NS)), jnp.broadcast_to(ys[:, None, :], (nb, NS, NS))], -1).reshape(nb, -1, 2).astype(DT); pd = params['dec']
    if not (full or WG or WL or WT):
        g = jax.vmap(lambda zz, xx: jax.vmap(lambda p: DM.point(pd, DM.hyper(pd, zz, jnp.asarray(cf[l], DT)), p))(xx))(z, xi); ev_ = ((g-y)**2).mean(1); zero = jnp.zeros_like(ev_)
        return ev_, zero, zero, zero, w
    g, gx, gy, gl = jax.vmap(lambda zz, xx: DM.jets(pd, DM.hyper(pd, zz, jnp.asarray(cf[l], DT)), xx))(z, xi)
    e_v = ((g-y)**2).mean(1); G2 = (yx**2+yy**2).mean(1); e_g = ((gx-yx)**2+(gy-yy)**2).mean(1)/(G2+1e-6); e_l = ((gl-yl)**2).mean(1)/((yl**2).mean(1)+G2+1e-6)
    if full or WT:
        Jz = jax.vmap(lambda zz, xx: jax.jacfwd(lambda q: jax.vmap(lambda p: DM.point(pd, DM.hyper(pd, q, jnp.asarray(cf[l], DT)), p))(xx))(zz))(z, xi)        # (B, P, K)
        J = jnp.concatenate([Jz, jnp.ones_like(g)[..., None], g[..., None]], -1).astype(jnp.float64); J = J/(jnp.sqrt((J**2).sum(1, keepdims=True))+1e-30); r64 = r.astype(jnp.float64)
        A = jnp.einsum('bpi,bpj->bij', J, J)+1e-8*jnp.eye(K+2); cc = jnp.linalg.solve(A, jnp.einsum('bpi,bp->bi', J, r64)[..., None])[..., 0]
        e_t = (((r64-jnp.einsum('bpi,bi->bp', J, cc))**2).sum(1)/((r64**2).sum(1)+1e-30)).astype(DT)
    else: e_t = jnp.zeros_like(e_v)
    return e_v, e_g, e_l, e_t, w


def loss(params, bank, batches, key):
    ks = jax.random.split(key, len(C.LEVELS)); tot = 0.; per = []
    for kk, l in zip(ks, C.LEVELS):
        e_v, e_g, e_l, e_t, w = level_terms(params, bank, l, batches[l], kk, True, False); tot += (w*(e_v+WG*e_g+WL*e_l+WT*e_t)).sum()/w.sum()
        per.append(jnp.stack([e_v.mean(), e_g.mean(), e_l.mean(), e_t.mean()]))
    return tot/len(C.LEVELS), jnp.stack(per)


sched = optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 500, STEPS, 1e-5); opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
params = jax.tree_util.tree_map(lambda x: x.astype(DT), DM.init(jax.random.PRNGKey(K), K, a.h1, a.hid)); state = opt.init(params)


@jax.jit
def step(params, state, bank, batches, key):
    (lv, per), g = jax.value_and_grad(loss, has_aux=True)(params, bank, batches, key)
    up, state = opt.update(g, state); return optax.apply_updates(params, up), state, lv, per


@jax.jit
def vterms(params, bank, batches):
    out = []
    for i, l in enumerate(C.LEVELS):
        e_v, e_g, e_l, e_t, w = level_terms(params, bank, l, batches[l], jax.random.PRNGKey(i), False, True); out.append(jnp.stack([e_v.mean(), e_g.mean(), e_l.mean(), e_t.mean()]))
    return jnp.stack(out)


def get(d, n=None):
    out = {}
    for l in C.LEVELS:
        f, x, y, w = d[l]; i = rng.integers(0, len(f), n) if n else slice(None)
        out[l] = (jnp.asarray(f[i]), jnp.asarray(x[i]), jnp.asarray(y[i]), jnp.asarray(w[i], DT))
    return out


key = jax.random.PRNGKey(1000+K); log = []; run = None; it0 = 0; spent = 0.; ck = f'{rd}/ckpt.pkl'
if os.path.exists(ck):
    c = pickle.load(open(ck, 'rb')); assert c['args'] == {k_: v_ for k_, v_ in vars(a).items() if k_ in ('wg', 'wl', 'wt', 'h1', 'hid', 'steps', 'batch', 'k')}, 'checkpoint belongs to other settings'
    params = jax.tree_util.tree_map(jnp.asarray, c['params']); state = jax.tree_util.tree_map(jnp.asarray, c['state']); key = jnp.asarray(c['key']); rng.bit_generator.state = c['rng']; log, run, it0, spent = c['log'], c['run'], c['step']+1, c['spent']
    log_('resumed at step', it0)
vb = get(val); t0 = time.time(); done = it0 > STEPS; NAMES = ['value', 'gradient', 'laplacian', 'tangent']


def save(it, final):
    P = jax.tree_util.tree_map(np.asarray, params); mins = (spent+time.time()-t0)/60
    meta = dict(name=a.name, k=K, steps=STEPS, steps_done=it, complete=bool(final), weights=dict(gradient=WG, laplacian=WL, tangent=WT), widths=dict(first=a.h1, hidden=a.hid, hyper=256), batch_per_level=B, points_per_leaf=NS*NS,
                train_leaves={l: len(data[l][0]) for l in C.LEVELS}, train_cases=nfiles-len(vfiles), val_cases=len(vfiles), index_hash=ihash, minutes=mins, log=log, precision='single',
                gpu=os.popen('nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null').read().strip(), n_decoder_params=int(sum(x.size for x in jax.tree_util.tree_leaves(P['dec']))))
    for d in (a.out, rd):
        pickle.dump(P, open(f'{d}/model.pkl.tmp', 'wb')); os.replace(f'{d}/model.pkl.tmp', f'{d}/model.pkl'); json.dump(meta, open(f'{d}/train.json', 'w'), indent=1)
    if not final:
        pickle.dump(dict(params=P, state=jax.tree_util.tree_map(np.asarray, state), key=np.asarray(key), rng=rng.bit_generator.state, log=log, run=run, step=it, spent=spent+time.time()-t0,
                         args={k_: v_ for k_, v_ in vars(a).items() if k_ in ('wg', 'wl', 'wt', 'h1', 'hid', 'steps', 'batch', 'k')}), open(ck+'.tmp', 'wb')); os.replace(ck+'.tmp', ck)


for it in range(it0, STEPS+1):
    key, sk = jax.random.split(key); params, state, lv, per = step(params, state, bank, get(data, B), sk)
    if it % 50 == 0 or it == STEPS:
        per = np.asarray(per); assert np.isfinite(per).all(), f'non-finite loss at step {it}'; run = per if run is None else .9*run+.1*per
    if it % a.every == 0 or it == STEPS:
        vp = np.asarray(vterms(params, bank, vb)); log.append(dict(step=it, minutes=(spent+time.time()-t0)/60, train={n_: run[:, j].tolist() for j, n_ in enumerate(NAMES)}, val={n_: vp[:, j].tolist() for j, n_ in enumerate(NAMES)}))
        log_(f'{it:6d} {(spent+time.time()-t0)/60:6.1f}min  val rms/level: value {np.sqrt(vp[:, 0]).round(4)} grad {np.sqrt(vp[:, 1]).round(3)} lap {np.sqrt(vp[:, 2]).round(3)} tangent {np.sqrt(vp[:, 3]).round(3)}')
        save(it, it == STEPS); done = it == STEPS
    elif it % 50 == 0 and (time.time()-T0)/60 > a.minutes:
        save(it, False); log_(f'time budget reached at step {it}; resubmit with the same --name to resume'); break
log_('complete' if done else 'INCOMPLETE', f'{(time.time()-T0)/60:.1f} min in this job')
