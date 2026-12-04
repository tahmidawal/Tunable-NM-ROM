"""Training leaves with exact derivatives (training cases only; development and sealed test files are never read).

The training solutions are sine series  u(x, y) = sum_ab b[a, b] sin(a pi x) sin(b pi y), so u, grad u and Laplacian u can be
evaluated exactly at any point. Nothing is stored per leaf except its address:

  build_index()  repeats the leaf selection of nonlinear/build_data.py with the same random stream (same cases, same levels 3-6,
                 same leaves, same loss weights `rel`) and returns per level (field id, leaf ix, leaf iy, rel, source file).
  Bank           all training coefficient fields on the device (zero-padded to 511 modes, double precision) and a jitted evaluator
                 that returns, for a batch of leaves, the native-resolution pixel leaf (the encoder's input, as in train.py) and
                 u, u_x, u_y, Lap u on a tensor grid of sample points inside each leaf (double precision, cast by the caller).
"""
import os, sys, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); NL = os.path.dirname(HERE); sys.path.insert(0, NL)
import common as C

BUDGET = {3: 120000, 4: 200000, 5: 300000, 6: 400000}; KM = 511


def build_index(log=print):
    rng = np.random.default_rng(0); files = C.train_files(); keep = {l: [] for l in C.LEVELS}; t0 = time.time(); fid = 0
    for fi, f in enumerate(files):
        b = np.load(f)['coefficients']
        for k in range(b.shape[0]):
            u = C.synth(b[k])
            for l in C.LEVELS:
                P = C.patches(u, l); s = P.std((1, 2)); r = s/s.max(); sel = (r > 1e-3) & (rng.random(len(r)) < np.clip(10*r, .02, 1)); i = np.flatnonzero(sel)
                keep[l].append(np.stack([np.full(len(i), fid), i, np.full(len(i), fi)], 1).astype(np.int32)); keep[l].append(r[sel].astype(np.float32))
            fid += 1
        if fi % 50 == 0: log(f'index {fi}/{len(files)} {time.time()-t0:.0f}s')
    out = dict(nfiles=np.int64(len(files)), nfields=np.int64(fid))
    for l in C.LEVELS:
        A = np.concatenate(keep[l][0::2]); r = np.concatenate(keep[l][1::2]); out[f'available_L{l}'] = np.int64(len(A))
        if len(A) > BUDGET[l]:
            i = np.sort(rng.choice(len(A), BUDGET[l], replace=False)); A, r = A[i], r[i]
        out[f'fid_L{l}'] = A[:, 0]; out[f'leaf_L{l}'] = A[:, 1]; out[f'src_L{l}'] = A[:, 2]; out[f'rel_L{l}'] = r
    return out


def index_hash(ix):
    h = hashlib.sha256()
    for l in C.LEVELS:
        for k in ('fid', 'leaf', 'src', 'rel'): h.update(np.ascontiguousarray(ix[f'{k}_L{l}']).tobytes())
    return h.hexdigest()


def get_index(cache, log=print):
    if cache and os.path.exists(cache): return dict(np.load(cache))
    ix = build_index(log)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache+'.tmp.npz', **ix); os.replace(cache+'.tmp.npz', cache)
    return ix


def load_bank(maxfid=0):
    """(F, 511, 511) double array of all training coefficient fields, in the order of build_index's field ids."""
    files = C.train_files(); fields = []
    for f in files:
        b = np.load(f)['coefficients']; K = b.shape[-1]; assert K <= KM
        p = np.zeros((b.shape[0], KM, KM)); p[:, :K, :K] = b; fields.append(p)
        if maxfid and sum(map(len, fields)) >= maxfid: break
    return np.concatenate(fields)


def make_eval():
    """Returns f(bank, fid, ix, iy, xs, ys, level, m) -> pix (B, m, m), U, UX, UY, LAP (B, P, P); bank: device array (F, 511, 511),
    passed as an argument (a closed-over array would be copied into every compiled function).
    xs, ys (B, P): sample coordinates inside the leaf, in [0, 1]. Derivatives are physical (per unit x)."""
    import jax, jax.numpy as jnp
    kk = jnp.arange(1, KM+1)*jnp.pi

    def f(bank, fid, ix, iy, xs, ys, level, m):
        h = 2.0**-level; b = bank[fid]; c = (jnp.arange(m)+.5)/m
        Sx = jnp.sin(((ix[:, None]+c)*h)[..., None]*kk); Sy = jnp.sin(((iy[:, None]+c)*h)[..., None]*kk)
        pix = jnp.einsum('bxj,byj->bxy', jnp.einsum('bxk,bkj->bxj', Sx, b), Sy)
        x = ((ix[:, None]+xs)*h)[..., None]*kk; y = ((iy[:, None]+ys)*h)[..., None]*kk
        sx, sy = jnp.sin(x), jnp.sin(y); cx, cy = jnp.cos(x)*kk, jnp.cos(y)*kk; sxx, syy = -sx*kk**2, -sy*kk**2
        Lb = jnp.einsum('bapk,bkj->bapj', jnp.stack([sx, cx, sxx], 1), b); e = lambda A, Bm: jnp.einsum('bpj,bqj->bpq', A, Bm)
        return pix, e(Lb[:, 0], sy), e(Lb[:, 1], sy), e(Lb[:, 0], cy), e(Lb[:, 2], sy)+e(Lb[:, 0], syy)
    return f


if __name__ == '__main__':
    # local check: the rebuilt index reproduces the stored selection of nonlinear/data (rel and src arrays), and the evaluator reproduces stored leaves
    import json
    ix = build_index(); rep = dict(hash=index_hash(ix), nfiles=int(ix['nfiles']), nfields=int(ix['nfields']), levels={})
    for l in C.LEVELS:
        r = np.load(f'{NL}/data/rel_L{l}.npy'); s = np.load(f'{NL}/data/src_L{l}.npy')
        rep['levels'][l] = dict(kept=int(len(ix[f'rel_L{l}'])), available=int(ix[f'available_L{l}']), stored=int(len(r)), rel_identical=bool(len(r) == len(ix[f'rel_L{l}']) and np.array_equal(r, ix[f'rel_L{l}'])),
                                src_identical=bool(len(s) == len(ix[f'src_L{l}']) and np.array_equal(s, ix[f'src_L{l}'])))
    np.savez(f'{HERE}/out/index_local.npz', **ix); json.dump(rep, open(f'{HERE}/out/index_check.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
