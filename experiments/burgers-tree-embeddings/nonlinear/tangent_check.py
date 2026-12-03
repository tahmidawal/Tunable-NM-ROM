"""Stage 1 pre-check (representation side only): how well conditioned is the decoder's tangent space on fitted held-out leaves?

For the 64 highest-variance leaves per level of three development fields: singular values of J = d(leaf values)/d(z, a, s) on all
pixels (columns scaled to unit norm). A stage 1 solver has to invert J^T J per leaf. usage: tangent_check.py K"""
import sys, json, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, model as M

K = int(sys.argv[1]); params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), pickle.load(open(f'{C.HERE}/out/model_k{K}.pkl', 'rb')))
Z = np.load(f'{C.HERE}/out/leaf_dec_k{K}.npz'); out = {}
for l in C.LEVELS:
    m = C.N >> l; x = (np.arange(m)+.5)/m; X, Y = np.meshgrid(x, x, indexing='ij'); xi = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1)); c = float(M.cfeat(l))
    jac = jax.jit(jax.vmap(jax.jacfwd(lambda tt: tt[K]+tt[K+1]*M.decode(params['dec'], tt[:K], c, xi)))); conds = []; ranks = []
    for case, t in [('devB_pulse', 5), ('devC_ridge', 3), ('devD_two_pulses', 5)]:
        u = C.dev_fields(case)[t-1]; v = C.patches(u, l).var((1, 2)); top = np.argsort(-v)[:64]; th = jnp.asarray(Z[f'{case}|t{t}|L{l}|lat_k{K}'][top], jnp.float64)
        for a in range(0, 64, 16):
            J = np.asarray(jac(th[a:a+16])); J = J/np.linalg.norm(J, axis=1, keepdims=True); s = np.linalg.svd(J, compute_uv=False)
            conds += (s[:, 0]/s[:, -1]).tolist(); ranks += (s > 1e-3*s[:, :1]).sum(1).tolist()
    out[l] = dict(leaves=len(conds), numbers=K+2, cond_median=float(np.median(conds)), cond_p90=float(np.percentile(conds, 90)), cond_max=float(np.max(conds)), rank_min=int(np.min(ranks)), rank_median=float(np.median(ranks)))
    print(l, out[l], flush=True)
json.dump(out, open(f'{C.HERE}/out/tangent_k{K}.json', 'w'), indent=1)
