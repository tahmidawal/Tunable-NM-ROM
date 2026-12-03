"""Independent check of the stored decoder numbers: rebuild whole fields from the saved per-leaf (z, a, s) only, in double
precision on the CPU, and compare with the field directly (no use of the stored residuals). usage: verify.py K"""
import sys, json, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, model as M

K = int(sys.argv[1]); params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), pickle.load(open(f'{C.HERE}/out/model_k{K}.pkl', 'rb')))
Z = np.load(f'{C.HERE}/out/leaf_dec_k{K}.npz'); rows = []
for case, t in [('devB_pulse', 5), ('devC_ridge', 3), ('devD_two_pulses', 5)]:
    u = C.dev_fields(case)[t-1]
    for l in C.LEVELS:
        m = C.N >> l; x = (np.arange(m)+.5)/m; X, Y = np.meshgrid(x, x, indexing='ij'); xi = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1)); c = float(M.cfeat(l))
        P = C.patches(u, l); a = P.mean((1, 2)); s = P.std((1, 2))+1e-12; th = jnp.asarray(Z[f'{case}|t{t}|L{l}|lat_k{K}'], jnp.float64)
        dec = jax.jit(jax.vmap(lambda tt: tt[K]+tt[K+1]*M.decode(params['dec'], tt[:K], c, xi)))
        G = np.concatenate([np.asarray(dec(th[i:i+256])) for i in range(0, len(th), 256)]).reshape(-1, m, m)
        fitted = np.abs(np.asarray(th)).sum(1) > 0; R = np.where(fitted[:, None, None], a[:, None, None]+s[:, None, None]*G, a[:, None, None])
        direct = float(np.linalg.norm(C.unpatch(R, l)-u)/np.linalg.norm(u)); stored = float(np.sqrt(Z[f'{case}|t{t}|L{l}|dec_k{K}'].sum()/(u**2).sum()))
        rows.append(dict(case=case, time_index=t, level=l, direct=direct, stored=stored)); print(case, t, l, f'direct {100*direct:.4f}%  stored {100*stored:.4f}%', flush=True)
json.dump(rows, open(f'{C.HERE}/out/verify_k{K}.json', 'w'), indent=1)
