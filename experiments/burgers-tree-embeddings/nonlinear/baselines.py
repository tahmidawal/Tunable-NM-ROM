"""Per-leaf squared residuals of the untrained/linear baselines on uniform tilings (CPU only).

poly p1/p2/p3/p5 (levels 3-7) and a per-level LINEAR learned basis: POD of the raw training leaves with 6, 10, 18 modes
(= k + 2 for k = 4, 8, 16, so counts match the decoder's k latents + offset + scale). Saves out/leaf_base.npz.
"""
import json, time
import numpy as np
import common as C

t0 = time.time(); pod = {}; v = C.val_file_ids()
for l in C.LEVELS:
    X = np.load(f'{C.HERE}/data/train_L{l}.npy'); s = np.load(f'{C.HERE}/data/src_L{l}.npy'); X = X[~np.isin(s, v)].reshape(-1, X.shape[-1]**2)
    rng = np.random.default_rng(l); Q = np.linalg.qr(X.T@(X@rng.standard_normal((X.shape[1], 40)).astype(np.float32)))[0]
    for _ in range(3): Q = np.linalg.qr(X.T@(X@Q))[0]
    U, S, _ = np.linalg.svd((X@Q).T@(X@Q)); pod[l] = (Q@U).astype(np.float64); print('POD level', l, X.shape, f'{time.time()-t0:.0f}s', flush=True); del X
out = {}; meta = {}
for name, (split, fields) in C.eval_sets().items():
    meta[name] = split
    for k, u in enumerate(fields, 1):
        out[f'{name}|t{k}|energy'] = np.array((u**2).sum())
        gx, gy = np.gradient(u); g = np.sqrt(gx**2+gy**2)*C.N; out[f'{name}|t{k}|gmax7'] = C.patches(g, 7).max((1, 2))   # largest |grad u| per level-7 leaf
        for l in [3, 4, 5, 6, 7]:
            P = C.patches(u, l)
            for p in [0, 1, 2, 3, 5]: out[f'{name}|t{k}|L{l}|poly_p{p}'] = C.poly_resid(P, p)
            if l in pod:
                F = P.reshape(len(P), -1)
                for r in [6, 10, 18]:
                    U = np.linalg.qr(pod[l][:, :r])[0]; out[f'{name}|t{k}|L{l}|pod_{r}'] = ((F-(F@U)@U.T)**2).sum(1)
    print(name, split, f'{time.time()-t0:.0f}s', flush=True)
np.savez_compressed(f'{C.HERE}/out/leaf_base.npz', **out); json.dump(meta, open(f'{C.HERE}/out/eval_cases.json', 'w'), indent=1)
