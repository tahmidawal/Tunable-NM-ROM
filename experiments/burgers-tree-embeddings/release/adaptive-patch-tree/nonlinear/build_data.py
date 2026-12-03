"""Training leaves (training cases only, all saved times) at levels 3-6, stored at native resolution (float32).

A leaf is kept with probability clip(10 s/s_max, 0.02, 1) if its standard deviation s exceeds 1e-3 of the largest leaf
standard deviation s_max of that field at that level (flat leaves carry no error); `rel` = s/s_max is stored as a loss weight.
"""
import json, os, time
import numpy as np
import common as C

BUDGET = {3: 120000, 4: 200000, 5: 300000, 6: 400000}
rng = np.random.default_rng(0); files = C.train_files(); keep = {l: [] for l in C.LEVELS}; rel = {l: [] for l in C.LEVELS}; src = {l: [] for l in C.LEVELS}
t0 = time.time(); nf = 0
for fi, f in enumerate(files):
    b = np.load(f)['coefficients']
    for k in range(b.shape[0]):
        u = C.synth(b[k]); nf += 1
        for l in C.LEVELS:
            P = C.patches(u, l); s = P.std((1, 2)); r = s/s.max(); sel = (r > 1e-3) & (rng.random(len(r)) < np.clip(10*r, .02, 1))
            keep[l].append(P[sel].astype(np.float32)); rel[l].append(r[sel].astype(np.float32)); src[l].append(np.full(sel.sum(), fi, np.int32))
    if fi % 20 == 0: print(fi, len(files), f'{time.time()-t0:.0f}s', {l: sum(map(len, keep[l])) for l in C.LEVELS}, flush=True)
meta = dict(files=[os.path.relpath(f, C.LANE) for f in files], fields=nf, kept={}, available={})
for l in C.LEVELS:
    P = np.concatenate(keep[l]); r = np.concatenate(rel[l]); s = np.concatenate(src[l]); meta['available'][l] = len(P)
    if len(P) > BUDGET[l]:
        i = np.sort(rng.choice(len(P), BUDGET[l], replace=False)); P, r, s = P[i], r[i], s[i]
    np.save(f'{C.HERE}/data/train_L{l}.npy', P); np.save(f'{C.HERE}/data/rel_L{l}.npy', r); np.save(f'{C.HERE}/data/src_L{l}.npy', s); meta['kept'][l] = len(P)
json.dump(meta, open(f'{C.HERE}/out/data_meta.json', 'w'), indent=1); print(meta['kept'], meta['available'])
