"""Where a decoder solve loses accuracy: share of the squared error carried by the worst leaf at each output, and that leaf's
scale s and largest |z| before and after. usage: anatomy1.py CASE LEVEL TAG  (reads out/stage1/theta_<case>_L<level>_<tag>.npy)"""
import sys, json, pickle
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import common as C, dsolve as D

case, level, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]; params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); sv = D.Solver(params['dec'], level, 4)
ths = np.load(f'{C.HERE}/out/stage1/theta_{case}_L{level}_{tag}.npy'); ref = C.dev_fields(case); n = 1 << level; rows = []
for k in range(1, 6):
    u = sv.render(ths[k]); e = C.patches((u-ref[k-1])**2, level).sum((1, 2)); E = (ref[k-1]**2).sum(); i = int(np.argmax(e))
    rows.append(dict(case=case, level=level, tag=tag, output=k, error=float(np.sqrt(e.sum()/E)), worst_leaf=[i//n, i % n], worst_leaf_share=float(e[i]/e.sum()),
                     s_before=float(ths[k-1][i, 9]), s_after=float(ths[k][i, 9]), zmax_before=float(np.abs(ths[k-1][i, :8]).max()), zmax_after=float(np.abs(ths[k][i, :8]).max()),
                     s_median_all_leaves=float(np.median(np.abs(ths[k][:, 9])))))
    print(rows[-1], flush=True)
p = f'{C.HERE}/out/stage1/anatomy.json'
import os
old = json.load(open(p)) if os.path.exists(p) else []; json.dump([r for r in old if not (r['case'] == case and r['level'] == level and r['tag'] == tag)]+rows, open(p, 'w'), indent=1)
