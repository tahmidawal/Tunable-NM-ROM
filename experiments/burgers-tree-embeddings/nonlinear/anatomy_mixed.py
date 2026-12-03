"""Worst leaf of a mixed-leaf solve at each output: its share of the squared error, its kind (decoder / polynomial) before and
after, its scale s and largest latent. usage: anatomy_mixed.py CASE LEVEL TAG -> out/stage1c/anatomy_mixed.json (appends)"""
import sys, os, json, pickle
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
import common as C, msolve as MS

case, level, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]; params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); sv = MS.Strong(params, level, 4); n = sv.n
st = np.load(f'{C.HERE}/out/stage1b/state_{case}_L{level}_{tag}.npz'); ref = C.dev_fields(case); rows = []
for k in range(1, 6):
    if f'act{k}' not in st: break
    act, th, Cp = st[f'act{k}'], st[f'th{k}'], st[f'Cp{k}']; u = sv.render(act, th, Cp); e = C.patches((u-ref[k-1])**2, level).sum((1, 2)); i = int(np.argmax(e)); pa = st[f'act{k-1}']
    j = np.flatnonzero(act == i); jp = np.flatnonzero(pa == i); nbr = [q for q in (i-n, i+n, i-1, i+1) if 0 <= q < n*n]
    rows.append(dict(case=case, level=level, tag=tag, output=k, error=float(np.sqrt(e.sum()/(ref[k-1]**2).sum())), worst_leaf=[i//n, i % n], worst_leaf_share=float(e[i]/e.sum()),
                     kind_before='decoder' if len(jp) else 'polynomial', kind_after='decoder' if len(j) else 'polynomial', s_after=float(th[j[0], 9]) if len(j) else None, zmax_after=float(np.abs(th[j[0], :8]).max()) if len(j) else None,
                     decoder_neighbours=int(np.isin(nbr, act).sum()), decoder_leaves=int(len(act)), error_in_decoder_leaves_share=float(e[act].sum()/e.sum()))); print(rows[-1], flush=True)
os.makedirs(f'{C.HERE}/out/stage1c', exist_ok=True); p = f'{C.HERE}/out/stage1c/anatomy_mixed.json'; old = json.load(open(p)) if os.path.exists(p) else []
json.dump([r for r in old if not (r['case'] == case and r['level'] == level and r['tag'] == tag)]+rows, open(p, 'w'), indent=1)
