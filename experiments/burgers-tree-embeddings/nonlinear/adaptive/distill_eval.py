"""Held-out representation error of a decoder (stage-0 style): every leaf of a uniform tiling of the development fields (5 evolved times)
fitted from the encoder guess (10 Levenberg-Marquardt iterations), error = relative L2 on the 1024^2 grid, worst over the times.
usage: distill_eval.py MODEL.pkl NAME [levels]   -> out/repr_NAME.json"""
import sys, os, json, pickle
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import atsolve as A
from atsolve import C, T
params = pickle.load(open(sys.argv[1], 'rb')); name = sys.argv[2]; levels = [int(l) for l in (sys.argv[3] if len(sys.argv) > 3 else '3,4,5').split(',')]; ad = A.Adaptive(params); rows = []
for case in C.DEV_CASES[1:]:
    fields = C.dev_fields(case)
    for l in levels:
        lev, idx = T.uniform(l, 2); errs = []
        for u in fields:
            P = C.patches(u, l); th, _ = ad.fit(list(P), lev, P.mean((1, 2)), switch=False); m = C.N >> l
            R = C.unpatch(ad.dec_eval(th, lev, ad.grid(m)).reshape(-1, m, m), l); errs.append(float(np.sqrt(((R-u)**2).mean()/(u**2).mean())))
        rows.append(dict(model=name, case=case, level=l, worst_error=max(errs), errors=errs)); print(name, case, 'level', l, 'worst %.3f%%' % (100*max(errs)), flush=True)
json.dump(rows, open(f'{HERE}/out/repr_{name}.json', 'w'), indent=1)
