"""Stage 0: how well do linear (POD) leaf bases represent leaves, against the trained k = 8 decoder? CPU only, no solve.

A leaf with r POD modes is the best least-squares fit of the leaf's pixels in span{1, Phi_1..Phi_r} (offset free): r + 1 degrees of
freedom. In the solver's form a + s Phi z this is the leaf with k = r latents (k + 2 stored numbers, one of them redundant).
Bases: 'pix' = per-level POD of the pixels (reference, not usable in the solver), 'level' = per-level POD represented by degree-15
polynomials (what the solver runs), 'pooled' = one basis for all levels (degree-15 polynomials).

Part 1 (training distribution): the leaves of out/stage0_dec.npz (2048 validation-case leaves and 2048 training leaves per level):
  share of the leaf variance left unexplained (mean over leaves), POD against the decoder (encoder guess, and fitted).
Part 2 (fields): uniform tilings of the held-out development fields and of 4 training cases at levels 3..6: relative L2 error of the
  whole field, worst of the five saved times; the decoder and polynomial numbers are read from nonlinear/out/leaf_dec_k8.npz and
  leaf_base.npz (per-leaf residuals of the same leaves, retained from the decoder study; not recomputed).
Writes out/stage0.json.
"""
import json, time
import numpy as np
import podcommon as PC
C = PC.C; RS = [8, 9, 10, 16, 24, 32]; B = np.load(f'{PC.HERE}/out/pod_bases.npz'); t0 = time.time()


def qbasis(l, kind):
    """Orthonormal (pixel inner product) basis of span{1, Phi_1..Phi_32} at the pixels of level l, nested in the number of modes."""
    m = C.N >> l
    if kind == 'pix': Phi = np.load(f'{PC.HERE}/scratch/pixpod_L{l}.npz')['modes'][:, :PC.RMAX].astype(np.float64)
    else: V = PC.leg(PC.pix(m)); Phi = np.einsum('xa,jab,yb->xyj', V, B[f'level{l}' if kind == 'level' else 'pooled'], V, optimize=True).reshape(m*m, -1)
    return np.linalg.qr(np.concatenate([np.ones((m*m, 1)), Phi], 1))[0]


Q = {(l, kind): qbasis(l, kind) for l in C.LEVELS for kind in ('pix', 'level', 'pooled')}


def resid(P, l, kind):
    """Per-leaf squared pixel residual for every r in RS: (len(RS), n)."""
    F = P.reshape(len(P), -1).astype(np.float64); F = F-F.mean(1, keepdims=True); c2 = (F@Q[(l, kind)][:, 1:])**2; tot = (F**2).sum(1)
    return np.stack([np.maximum(tot-c2[:, :r].sum(1), 0.) for r in RS])


out = dict(RS=RS, part1={}, part2={})
# ---- part 1
Z = np.load(f'{PC.HERE}/out/stage0_dec.npz')
for l in C.LEVELS:
    P, w, isv = PC.train_split(l); m = P.shape[-1]
    for name in ('val', 'train'):
        idx = Z[f'{name}|L{l}|idx']; X = np.asarray(P[idx], np.float64); var = X.var((1, 2))*m*m; ww = w[idx]; row = dict(leaves=int(len(idx)))
        for key in ('enc', 'dec'): row['decoder_'+key] = dict(mean=float(Z[f'{name}|L{l}|{key}'].mean()), weighted=float((ww*Z[f'{name}|L{l}|{key}']).sum()/ww.sum()))
        for kind in ('pix', 'level', 'pooled'):
            R = resid(X, l, kind)/var; row['pod_'+kind] = {str(r): dict(mean=float(R[i].mean()), weighted=float((ww*R[i]).sum()/ww.sum())) for i, r in enumerate(RS)}
        row['poly_p3'] = float((C.poly_resid(X, 3)/var).mean()); row['poly_p5'] = float((C.poly_resid(X, 5)/var).mean())
        out['part1'][f'{name}|L{l}'] = row; print('part 1', name, l, f'{time.time()-t0:.0f}s', flush=True)
# ---- part 2
D8 = np.load(f'{C.HERE}/out/leaf_dec_k8.npz'); LB = np.load(f'{C.HERE}/out/leaf_base.npz'); sets = C.eval_sets()
names = sorted({k.split('|')[0] for k in D8.files})
for name in names:
    split, fields = sets[name]; rec = dict(split=split, levels={})
    for l in C.LEVELS:
        e = {f'{kind}_{r}': [] for kind in ('pix', 'level', 'pooled') for r in RS}; e.update(decoder_fitted=[], decoder_encoder=[], poly_p3=[], poly_p5=[], old_pod_10=[], old_pod_18=[])
        for k, u in enumerate(fields, 1):
            E = (u**2).sum(); P = C.patches(u, l)
            for kind in ('pix', 'level', 'pooled'):
                R = resid(P, l, kind)
                for i, r in enumerate(RS): e[f'{kind}_{r}'].append(float(np.sqrt(R[i].sum()/E)))
            e['decoder_fitted'].append(float(np.sqrt(D8[f'{name}|t{k}|L{l}|dec_k8'].sum()/E))); e['decoder_encoder'].append(float(np.sqrt(D8[f'{name}|t{k}|L{l}|enc_k8'].sum()/E)))
            for p in (3, 5): e[f'poly_p{p}'].append(float(np.sqrt(LB[f'{name}|t{k}|L{l}|poly_p{p}'].sum()/E)))
            for r in (10, 18): e[f'old_pod_{r}'].append(float(np.sqrt(LB[f'{name}|t{k}|L{l}|pod_{r}'].sum()/E)))
        rec['levels'][str(l)] = {k_: dict(worst=max(v), by_time=v) for k_, v in e.items()}
    out['part2'][name] = rec; print('part 2', name, split, f'{time.time()-t0:.0f}s', {l: (round(100*rec['levels'][str(l)]['level_8']['worst'], 2), round(100*rec['levels'][str(l)]['decoder_fitted']['worst'], 2)) for l in C.LEVELS}, flush=True)
out['meta'] = json.load(open(f'{PC.HERE}/out/pod_meta.json'))
json.dump(out, open(f'{PC.HERE}/out/stage0.json', 'w'), indent=1)
