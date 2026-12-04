"""Linear control basis for the solver (cluster driver): python pod3.py --out DIR [--modes 18].

Per level, every training leaf (validation cases excluded) is projected on tensor Legendre polynomials of degree 7 (degree 5 at level 5,
whose leaves are 8 voxels across) by least squares on the voxel centres; the POD of the mean-free coefficient vectors gives modes-1
orthonormal polynomial modes; with the constant they form the basis Phi_l of a linear leaf u = Phi_l theta (same number of unknowns as
the k = 16 decoder leaf). Because the basis is polynomial, its derivatives are exact and the constant is in the space (conservation).
Saves DIR/pod{modes}.npz: coef_l (modes, P, P, P), m_l (voxels across of the fit grid), captured_l (share of mean-free energy kept).
"""
import argparse, json, os
import numpy as np, jax, jax.numpy as jnp
import common3 as C
from train3 import val_cases

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--modes', type=int, default=18); ap.add_argument('--data', default=C.DATA); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    out = {}; meta = {}
    for l in C.LEVELS:
        X = np.load(f'{a.data}/train_L{l}.npy', mmap_mode='r'); s = np.load(f'{a.data}/src_L{l}.npy'); keep = np.flatnonzero(~np.isin(s, val_cases(int(s.max())+1))); m = X.shape[-1]; P = 8 if m >= 16 else 6
        x = (np.arange(m)+.5)/m; Vd = np.polynomial.legendre.legvander(2*x-1, P-1)*np.sqrt(2*np.arange(P)+1)[None]; Pi = jnp.asarray(np.linalg.pinv(Vd)); proj = jax.jit(lambda Y: jnp.einsum('ax,by,cz,nxyz->nabc', Pi, Pi, Pi, Y)); Cf = []
        for i in range(0, len(keep), 1024): Cf.append(np.asarray(proj(jnp.asarray(np.asarray(X[keep[i:i+1024]]), jnp.float64))).reshape(-1, P**3))
        Cf = np.concatenate(Cf); Cf[:, 0] = 0.; G = Cf.T@Cf; w, V = np.linalg.eigh(G); V = V[:, ::-1][:, :a.modes-1]; w = w[::-1]
        B = np.zeros((a.modes, P**3)); B[0, 0] = 1.; B[1:] = V.T; out[f'coef_{l}'] = B.reshape(a.modes, P, P, P); out[f'm_{l}'] = m
        meta[l] = dict(leaves=int(len(keep)), degree=P-1, voxels=m, captured=float(w[:a.modes-1].sum()/w.sum())); print('level', l, meta[l], flush=True)
    np.savez(f'{a.out}/pod{a.modes}.npz', **out); json.dump(meta, open(f'{a.out}/pod{a.modes}.json', 'w'), indent=1)
