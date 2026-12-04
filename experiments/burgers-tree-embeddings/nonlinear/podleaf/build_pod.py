"""Linear (POD) leaf bases fitted on the decoder's own training leaves. CPU only.

Data: nonlinear/data/train_L{3..6}.npy without the 5% validation cases (exactly the leaves train.py fed to the decoder), each leaf
normalised as in model.normalize (pixel mean a removed, divided by the pixel standard deviation s), weighted with the decoder's loss
weight clip(s / s_max, .05, 1), and closed under the two symmetries train.py used as augmentation (x <-> y; u(x, y) -> -u(1-x, 1-y)).

Two kinds of basis are written to out/pod_bases.npz:
  per-level : one basis per leaf level 3..6 (= one per value of the decoder's size input c at a fixed viscosity)
  pooled    : one basis for all four levels (each level given the same total weight, as in the decoder's loss)
Modes live in the space of tensor Legendre polynomials of degree 15 on the leaf (coefficients (16, 16)); they are the eigenvectors of
the weighted second-moment matrix of the leaves' Legendre coefficients (least-squares fit of the pixels, degree DFIT[level]).
The constant is excluded (the leaf offset a carries it). For reference the same POD is also done directly on the pixels per level
(randomised, 40 modes; saved to scratch/, not committed) so that stage 0 can report what the polynomial representation of the modes costs.
"""
import json, time
import numpy as np
import podcommon as PC
from podcommon import D, RMAX, LEVELS

n1 = D+1; t0 = time.time(); G = {}; meta = dict(D=D, DFIT=PC.DFIT, levels=LEVELS, leaves={}, outside_degree_share={})
ia, ib = np.indices((n1, n1)); SGN = -(-1.)**(ia+ib)                                   # u(x, y) -> -u(1-x, 1-y) in coefficient space


def sym_coef(Gm):
    """Average a second-moment matrix over the symmetry group (coefficient space)."""
    T = np.arange(n1*n1).reshape(n1, n1).T.ravel(); s = SGN.ravel(); out = Gm.copy(); g = Gm[np.ix_(T, T)]; out += g
    out += s[:, None]*Gm*s[None]; out += s[:, None]*g*s[None]; return out/4


def sym_apply(X, w, Q, m):
    """(sum over the group and the leaves of w x x^T) Q for pixel leaves X (n, m*m) and Q (m*m, r)."""
    out = np.zeros_like(Q); r = Q.shape[1]
    ops = [(lambda A: A, lambda A: A), (lambda A: A.transpose(1, 0, 2), lambda A: A.transpose(1, 0, 2)),
           (lambda A: -A[::-1, ::-1], lambda A: -A[::-1, ::-1]), (lambda A: -A.transpose(1, 0, 2)[::-1, ::-1], lambda A: -A[::-1, ::-1].transpose(1, 0, 2))]
    for f, finv in ops:                                                                # x_g = g x ; (g x)(g x)^T Q = g x x^T g^T Q
        gQ = finv(Q.reshape(m, m, r)).reshape(m*m, r); out += f((X.T@(w[:, None]*(X@gQ))).reshape(m, m, r)).reshape(m*m, r)
    return out/4


for l in LEVELS:
    P, w, isv = PC.train_split(l); m = P.shape[-1]; tr = np.flatnonzero(~isv); F = PC.fit1d(m, PC.DFIT[l]); Vp = PC.leg(PC.pix(m)); Gl = np.zeros((n1*n1, n1*n1)); wsum = 0.; out = 0.; tot = 0.
    Xn = np.zeros((len(tr), m*m), np.float32)
    for i in range(0, len(tr), 4096):
        j = tr[i:i+4096]; Y, _, _ = PC.normalize(np.asarray(P[j])); Cf = F@Y@F.T; Xn[i:i+len(j)] = Y.reshape(len(j), -1)
        rec = Vp@Cf@Vp.T; out += (w[j]*((Y-rec)**2).mean((1, 2))).sum(); tot += w[j].sum()
        Cf = Cf.reshape(len(j), -1); Gl += (Cf*w[j][:, None]).T@Cf; wsum += w[j].sum()
    Gl = sym_coef(Gl/wsum); G[l] = Gl; meta['leaves'][l] = int(len(tr)); meta['outside_degree_share'][l] = float(out/tot)
    print(f'level {l}: {len(tr)} leaves, {m}^2 pixels, weighted share of leaf variance outside degree {PC.DFIT[l]}: {out/tot:.3e}  ({time.time()-t0:.0f}s)', flush=True)
    # reference: POD of the pixels themselves (randomised subspace iteration, same weights and symmetries)
    wt = w[tr].astype(np.float32); rng = np.random.default_rng(l); Q = np.linalg.qr(rng.standard_normal((m*m, 48)).astype(np.float32))[0]
    for _ in range(4): Q = np.linalg.qr(sym_apply(Xn, wt, Q, m))[0]
    B = Q.T.astype(np.float64)@sym_apply(Xn, wt, Q, m).astype(np.float64)/wsum; ev, U = np.linalg.eigh((B+B.T)/2); o = np.argsort(-ev)[:40]
    np.savez(f'{PC.HERE}/scratch/pixpod_L{l}.npz', modes=(Q.astype(np.float64)@U[:, o]).astype(np.float32), ev=ev[o]/(m*m)); del Xn
    print(f'   pixel POD done ({time.time()-t0:.0f}s); leading eigenvalues (share of variance)', np.round(ev[o][:10]/(m*m), 4), flush=True)


def modes(Gm):
    Gm = Gm.copy(); Gm[0, :] = 0; Gm[:, 0] = 0                                         # no constant mode
    ev, U = np.linalg.eigh((Gm+Gm.T)/2); o = np.argsort(-ev)[:RMAX]; U = U[:, o]; U *= np.sign(U[np.abs(U).argmax(0), np.arange(RMAX)])[None]
    return U.T.reshape(RMAX, n1, n1), ev[o], float(np.trace(Gm))


out = {}
for l in LEVELS:
    out[f'level{l}'], out[f'level{l}_ev'], out[f'level{l}_trace'] = modes(G[l])
out['pooled'], out['pooled_ev'], out['pooled_trace'] = modes(sum(G[l] for l in LEVELS)/len(LEVELS))
np.savez(f'{PC.HERE}/out/pod_bases.npz', **out)
for k in ['level3', 'level4', 'level5', 'level6', 'pooled']:
    ev = out[k+'_ev']; tr = out[k+'_trace']; meta[k] = dict(trace=tr, unexplained_share={r: float(1-ev[:r].sum()/tr) for r in (8, 9, 10, 16, 24, 32)})
    print(k, 'share of (degree-15) leaf variance not in the first r modes:', {r: round(v, 5) for r, v in meta[k]['unexplained_share'].items()}, flush=True)
json.dump(meta, open(f'{PC.HERE}/out/pod_meta.json', 'w'), indent=1)
