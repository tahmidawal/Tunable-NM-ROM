"""Stage 1c (2): why does the level-3 decoder solve lose accuracy on the ridge? Diagnostic at the best decoder fit of the reference.

At output k (default 1, t = 0.05, the start of the interval where the error is made) every leaf is put on the stage 0 best fit
of the reference. The exact du/dt of the reference (spectral derivatives of the sine series at the leaf nodes) is compared with
what the solver computes from the decoder field:
  value / gradient / Laplacian error of the decoder field at the nodes (the fit only controls the value);
  error of the advective term and of the diffusive term, relative to |du/dt|;
  share of the exact du/dt outside the tangent space (what no rate could capture);
  error of the solver's rate in function space, J (theta_dot - oracle), with volume terms only and with face terms,
  where oracle = projection of the exact du/dt onto the tangent space.
All norms are quadrature L2 norms summed over all leaves. The reference is a diagnostic here, never part of a scored solve.
usage: ridge.py CASE [NQ] [OUTPUT]  -> out/stage1c/ridge.json (appends)
"""
import sys, os, json, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import common as C, msolve as MS

case = sys.argv[1]; nq = int(sys.argv[2]) if len(sys.argv) > 2 else 16; k = int(sys.argv[3]) if len(sys.argv) > 3 else 1; l = 3; K = 8; n = 1 << l; h = 1./n
params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); sv = MS.Strong(params, l, nq, f32=False); b = np.load(f'{C.DEV}/{case}_nu0.001.npz')['coefficients'][k]; ref = C.dev_fields(case)[k-1]
P = C.patches(ref, l); Z = np.load(f'{C.HERE}/out/leaf_dec_k8.npz'); t = Z[f'{case}|t{k}|L{l}|lat_k{K}'].astype(np.float64); a0 = P.mean((1, 2)); s0 = P.std((1, 2))+1e-12
th = np.concatenate([t[:, :K], (a0+s0*t[:, K])[:, None], (s0*t[:, K+1])[:, None]], 1); act = np.arange(sv.L); Cp = np.zeros((sv.Lp, 4, 4)); a, tj, v = sv.pack(act, th)
# exact fields at the nodes
xs = ((np.arange(n)[:, None]+sv.nodes[None])*h).ravel(); kk = np.arange(1, b.shape[-1]+1)*np.pi; S = np.sin(np.outer(xs, kk)); Cs = np.cos(np.outer(xs, kk))*kk
lay = lambda F: F.reshape(n, nq, n, nq).transpose(0, 2, 1, 3).reshape(n*n, nq*nq)
u = lay(S@b@S.T); ux = lay(Cs@b@S.T); uy = lay(S@b@Cs.T); lap = lay(-(S*kk**2)@b@S.T-S@b@(S*kk**2).T); adv = -u*(ux+uy); ut = adv+C.NU*lap
ud, dud, lapd, uf, dn, gv, Jz = (np.asarray(o) for o in sv.fields(tj, jnp.asarray(Cp), a)); nv = nq*nq; ud, dud, lapd = ud[:sv.L], dud[:sv.L], lapd[:sv.L]
w = sv.vw; nrm = lambda F: float(np.sqrt((w*F**2).sum())); advd = -ud*(dud[..., 0]+dud[..., 1]); rd = advd+C.NU*lapd
J = np.concatenate([th[:, K+1, None, None]*Jz[:, :nv], np.ones((sv.L, nv, 1)), gv[:, :nv, None]], -1); A = np.einsum('nqi,q,nqj->nij', J, w, J); reg = 1e-10*np.einsum('nii->n', A)[:, None, None]*np.eye(K+2)/(K+2)
proj = lambda F: np.linalg.solve(A+reg, np.einsum('nqi,q,nq->ni', J, w, F)[..., None])[..., 0]; app = lambda c_: np.einsum('nqi,ni->nq', J, c_)
orc = proj(ut); vol = proj(rd); full = np.asarray(sv.rate(tj, jnp.asarray(Cp), a, v)[0])
row = dict(case=case, output=k, nq=nq, value_error=nrm(ud-u)/nrm(u), gradient_error=float(np.sqrt((w*((dud[..., 0]-ux)**2+(dud[..., 1]-uy)**2)).sum()/(w*(ux**2+uy**2)).sum())), laplacian_error=nrm(lapd-lap)/nrm(lap),
           advective_term_error_over_dudt=nrm(advd-adv)/nrm(ut), diffusive_term_error_over_dudt=C.NU*nrm(lapd-lap)/nrm(ut), diffusive_term_size_over_dudt=C.NU*nrm(lap)/nrm(ut), volume_rhs_error_over_dudt=nrm(rd-ut)/nrm(ut),
           exact_dudt_outside_tangent=nrm(ut-app(orc))/nrm(ut), rate_error_volume_only=nrm(app(vol-orc))/nrm(ut), rate_error_with_faces=nrm(app(full-orc))/nrm(ut),
           rate_error_volume_only_advection_part=nrm(app(proj(advd-adv)))/nrm(ut), rate_error_volume_only_diffusion_part=nrm(app(proj(C.NU*(lapd-lap))))/nrm(ut))
print(json.dumps(row, indent=1)); os.makedirs(f'{C.HERE}/out/stage1c', exist_ok=True); p = f'{C.HERE}/out/stage1c/ridge.json'; rows = json.load(open(p)) if os.path.exists(p) else []
json.dump([r for r in rows if not (r['case'] == case and r['nq'] == nq and r['output'] == k)]+[row], open(p, 'w'), indent=1)
