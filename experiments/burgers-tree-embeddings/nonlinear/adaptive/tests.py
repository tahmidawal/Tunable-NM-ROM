"""Tests of the adaptive mixed tree (run: JAX_ENABLE_X64=true jaxrun python tests.py). Writes out/tests.json.

1 uniform    : on a uniform tree the right-hand side / RK4 kernel reproduces msolve.Strong (double precision: round-off), and a full mixed
               run with the same settings gives the same errors as the fixed-tree mixed solver to within the switching details.
2 flux       : across level jumps the outside state used by each side is the neighbour's field at the same physical points (checked
               against an independent evaluation), the numerical fluxes seen from both sides are equal and opposite, and the total
               integral changes only through the walls.
3 transfer   : split-then-merge returns the field exactly for polynomial leaves and to fit tolerance for decoder leaves.
4 integral   : unchanged by every tree change and every switch.
"""
import sys, os, json, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import atsolve as A
from atsolve import C, T, dg, M
import msolve as MS
from bench import burgers_cases as B, score as SC, refs as R

params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); out = {}
z, row = R.load(C.DEV, 'devB', 1e-3); defn = row['definition']; u0fn = lambda pts: B.initial(pts, defn); x = (np.arange(C.N)+.5)/C.N; u0 = B.initial2d(x[:, None], x[None, :], defn)
b = z['coefficients']; S_ = SC.sines(x, b.shape[-1]); ref = [S_@b[k]@S_.T for k in range(6)]


def test_uniform():
    for f32, tol in ((False, 1e-9), (True, 2e-4)):
        sv = MS.Strong(params, 3, 16, f32=f32, tol_up=1e-3); act, th, Cp = sv.initial(u0fn, u0, True); a, t, v = sv.pack(act, th)
        t1, C1 = sv.advance(t, jnp.asarray(Cp), a, v, .0025, 5); t1 = np.asarray(t1)[:len(act)]; C1 = np.asarray(C1)[:sv.L]
        ad = A.Adaptive(params, f32=f32, lmin=3, lmax=3); st = ad.new_state(*T.uniform(3, 2), Cp[:sv.L].copy()); st['isd'][act] = True; st['th'][act] = th
        tj, Cj, m, act2, _ = ad.pack(st); t2, C2 = ad.advance(tj, Cj, m, .0025, 5); st = ad.unpack(st, t2, C2, act2)
        e = max(np.abs(st['th'][act]-t1).max(), np.abs(st['Cp']-C1).max()); out[f'uniform_kernel_maxdiff_{"single" if f32 else "double"}'] = float(e); print('uniform kernel', f32, e, 'decoder leaves', len(act)); assert e < tol
    # full mixed runs, same settings (level 3, dt 0.0025, sensor 3e-3 / 1e-3, check 5, dwell 4)
    sv = MS.Strong(params, 3, 16, f32=True); saved, info = sv.run(u0fn, u0, .0025, B.OUTPUTS, mixed=True, check=5, dwell=4)
    e1 = [float(np.sqrt(((sv.render(*s)-ref[k])**2).mean())/SC.reference_norm(b[k])) for k, s in enumerate(saved)]
    ad = A.Adaptive(params, f32=True, lmin=3, lmax=3, dlo=3, dhi=3, fixed_dt=.0025, pivot=3); saved, info2 = ad.run(u0fn, u0, B.OUTPUTS)
    e2 = [float(np.sqrt(((ad.render(s)-ref[k])**2).mean())/SC.reference_norm(b[k])) for k, s in enumerate(saved)]
    out['uniform_run_errors_fixed_tree_solver'] = e1; out['uniform_run_errors_adaptive_code'] = e2; print('uniform run', np.round(e1, 5), np.round(e2, 5), info['mean_decoder_leaves'], info2['mean_decoder_leaves'])
    assert abs(max(e2[1:])-max(e1[1:])) < .15*max(e1[1:])


def jump_state(ad, seed=0):
    """A 2:1 tree with level jumps, smooth random polynomial data, and decoder leaves fitted to the initial pulse at two levels."""
    rng = np.random.default_rng(seed); lev, idx = T.uniform(2, 2); ctr = (idx+.5)/4
    lev, idx, _, _ = T.regrid(lev, idx, np.abs(ctr-.35).max(1) < .3, np.zeros(len(lev), bool)); ctr = (idx+.5)*2.**-lev[:, None]
    lev, idx, _, _ = T.regrid(lev, idx, (np.abs(ctr-.35).max(1) < .1) & (lev == 3), np.zeros(len(lev), bool))
    fn = lambda p: (B.initial(p, defn)[0]+.3*np.sin(3*p[:, 0]+1)*np.cos(2*p[:, 1]))[None]
    st = ad.new_state(lev, idx, dg.project(ad.ref3, 2, lev, idx, fn, 1)[:, 0])
    ctr = (idx+.5)*2.**-lev[:, None]; d = np.flatnonzero((np.abs(ctr-.4).max(1) < .14) & (lev >= 3) & (rng.random(len(lev)) < .7)); st, _ = ad.to_decoder(st, d, switch=False)
    return st


def point_eval(ad, st, pts):
    look = T.Index(st['lev'], st['idx']); val = np.zeros(len(pts)); row = np.full(len(pts), -1)
    for l in np.unique(st['lev']):
        i = np.floor(pts*2**l).astype(np.int64); f = look.find(np.full(len(pts), l), i); row = np.where(f >= 0, f, row)
    xi = pts*2.**st['lev'][row, None]-st['idx'][row]
    for r in np.unique(row):
        s = row == r
        if st['isd'][r]: val[s] = ad.dec_eval(st['th'][r:r+1], st['lev'][r:r+1], np.pad(xi[s], ((0, (-s.sum()) % 64), (0, 0))))[0, :s.sum()]
        else: val[s] = np.einsum('pa,ab,pb->p', ad.ref3.phi(xi[s, 0]), st['Cp'][r], ad.ref3.phi(xi[s, 1]))
    return val


def test_flux(face_mode='all'):
    ad = A.Adaptive(params, f32=False, face_mode=face_mode); sfx = '' if face_mode == 'all' else '_'+face_mode; ad.reset_stats(); st = jump_state(ad); lev, idx = st['lev'], st['idx']; L = len(lev); T.check_faces(lev, idx, T.faces(lev, idx))
    th, Cp, m, act, _ = ad.pack(st); uf, up, dn, dp, Fn, Dn = (np.asarray(o)[:L] for o in ad.flux_debug(th, Cp, m)); tb = st['tab']['np']; wsl = tb['wsl'][:L]; wall = tb['wall'][:L] > 0
    out['flux_tree'+sfx] = dict(leaves=L, decoder=int(st['isd'].sum()), levels={int(l): int((lev == l).sum()) for l in np.unique(lev)}, half_face_slots=int((wsl == .5).sum()))
    # (a) outside state against an independent evaluation of the neighbour's field just across the face
    use = (wsl > 0) & ~wall; r, f, s = np.nonzero(use); h = 2.**-lev[r]; P = (idx[r][:, None, :]+ad.fp[f, s])*h[:, None, None]; nrm = np.zeros((len(r), 2)); nrm[np.arange(len(r)), f//2] = np.where(f % 2, 1., -1.)
    val = point_eval(ad, st, (P+1e-9*nrm[:, None, :]).reshape(-1, 2)).reshape(len(r), -1); own = point_eval(ad, st, (P-1e-9*nrm[:, None, :]).reshape(-1, 2)).reshape(len(r), -1)
    ea = np.abs(val-up[r, f, s]).max(); eo = np.abs(own-uf[r, f, s]).max(); out['flux_outside_state_maxdiff'+sfx] = float(ea); out['flux_own_trace_maxdiff'+sfx] = float(eo); print('outside state vs independent evaluation', ea, 'own', eo, 'slots', len(r))
    assert (ea < 1e-6 and eo < 1e-6) if face_mode == 'all' else ea < 2e-2          # 1e-9 offset times gradients; 'interp': error of interpolating a coarse decoder leaf's half-face trace from its 16 whole-face nodes
    # (b) the same numerical flux from both sides
    nbi = tb['nbi'][:L]; q = nbi[r, f, s]; r2, f2, s2 = q//12, (q//3) % 4, q % 3
    eb = max(np.abs(Fn[r, f, s]+Fn[r2, f2, s2]).max(), np.abs(Dn[r, f, s]+Dn[r2, f2, s2]).max(), np.abs(up[r, f, s]-uf[r2, f2, s2]).max(), np.abs(dp[r, f, s]-dn[r2, f2, s2]).max())
    jump = lev[r] != lev[r2]; out['flux_two_sided_maxdiff'+sfx] = float(eb); out['flux_jump_slots'+sfx] = int(jump.sum()); print('two-sided flux mismatch', eb, 'slots across a level jump', int(jump.sum())); assert eb < 1e-12 and jump.sum() > 0
    # (c) total integral changes only through the walls
    fw = ad.w; wallflux = float(((Fn-Dn)*fw*wsl[..., None]*wall[..., None]*(2.**-lev)[:, None, None, None]).sum())
    for name, s_ in (('polynomial_only', dict(st, isd=np.zeros(L, bool), Cp=np.where(st['isd'][:, None, None], dg.project(ad.ref3, 2, lev, idx, u0fn, 1)[:, 0], st['Cp']), tab=None)), ('mixed', st)):
        th, Cp, m, act, _ = ad.pack(s_); uf, up, dn, dp, Fn, Dn = (np.asarray(o)[:L] for o in ad.flux_debug(th, Cp, m)); wallflux = float(((Fn-Dn)*fw*wsl[..., None]*wall[..., None]*(2.**-lev)[:, None, None, None]).sum())
        dth, dC = ad.rate(th, Cp, m); eps = 1e-6; I = [ad.integral(ad.unpack(dict(s_), th+sgn*eps*dth, Cp+sgn*eps*dC, act)) for sgn in (1., -1.)]; rate = (I[0]-I[1])/(2*eps)      # d/dt of the integral from the solver's own rate (central difference along the rate; exact for polynomial leaves)
        scale = float((np.abs(Fn)*fw*wsl[..., None]*(2.**-lev)[:, None, None, None]).sum()); e = abs(rate+wallflux)/scale; out[f'conservation_{name}_relative{sfx}'] = float(e); print('d/dt integral + wall flux, relative to total |flux|:', name, e, 'rate', rate, 'wall', -wallflux)
        assert e < (1e-9 if name == 'polynomial_only' else 1e-4)


def test_flux_interp(): test_flux('interp')


def field(ad, st): return ad.render(st)


def test_transfer():
    for f32 in (False, True):
        ad = A.Adaptive(params, f32=f32); ad.reset_stats(); tag = 'single' if f32 else 'double'
        # polynomial: split then merge is the identity
        lev, idx = T.uniform(3, 2); rng = np.random.default_rng(1); st = ad.new_state(lev, idx, dg.project(ad.ref3, 2, lev, idx, u0fn, 1)[:, 0]); I0 = ad.integral(st)
        s1, ch = ad.regrid(st, rng.random(64) < .3, np.zeros(64, bool)); I1 = ad.integral(s1); s2, _ = ad.regrid(s1, np.zeros(len(s1['lev']), bool), s1['lev'] == 4); I2 = ad.integral(s2)
        e = np.abs(s2['Cp']-st['Cp']).max(); out[f'poly_split_merge_maxdiff_{tag}'] = float(e); out[f'poly_integral_drift_{tag}'] = float(max(abs(I1-I0), abs(I2-I0))); print('poly split-merge', e, 'integral drift', abs(I1-I0), abs(I2-I0)); assert e < 1e-12 and max(abs(I1-I0), abs(I2-I0)) < 1e-13 and len(s2['lev']) == 64
        # decoder leaves: switch (poly -> decoder), split (decoder -> poly / decoder children), merge back to a decoder parent, switch back
        for tdn in (1e-3, 1e-5):                      # children mostly polynomial / children mostly decoder
            st = ad.new_state(lev, idx, dg.project(ad.ref3, 2, lev, idx, u0fn, 1)[:, 0]); top = np.sqrt((st['Cp']**2*(np.indices((4, 4)).max(0) == 3)).sum((1, 2))); d = np.flatnonzero(top > 3e-3)
            st, err = ad.to_decoder(st, d, switch=False); I1 = ad.integral(st); F1 = field(ad, st); umax = np.abs(F1).max()
            ad.tol_dn = tdn; s2, _ = ad.regrid(st, st['isd'].copy(), np.zeros(64, bool), umax=umax); I2 = ad.integral(s2); F2 = field(ad, s2); nd2 = int(s2['isd'].sum()); np2 = int((s2['lev'] == 4).sum())-nd2
            # merge every split group back into a decoder parent (fit of the union)
            par = {}; lev2, idx2 = s2['lev'], s2['idx']; pk = T.key(lev2-1, idx2 >> 1); means = s2['Cp'][:, 0, 0].copy(); means[s2['isd']] = ad.qmean(s2['th'][s2['isd']], lev2[s2['isd']])
            for k in np.unique(pk[lev2 == 4]):
                g = np.flatnonzero(pk == k); P4 = ad.leaf_pixels(s2, g); h = P4[0].shape[0]; P = np.zeros((2*h, 2*h))
                for r_, Pc in zip(g, P4): a_, b_ = int(idx2[r_, 0] & 1), int(idx2[r_, 1] & 1); P[a_*h:(a_+1)*h, b_*h:(b_+1)*h] = Pc
                t_, _ = ad.fit([P], [3], np.asarray([means[g].mean()]), switch=False); par[int(k)] = t_[0]
            s3, _ = ad.regrid(s2, np.zeros(len(lev2), bool), lev2 == 4, prefit=par); I3 = ad.integral(s3); F3 = field(ad, s3)
            S = ad.measure(s3); s4 = dict(s3); dn = s3['isd'].copy(); s4['Cp'] = s3['Cp'].copy(); s4['Cp'][dn] = S['low'][dn]; s4['Cp'][dn, 0, 0] = ad.qmean(s3['th'][dn], s3['lev'][dn]); s4['isd'] = np.zeros(64, bool); s4['tab'] = None; I4 = ad.integral(s4)
            rel = lambda a_, b_: float(np.sqrt(((a_-b_)**2).mean())/np.sqrt((b_**2).mean()))
            rec = dict(decoder_leaves=len(d), initial_fit_rms=float(err.max()), children_decoder=nd2, children_polynomial=np2, field_change_after_split=rel(F2, F1), field_change_after_split_and_merge=rel(F3, F1),
                       integral_drift_switch=abs(I1-I0), integral_drift_split=abs(I2-I1), integral_drift_merge=abs(I3-I2), integral_drift_switch_back=abs(I4-I3), integral=I0)
            out[f'decoder_transfer_{tag}_children_{"polynomial" if tdn > 1e-4 else "decoder"}'] = rec; print('decoder transfer', tag, tdn, rec)
            assert max(rec['integral_drift_switch'], rec['integral_drift_split'], rec['integral_drift_merge'], rec['integral_drift_switch_back']) < 1e-12
            assert rec['field_change_after_split_and_merge'] < 1e-2 and len(s3['lev']) == 64 and s3['isd'].sum() == len(d)


if __name__ == '__main__':
    which = sys.argv[1:] or ['transfer', 'flux', 'uniform']
    for w in which: globals()['test_'+w](); print('PASS', w, flush=True)
    os.makedirs(f'{A.HERE}/out', exist_ok=True); p = f'{A.HERE}/out/tests.json'; old = json.load(open(p)) if os.path.exists(p) else {}; old.update(out); old['passed'] = sorted(set(old.get('passed', []))|set(which)); json.dump(old, open(p, 'w'), indent=1)
