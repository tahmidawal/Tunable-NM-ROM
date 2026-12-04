"""Held-out evaluation of one decoder (development cases only; the reference is used for fitting targets and scoring, never inside a solve).

  python deval.py --out DIR --models name=path[,name=path...] [--parts stage0,deriv,fixed]

For every model, writes DIR/<name>_stage0.json, DIR/<name>_deriv.json, DIR/<name>_fixed.json (and DIR/<name>_leaf.npz).
`path` may be `old` (= nonlinear/out/model_k8.pkl, the value-loss decoder) or a file; SHARE/ is replaced by $PTB_SHARED/dv/.

stage0  As nonlinear/evaluate.py + report.py: every leaf of uniform tilings (levels 3-6) of the five evolved fields of each
        development case is fitted (encoder guess, 20 Levenberg-Marquardt iterations on the leaf pixels, value only). Error by level,
        and unknowns of the best per-leaf tiling for 3% / 1% / 0.3% (decoder leaves only; decoder or degree-3 polynomial per leaf).
deriv   As nonlinear/ridge.py, at every output and at levels 3 and 4: with every leaf on that best value fit, the error of the
        decoder field's value, gradient and Laplacian at the solver's 16 x 16 Gauss nodes, the share of the exact du/dt outside the
        tangent space, and the error of the solver's rate (volume terms only; with face terms).
diag    The level-3 solve with every leaf a decoder leaf, repeated in double precision and with half the time step, with the anatomy of
        its error (which leaf, its scale and latent).
fixed   The fixed-uniform-tree solver nonlinear/msolve.py (class Strong, single-precision network) at levels 3 and 4: mixed leaves
        (the stage-1b setting) and every leaf a decoder leaf. Warm seconds are the second solve in the process.
"""
import sys, os, json, time, pickle, argparse
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dmodel as DM
from dmodel import M
import common as C, msolve as MS
from bench import burgers_cases as B, score as SC, refs as R

K = 8; CASES = ['devB_pulse', 'devC_ridge', 'devD_two_pulses', 'devA_smooth']; TOLS = [.03, .01, .003]; TT = range(1, 6)
QUICK = bool(os.environ.get('DV_QUICK'))                     # local smoke test only
if QUICK: CASES = ['devC_ridge']
GPU = os.popen('nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null').read().strip()


# ----------------------------------------------------------------------------------------------------------------- stage 0
def fit_maker(params, l, iters=20):
    FT = jnp.float32; m = C.N >> l; st = 2 if l == 3 else 1; c = float(M.cfeat(l)); p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params); pfit = jax.tree_util.tree_map(lambda x: x.astype(FT), p64['dec'])
    def grid(st_=1):
        x = (np.arange(m)+.5)/m; x = x[st_//2::st_]; X, Y = np.meshgrid(x, x, indexing='ij'); return jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1))
    xf = grid(st).astype(FT); xa = grid()
    def model(p, th, x): return th[K]+th[K+1]*M.decode(p, th[:K], c, x)
    def fit1(th, y):
        res = lambda t: model(pfit, t, xf)-y; cost = lambda t: (res(t).astype(jnp.float64)**2).sum()
        def body(carry, _):
            t, lam, f = carry; r = res(t).astype(jnp.float64); J = jax.jacfwd(res)(t).astype(jnp.float64); A = J.T@J; g = J.T@r
            d = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -g); tn = t+d.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
            return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
        return jax.lax.scan(body, (th, 1e-2, cost(th)), None, length=iters)[0][0]
    @jax.jit
    def run(P):
        Y, a, s = M.normalize(P); z = M.encode(p64['enc'][str(l)], Y); th0 = jnp.concatenate([z, jnp.zeros((len(P), 1)), jnp.ones((len(P), 1))], 1)
        Yf = Y[:, st//2::st, st//2::st].reshape(len(P), -1); Ya = Y.reshape(len(P), -1)
        th = jax.vmap(fit1)(th0.astype(FT), Yf.astype(FT)).astype(jnp.float64); r = lambda t: ((jax.vmap(lambda tt: model(p64['dec'], tt, xa))(t)-Ya)**2).sum(1)*s**2
        return r(th0), r(th), th
    return run


def tiling(opts, lam):
    best = None
    for l in [7, 6, 5, 4, 3]:
        n = 1 << l; cur = None
        if best is not None:
            ch = lambda a_: a_.reshape(n, 2, n, 2).sum((1, 3)); cur = dict(res=ch(best['res']), cost=ch(best['cost']), lev=best['lev'])
        for res, cost in opts.get(l, []):
            new = dict(res=res.reshape(n, n), cost=np.full((n, n), float(cost)), lev=np.full((128, 128), l))
            if cur is None: cur = new; continue
            take = new['res']+lam*new['cost'] < cur['res']+lam*cur['cost']; tk = np.kron(take, np.ones((128//n, 128//n), bool))
            cur = dict(res=np.where(take, new['res'], cur['res']), cost=np.where(take, new['cost'], cur['cost']), lev=np.where(tk, l, cur['lev']))
        best = cur
    return best


def tsolve(opts, tol, E):
    target = tol**2*E; lo, hi = -14., 4.; found = None; b0 = tiling(opts, 0.)
    if b0 is None or b0['res'].sum() > target: return None
    for _ in range(36):
        mid = .5*(lo+hi); b = tiling(opts, 10.**mid*E)
        if b['res'].sum() <= target: found = b; lo = mid
        else: hi = mid
    found = found or b0
    return dict(unknowns=float(found['cost'].sum()), deepest=int(found['lev'].max()), error=float(np.sqrt(found['res'].sum()/E)))


def stage0(params, name, out):
    runs = {l: fit_maker(params, l) for l in C.LEVELS}; chunk = {3: 32, 4: 128, 5: 256, 6: 512}; Z = {}; t0 = time.time()
    for case in CASES:
        for k, u in enumerate(C.dev_fields(case), 1):
            Z[f'{case}|t{k}|energy'] = (u**2).sum()
            for l in range(3, 8): Z[f'{case}|t{k}|L{l}|p3'] = C.poly_resid(C.patches(u, l), 3)
            for l in C.LEVELS:
                P = C.patches(u, l); v = P.var((1, 2)); o = np.argsort(v); act = np.sort(o[np.cumsum(v[o]) > 1e-10*(u**2).mean()*len(v)]); pad = (-len(act)) % chunk[l]; idx = np.concatenate([act, np.full(pad, act[0])])
                flat = ((P-P.mean((1, 2), keepdims=True))**2).sum((1, 2)); re = flat.copy(); rd = flat.copy(); lat = np.zeros((len(P), K+2))
                for a_ in range(0, len(idx), chunk[l]):
                    i = idx[a_:a_+chunk[l]]; e, d, th = runs[l](jnp.asarray(P[i])); e = np.asarray(e); d = np.asarray(d)
                    re[i] = e; rd[i] = np.where(np.isfinite(d), np.minimum(d, e), e); lat[i] = np.asarray(th)
                Z[f'{case}|t{k}|L{l}|enc'] = re; Z[f'{case}|t{k}|L{l}|dec'] = rd; Z[f'{case}|t{k}|L{l}|lat'] = lat
            print(name, case, f't{k}', ' '.join(f'L{l} {100*np.sqrt(Z[f"{case}|t{k}|L{l}|dec"].sum()/Z[f"{case}|t{k}|energy"]):.3f}%' for l in C.LEVELS), f'{time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(f'{out}/{name}_leaf.npz', **{k_: (v_.astype(np.float32) if k_.endswith('lat') else v_) for k_, v_ in Z.items() if '|p3' not in k_})
    err = lambda c, k, l, r: float(np.sqrt(Z[f'{c}|t{k}|L{l}|{r}'].sum()/Z[f'{c}|t{k}|energy'])); res = dict(model=name, uniform={}, tiling={}, gpu=GPU)
    VAR = {'polynomial p3': (lambda l: ([('p3', 16)] if l <= 7 else [])), 'decoder only': (lambda l: ([('dec', K+2)] if l <= 6 else [])), 'mix': (lambda l: [('p3', 16)]+([('dec', K+2)] if l <= 6 else []))}
    for c in CASES:
        res['uniform'][c] = {r: {l: max(err(c, k, l, r) for k in TT) for l in ([3, 4, 5, 6, 7] if r == 'p3' else C.LEVELS)} for r in ['p3', 'enc', 'dec']}; res['tiling'][c] = {}
        for v, f in VAR.items():
            res['tiling'][c][v] = {}
            for tol in TOLS:
                mk = lambda k, cap: {l: [(Z[f'{c}|t{k}|L{l}|{r}'], cost) for r, cost in f(l)] for l in range(3, cap+1)}
                rows = [tsolve(mk(k, 7), tol, float(Z[f'{c}|t{k}|energy'])) for k in TT]
                if any(r is None for r in rows): res['tiling'][c][v][str(tol)] = dict(reached=False); continue
                d = dict(reached=True, unknowns=max(r['unknowns'] for r in rows), deepest=max(r['deepest'] for r in rows))
                for cap in range(3, 8):
                    rc = [tsolve(mk(k, cap), tol, float(Z[f'{c}|t{k}|energy'])) for k in TT]
                    if all(r is not None for r in rc): d.update(cap=cap, cap_unknowns=max(r['unknowns'] for r in rc)); break
                res['tiling'][c][v][str(tol)] = d
    json.dump(res, open(f'{out}/{name}_stage0.json', 'w'), indent=1); return Z


# ----------------------------------------------------------------------------------------------------------------- derivatives / tangent space
def deriv(params, name, out, Z):
    rows = []; nq = 16
    for l in (3, 4):
        n = 1 << l; h = 1./n; sv = MS.Strong(params, l, nq, f32=False); w = sv.vw; nv = nq*nq; nrm = lambda F: float(np.sqrt((w*F**2).sum()))
        lay = lambda F: F.reshape(n, nq, n, nq).transpose(0, 2, 1, 3).reshape(n*n, nq*nq); xs = ((np.arange(n)[:, None]+sv.nodes[None])*h).ravel()
        for case in CASES[:3]:
            bb = np.load(f'{C.DEV}/{case}_nu0.001.npz')['coefficients']; fields = C.dev_fields(case); kk = np.arange(1, bb.shape[-1]+1)*np.pi; S = np.sin(np.outer(xs, kk)); Cs = np.cos(np.outer(xs, kk))*kk
            for k in TT:
                b = bb[k]; P = C.patches(fields[k-1], l); t = Z[f'{case}|t{k}|L{l}|lat'].astype(np.float64); a0 = P.mean((1, 2)); s0 = P.std((1, 2))+1e-12
                th = np.concatenate([t[:, :K], (a0+s0*t[:, K])[:, None], (s0*t[:, K+1])[:, None]], 1); act = np.arange(sv.L); Cp = np.zeros((sv.Lp, 4, 4)); a, tj, v = sv.pack(act, th)
                u = lay(S@b@S.T); ux = lay(Cs@b@S.T); uy = lay(S@b@Cs.T); lap = lay(-(S*kk**2)@b@S.T-S@b@(S*kk**2).T); adv = -u*(ux+uy); ut = adv+C.NU*lap
                ud, dud, lapd, uf, dn, gv, Jz = (np.asarray(o) for o in sv.fields(tj, jnp.asarray(Cp), a)); ud, dud, lapd = ud[:sv.L], dud[:sv.L], lapd[:sv.L]; advd = -ud*(dud[..., 0]+dud[..., 1]); rd = advd+C.NU*lapd
                J = np.concatenate([th[:, K+1, None, None]*Jz[:sv.L, :nv], np.ones((sv.L, nv, 1)), gv[:sv.L, :nv, None]], -1); A = np.einsum('nqi,q,nqj->nij', J, w, J); reg = 1e-10*np.einsum('nii->n', A)[:, None, None]*np.eye(K+2)/(K+2)+1e-300*np.eye(K+2)
                proj = lambda F: np.linalg.solve(A+reg, np.einsum('nqi,q,nq->ni', J, w, F)[..., None])[..., 0]; app = lambda c_: np.einsum('nqi,ni->nq', J, c_)
                orc = proj(ut); vol = proj(rd); full = np.asarray(sv.rate(tj, jnp.asarray(Cp), a, v)[0])[:sv.L]
                row = dict(model=name, case=case, level=l, output=k, nq=nq, value_error=nrm(ud-u)/nrm(u), gradient_error=float(np.sqrt((w*((dud[..., 0]-ux)**2+(dud[..., 1]-uy)**2)).sum()/(w*(ux**2+uy**2)).sum())), laplacian_error=nrm(lapd-lap)/nrm(lap),
                           advective_term_error_over_dudt=nrm(advd-adv)/nrm(ut), diffusive_term_error_over_dudt=C.NU*nrm(lapd-lap)/nrm(ut), volume_rhs_error_over_dudt=nrm(rd-ut)/nrm(ut),
                           exact_dudt_outside_tangent=nrm(ut-app(orc))/nrm(ut), rate_error_volume_only=nrm(app(vol-orc))/nrm(ut), rate_error_with_faces=nrm(app(full-orc))/nrm(ut))
                rows.append(row); print(name, case, f'L{l} t{k}', ' '.join(f'{a_} {100*row[b_]:.2f}%' for a_, b_ in (('val', 'value_error'), ('grad', 'gradient_error'), ('lap', 'laplacian_error'), ('outside', 'exact_dudt_outside_tangent'), ('rate', 'rate_error_volume_only'), ('rate+faces', 'rate_error_with_faces'))), flush=True)
    json.dump(rows, open(f'{out}/{name}_deriv.json', 'w'), indent=1)


# ----------------------------------------------------------------------------------------------------------------- fixed-tree solves
def fixed(params, name, out, plan=((3, .0025, 1), (3, .0025, 0), (4, .00125, 1), (4, .00125, 0)), repeats=2):
    rows = []; NU = C.NU; x = (np.arange(C.N)+.5)/C.N
    for level, dt, mixed in plan:
        sv = MS.Strong(params, level, 16, nu=NU, f32=True, damp=1e-10, penalty=10., fit_iters=10, tol_up=3e-3, tol_dn=1e-3)
        for case in (['devC'] if QUICK else ['devB', 'devC', 'devD']):
            z, row = R.load(C.DEV, case, NU); b = z['coefficients']; S = SC.sines(x, b.shape[-1]); ref = [S@b[k]@S.T for k in range(6)]; u0fn = lambda pts: B.initial(pts, row['definition']); u0 = B.initial2d(x[:, None], x[None, :], row['definition'])
            rec = dict(model=name, case=row['case'], level=level, dt=dt, mixed=mixed, nq=16, precision='single (network only)', gpu=GPU, status='ok')
            for rep in range(repeats):
                saved, info = sv.run(u0fn, u0, dt, B.OUTPUTS, mixed=bool(mixed), check=5, dwell=4)
                if rep == 0: rec['cold_seconds'] = info['wall']
            rec.update(info); rec['warm_seconds'] = rec.pop('wall'); rec['errors'] = [float(np.sqrt(((sv.render(*s)-ref[k])**2).mean())/SC.reference_norm(b[k])) for k, s in enumerate(saved)]
            rec['decoder_leaves_at_outputs'] = [int(len(s[0])) for s in saved]
            if info['ok']: rec['worst_evolved'] = max(rec['errors'][1:])
            else: rec.update(status='blew up (non-finite)', reached_output=len(saved)-1)
            rows.append(rec); json.dump(rows, open(f'{out}/{name}_fixed.json', 'w'), indent=1)
            print(name, rec['case'], f'L{level} dt{dt} mixed{mixed}', rec['status'], 'err%', [round(100*e, 2) for e in rec['errors']], 'dec leaves', rec['decoder_leaves_at_outputs'], 'unknowns', round(rec['mean_unknowns']), 'warm', round(rec['warm_seconds'], 2), flush=True)


# ----------------------------------------------------------------------------------------------------------------- anatomy of the level-3 all-decoder solve
def diag(params, name, out, level=3, variants=((1, .0025), (0, .0025), (1, .00125), (1, .000625))):
    """Every leaf a decoder leaf, time step and network precision varied (f32, dt). Per output: error, the leaf with the largest error and its share
    of the squared error, that leaf's scale s and largest latent, the largest latent anywhere, worst conditioning and largest tangent residual."""
    rows = []; x = (np.arange(C.N)+.5)/C.N
    for f32, dt in variants:
        sv = MS.Strong(params, level, 16, f32=bool(f32), penalty=10.)
        for case in (['devC'] if QUICK else ['devB', 'devC', 'devD']):
            z, row = R.load(C.DEV, case, C.NU); b = z['coefficients']; S = SC.sines(x, b.shape[-1]); ref = [S@b[k]@S.T for k in range(6)]; u0fn = lambda pts: B.initial(pts, row['definition']); u0 = B.initial2d(x[:, None], x[None, :], row['definition'])
            saved, info = sv.run(u0fn, u0, dt, B.OUTPUTS, mixed=False); outs = []
            for k, s in enumerate(saved):
                U = sv.render(*s); e2 = C.patches((U-ref[k])**2, level).sum((1, 2)); a, t, v = sv.pack(s[0], s[1]); _, _, res, cn = sv.rate(t, jnp.asarray(s[2]), a, v); w = int(np.argmax(e2)); th = s[1]
                outs.append(dict(error=float(np.sqrt(((U-ref[k])**2).mean())/SC.reference_norm(b[k])), worst_leaf=[w >> level, w & ((1 << level)-1)], worst_leaf_share=float(e2[w]/e2.sum()), latent_max=float(np.abs(th[:, :K]).max()),
                                 latent_max_worst_leaf=float(np.abs(th[w, :K]).max()), scale_worst_leaf=float(th[w, K+1]), scale_min=float(np.abs(th[:, K+1]).min()), cond_max=float(np.asarray(cn).max()), tangent_residual_max=float(np.asarray(res).max())))
            rows.append(dict(model=name, case=row['case'], level=level, f32=f32, dt=dt, ok=bool(info['ok']), gpu=GPU, outputs=outs)); json.dump(rows, open(f'{out}/{name}_diag.json', 'w'), indent=1)
            print(name, row['case'], f'L{level} f32={f32} dt={dt}', 'err%', [round(100*o['error'], 2) for o in outs], 'worst-leaf share', [round(o['worst_leaf_share'], 2) for o in outs], 's', [round(o['scale_worst_leaf'], 3) for o in outs], '|z|', [round(o['latent_max_worst_leaf'], 1) for o in outs], flush=True)


def load(path):
    path = f'{C.HERE}/out/model_k8.pkl' if path == 'old' else path.replace('SHARE/', os.environ.get('PTB_SHARED', '')+'/dv/').replace('HERE/', HERE+'/')
    return pickle.load(open(path, 'rb'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--models', required=True); ap.add_argument('--parts', default='stage0,deriv,fixed,diag'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for item in a.models.split(','):
        name, path = item.split('='); params = load(path); DM.patch_widths(params); parts = a.parts.split(',')
        if 'stage0' in parts: Z = stage0(params, name, a.out)
        elif 'deriv' in parts: Z = dict(np.load(f'{a.out}/{name}_leaf.npz'))
        if 'deriv' in parts: deriv(params, name, a.out, Z)
        if 'fixed' in parts: fixed(params, name, a.out, **(dict(plan=((3, .0025, 1),)) if QUICK else {}))
        if 'diag' in parts: diag(params, name, a.out)
