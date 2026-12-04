"""Unified head+correction reduced model on Burgers 2D: c = T^{-1} h(z) + E beta.

c are coefficients on the ordered bank G = features @ T (R=512). Residual, tests, sign-upwind
advection and LM are those of `core.py` (jcp-width-deploy, byte-identical). The legacy span
solver `core.make_solver` runs in the same job as a control. Large arrays are JIT arguments.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pickle, subprocess, time
from pathlib import Path
os.environ.setdefault('JAX_ENABLE_X64', 'true')
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import core as C
from core import e
import sep_common as sc

HERE = Path(__file__).resolve().parent


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.ndarray, jax.Array)):
        return clean(np.asarray(v).tolist())
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(value), indent=1, allow_nan=False) + '\n')
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ LM -------------
def lm_core(evaluate, w0, gtol, budget):
    """core.make_solver's LM (Marquardt diag damping, strict decrease, Frobenius
    stationarity), with dead (all-zero) Jacobian columns pinned by a unit diagonal."""
    def stationarity(r, J):
        # Column-normalised (as the NS lane): invariant to column scaling, so a large
        # penalty block cannot make it pass trivially (AMENDMENT-1).
        cols = jnp.maximum(jnp.linalg.norm(J, axis=0), 1e-30)
        return jnp.max(jnp.abs(J.T @ r) / cols) / jnp.maximum(jnp.linalg.norm(r), 1e-30)
    r, J = evaluate(w0)
    rn, gn = jnp.linalg.norm(r), stationarity(r, J)
    reason = jnp.where(gn <= gtol, 1, 0).astype(jnp.int32)

    def body(s):
        w, r, J, rn, gn, damping, it, reason, rejected = s
        H, g = J.T @ J, J.T @ r
        dead = (jnp.diag(H) == 0).astype(H.dtype)
        delta = jnp.linalg.solve(H + jnp.diag(damping * (jnp.diag(H) + 1e-30) + dead), -g)
        cand = w + delta
        r2, J2 = evaluate(cand)
        rn2 = jnp.linalg.norm(r2)
        finite = jnp.all(jnp.isfinite(delta)) & jnp.isfinite(rn2)
        # round-off acceptance of the NS lane's LM (AMENDMENT-4): a step that does not increase the
        # objective beyond 1024 eps, halves the stationarity and is tiny, once already near-stationary
        g2 = stationarity(r2, J2)
        cost, cost2 = .5 * rn * rn, .5 * rn2 * rn2
        band = 1024 * jnp.finfo(jnp.float64).eps * jnp.maximum(jnp.maximum(cost, cost2), 1e-300)
        roundoff = finite & (gn <= 1e-5) & (cost2 <= cost + band) & (g2 <= .5 * gn) & \
            (jnp.linalg.norm(delta) <= 1e-6 * (1 + jnp.linalg.norm(w)))
        accept = finite & ((rn2 < rn) | roundoff)
        w = jnp.where(accept, cand, w); r = jnp.where(accept, r2, r); J = jnp.where(accept, J2, J)
        rn = jnp.where(accept, rn2, rn)
        gn = stationarity(r, J)
        tiny = jnp.linalg.norm(delta) <= 1e-14 * (1 + jnp.linalg.norm(w))
        reason = jnp.where(gn <= gtol, 1, jnp.where(tiny, 2, jnp.where((~finite) | ((~accept) & (damping >= 1e14)), 3, 0))).astype(jnp.int32)
        damping = jnp.where(accept, jnp.maximum(damping / 3, 1e-12), jnp.minimum(damping * 10, 1e14))
        return w, r, J, rn, gn, damping, it + 1, reason, rejected + (~accept)
    s = jax.lax.while_loop(lambda s: (s[6] < budget) & (s[7] == 0), body,
                           (w0, r, J, rn, gn, jnp.float64(1e-3), jnp.int32(0), reason, jnp.int32(0)))
    w, r, J, rn, gn, damping, it, reason, rejected = s
    reason = jnp.where(reason == 0, 4, reason)
    return w, jnp.array([it, reason, gn, rn, rejected, damping])


# ------------------------------------------------------------- model ---------------
def head_coeff(params, Tinv, z):
    return Tinv @ sc.head(params, z)


def make_rollout(n, dt, steps, budget, kk, p, method):
    """Jitted rollout of w=[z(kk), beta(p)]; kk=0 means no head part (span)."""
    def coeff(w, params, Tinv, E):
        c = E @ w[kk:]
        return c + head_coeff(params, Tinv, w[:kk]) if kk else c

    def residual(w, prev, nu, data, params, Tinv, E, pen):
        c = coeff(w, params, Tinv, E)
        r, Jc = C.value_jac(c, prev, nu, data, n, dt)
        blocks = [Jc @ (Tinv @ jax.jacfwd(lambda z: sc.head(params, z))(w[:kk]))] if kk else []
        J = jnp.concatenate(blocks + [Jc @ E], axis=1)
        Jp = jnp.concatenate(([jnp.zeros((pen.shape[0], kk))] if kk else []) + [pen], axis=1)
        return jnp.concatenate((r, pen @ w[kk:])), jnp.concatenate((J, Jp), axis=0)

    def visible(c, prev, nu, data, Rmass, Rinv, tau):
        _, Jc = C.value_jac(c, prev, nu, data, n, dt)
        B = Jc @ Rinv
        ev, V = jnp.linalg.eigh(B.T @ B)          # 512x512 Gram: cheaper than an SVD of 8192x512
        sv = jnp.sqrt(jnp.maximum(ev, 0.))
        keep = (sv >= tau * sv[-1]).astype(c.dtype)
        V = V * keep[None, :]
        return Rinv @ V, V, keep.sum()

    def run(w0, nu, data, params, Tinv, E0, pen, Rmass, Rinv, tau, gtol):
        def step(carry, _):
            w, E = carry
            prev = coeff(w, params, Tinv, E)
            if method == 'B':
                E, V, kept = visible(prev, prev, nu, data, Rmass, Rinv, tau)
                d = prev - (head_coeff(params, Tinv, w[:kk]) if kk else 0.)
                w = jnp.concatenate((w[:kk], V.T @ (Rmass @ d)))
            else:
                kept = jnp.float64(E.shape[1])
            wn, stats = lm_core(lambda x: residual(x, prev, nu, data, params, Tinv, E, pen), w, gtol, budget)
            cn = coeff(wn, params, Tinv, E)
            return (wn, E), (cn, wn, stats, kept)
        c0 = coeff(w0, params, Tinv, E0)
        _, (cs, ws, stats, kept) = jax.lax.scan(step, (w0, E0), None, length=steps)
        return jnp.concatenate((c0[None], cs)), ws, stats, kept
    return jax.jit(run), jax.jit(residual)


def fit_head(params, Tinv, Rmass, target, seeds, gtol, budget):
    """Multistart LM of min ||Rmass (T^{-1} h(z) - target)|| (physical L2 of the bank field)."""
    def ev(z):
        hc = head_coeff(params, Tinv, z)
        J = Rmass @ (Tinv @ jax.jacfwd(lambda q: sc.head(params, q))(z))
        return Rmass @ (hc - target), J
    fit = jax.jit(lambda z0, g: lm_core(ev, z0, g, budget))
    res = [fit(jnp.asarray(s), gtol) for s in seeds]
    costs = [float(r[1][3]) for r in res]
    i = int(np.argmin(costs))
    return np.asarray(res[i][0]), dict(costs=costs, best=i, reason=int(res[i][1][1]), stationarity=float(res[i][1][2]),
                                      iterations=int(res[i][1][0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    assert jax.default_backend() == 'gpu' and jax.config.jax_enable_x64
    assert os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    n, width, M, dt = cfg['n'], cfg['width'], cfg['rows'], cfg['dt']
    steps = int(round(cfg['horizon'] / dt))
    # ---- cohort
    dev = np.concatenate((e.params_draw(7090702, 4), e.params_draw(911702, 2)))
    ref = np.asarray(json.loads((HERE / 'configs/width_r512.json').read_text())['local_parameter_reference'])
    ulp = np.abs(dev.view(np.int64) - ref.view(np.int64))
    assert np.array_equal(dev[:, :4], ref[:, :4]) and ulp[:, 4].max() <= 4, 'dev6 identity'
    if cfg['cohort'] == 'dev6':
        physical = dev
    elif cfg['cohort'] == 'fresh8':
        physical = e.params_draw(2026111902, 8)
        assert not any(np.any(np.all(np.isclose(dev, row, rtol=0, atol=1e-14), axis=1)) for row in physical)
    else:   # round-2 fresh cohort (seed registered in configs before the run)
        assert cfg['cohort'] == 'fresh' and cfg['fresh_seed'] not in (7090702, 911702, 2026111902)
        physical = e.params_draw(cfg['fresh_seed'], cfg['fresh_count'])
        known = np.concatenate((dev, e.params_draw(2026111902, 8)))
        assert not any(np.any(np.all(np.isclose(known, row, rtol=0, atol=1e-14), axis=1)) for row in physical)
    ids = cfg.get('case_subset', list(range(len(physical))))
    report = dict(schema='unified-burgers-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'),
                  job_id=os.environ.get('SLURM_JOB_ID'), backend=jax.default_backend(), x64=True,
                  matmul_precision=os.environ['JAX_DEFAULT_MATMUL_PRECISION'],
                  gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(),
                  driver_sha256=sha(__file__), core_sha256=sha(HERE / 'core.py'),
                  checkpoint_sha256=sha(HERE / 'inputs/frozen.pkl'), rotation_sha256=sha(HERE / 'inputs/rotation_R512.npz'),
                  physical=physical, dev_parameter_ulp=ulp, cases=[])

    def save():
        report['elapsed_seconds'] = time.perf_counter() - start
        dump(args.out / 'summary.json', report)
    # ---- frozen bank, head, tests
    ck = pickle.load(open(HERE / 'inputs/frozen.pkl', 'rb'))
    params = jax.tree_util.tree_map(jnp.asarray, ck['params'])
    Ztr = np.asarray(ck['Z_tr']); del ck
    rot = np.load(HERE / 'inputs/rotation_R512.npz')
    T = rot['T'][:, :width]
    assert width == 512
    Tinv = np.linalg.inv(T)
    report['rotation_inverse_residual'] = float(np.abs(Tinv @ T - np.eye(width)).max())
    report['rotation_condition'] = float(np.linalg.cond(T))
    feature = jax.jit(lambda p, x, t: sc.features(p, x) @ t)
    xy = e.coords(n)
    G = jnp.concatenate([feature(params, jnp.asarray(xy[i:i + 2048]), jnp.asarray(T)) for i in range(0, len(xy), 2048)])
    modes, lam = C.mode_order(n, M)
    A = jax.jit(lambda g, m: C.project(g, m, n))(G, jnp.asarray(modes))
    data = jax.block_until_ready(dict(G=G, A=A, modes=jnp.asarray(modes), lam=jnp.asarray(lam)))
    Q, Rm = jnp.linalg.qr(G / n, mode='reduced')
    Rmass = np.asarray(Rm); Rinv = np.linalg.inv(Rmass)
    report['qr_orthogonality'] = float(jnp.linalg.norm(Q.T @ Q - jnp.eye(width)) / np.sqrt(width))
    colnorm = np.linalg.norm(Rmass, axis=0)
    sv = rot['singular_values'][:width]
    weights = (sv[0] / sv) * colnorm
    report['singular_values_sorted'] = bool(np.all(np.diff(sv) <= 0))
    Tj, Rj, Rinvj = jnp.asarray(Tinv), jnp.asarray(Rmass), jnp.asarray(Rinv)
    hc_all = np.concatenate([np.asarray(jax.jit(jax.vmap(lambda z: Rj @ head_coeff(params, Tj, z)))(jnp.asarray(Ztr[i:i + 8192])))
                             for i in range(0, len(Ztr), 8192)])
    # ---- solvers
    legacy = C.make_solver(n, dt, steps, cfg['budget'])
    reference_fn = C.make_reference(n, dt, steps, True)
    metric_fn = jax.jit(lambda f, r: C.field_metrics(f, r, n))
    rollouts = {}
    gt, gtt = cfg['solver_gtols']['tight'], cfg['solver_gtols']['tighter']
    for ci in ids:
        par = physical[ci]
        nu = float(par[-1])
        u0 = jnp.asarray(e.initial(n, par))
        refs, refstat = [], []
        for ntol, ltol in cfg['reference_tolerances']:
            fld, it, res, _ = jax.block_until_ready(reference_fn(u0, nu, ntol, ltol))
            refs.append(np.asarray(fld)); refstat.append(dict(max_residual=float(np.max(res)), max_iterations=int(np.max(it))))
        reference = refs[1]
        norm0 = float(np.linalg.norm(reference[0]))
        ref_dis = float(np.max(np.linalg.norm(refs[0] - refs[1], axis=1)) / norm0)
        ref_ok = all(s['max_residual'] <= 1e-10 and s['max_iterations'] < 20 for s in refstat) and ref_dis <= cfg['reference_max_disagreement']
        del refs
        rhs = Q.T @ (jnp.asarray(reference).T / n)
        proj = np.asarray(jax.scipy.linalg.solve_triangular(Rm, rhs, lower=False).T)  # (steps+1, 512)
        proj_err = np.linalg.norm(proj @ np.asarray(G).T - reference, axis=1) / norm0
        ct = proj[0]
        # ---- head fit (two tolerances), seeds nearest in the physical metric
        y = Rmass @ ct
        seeds = Ztr[np.argsort(np.sum((hc_all - y[None]) ** 2, axis=1))[:cfg['head_fit']['starts']]]
        fits = {g: fit_head(params, Tj, Rj, jnp.asarray(ct), seeds, g, cfg['head_fit']['budget']) for g in cfg['head_fit']['gtols']}
        z0, z0info = fits[min(cfg['head_fit']['gtols'])]
        zl, _ = fits[max(cfg['head_fit']['gtols'])]
        hc0 = np.asarray(head_coeff(params, Tj, jnp.asarray(z0)))
        fit_gap = float(np.linalg.norm(Rmass @ (hc0 - np.asarray(head_coeff(params, Tj, jnp.asarray(zl))))) * n / norm0)
        def floor_ok(info):  # AMENDMENT-3
            cs = np.asarray(info['costs']); spread = float(np.max(np.abs(cs - cs.min())) / max(cs.min(), 1e-300))
            return info['reason'] == 1 or (info['reason'] == 2 and info['stationarity'] <= 1e-8 and spread <= 1e-12)
        fit_ok = bool(floor_ok(z0info) and floor_ok(fits[max(cfg['head_fit']['gtols'])][1]) and fit_gap <= 1e-6)
        d = ct - hc0
        # sigma_hat: largest physical singular value of the tested full-span Jacobian at the start
        _, J0 = C.value_jac(jnp.asarray(hc0), jnp.asarray(hc0), nu, data, n, dt)
        sig0 = np.linalg.svd(np.asarray(J0) @ Rinv, compute_uv=False)
        sigma_hat = float(sig0[0])
        case = dict(index=ci, physical=par, reference_ok=bool(ref_ok), reference_disagreement=ref_dis, reference_stats=refstat,
                    head_fit=dict(qualified=fit_ok, tolerance_gap=fit_gap, **z0info),
                    head_initial_error=float(np.linalg.norm(np.asarray(G) @ hc0 - reference[0]) / norm0),
                    span_initial_error=float(proj_err[0]), projection_error=proj_err,
                    sigma_hat=sigma_hat, initial_span_singular_values=sig0, runs=[], legacy=[])
        report['cases'].append(case); save()
        fields = {}
        # ---- legacy span control (core.make_solver), native and common starts
        for tag, c0 in (('legacy_span', ct), ('legacy_span_common', hc0)):
            coeff, stats, _ = jax.block_until_ready(legacy(jnp.asarray(c0), nu, data, cfg.get('legacy_rows', M), gt))
            f = np.asarray(coeff) @ np.asarray(G).T
            err = np.linalg.norm(f - reference, axis=1) / norm0
            case['legacy'].append(dict(tag=tag, max_error=float(err.max()), errors=err,
                                       stationary=bool(np.all(np.asarray(stats)[:, 1] == 1))))
            fields[tag] = f
        # ---- arms
        for arm in cfg['arms']:
            m, kn, tag = arm['method'], arm.get('knob'), arm['tag']
            ra = arm.get('rows', M)   # round 2: per-arm test count (prefix of the M built tests)
            data_a = data if ra == M else dict(G=data['G'], A=data['A'][:ra], modes=data['modes'][:ra], lam=data['lam'][:ra])
            kk = 0 if m == 'span' else 16
            if m == 'head':
                p, E, pen = 0, np.zeros((width, 0)), np.zeros((0, 0))
            elif m == 'span':
                p, E, pen = width, np.eye(width), np.zeros((0, width))
            elif m in ('A', 'Aw'):
                P = Rmass if m == 'A' else np.diag(weights)
                p, E, pen = width, np.eye(width), kn * sigma_hat * P
            elif m == 'C':
                p, E, pen = kn, np.eye(width)[:, :kn], np.zeros((0, kn))
            elif m == 'B':
                p, E, pen = width, np.eye(width), np.zeros((0, width))
            # initial correction
            if m == 'span':
                beta0 = hc0 if arm['init'] == 'common' else ct
            elif arm['init'] == 'common' or m == 'head':
                beta0 = np.zeros(p)
            elif m in ('A', 'Aw'):
                Wm = Rmass if m == 'A' else np.diag(weights)
                RR = Rmass.T @ Rmass
                beta0 = np.linalg.solve(RR + kn ** 2 * Wm.T @ Wm, RR @ d)
            elif m == 'C':
                beta0 = np.linalg.lstsq(Rmass[:, :kn], Rmass @ d, rcond=None)[0] if kn else np.zeros(0)
            if m == 'B':
                _, Jb = C.value_jac(jnp.asarray(hc0), jnp.asarray(hc0), nu, data_a, n, dt)
                evb, Vb = np.linalg.eigh((np.asarray(Jb) @ Rinv).T @ (np.asarray(Jb) @ Rinv))
                svb = np.sqrt(np.maximum(evb, 0.))
                V = Vb * (svb >= kn * svb[-1])[None, :]
                E = Rinv @ V
                beta0 = np.zeros(width) if arm['init'] == 'common' else V.T @ (Rmass @ d)
            w0 = np.r_[z0 if kk else [], beta0]
            key = (kk, p, m)
            if key not in rollouts:
                rollouts[key] = make_rollout(n, dt, steps, cfg['budget'], kk, p, m)
            run, resid = rollouts[key]
            argv = (jnp.asarray(w0), nu, data_a, params, Tj, jnp.asarray(E), jnp.asarray(pen), Rj, Rinvj,
                    jnp.float64(kn if m == 'B' else 0.))
            res = {}
            for label, g in (('tight', gt), ('tight_rep', gt), ('tighter', gtt)):
                e.burn(.3)
                t0 = time.perf_counter()
                out = jax.block_until_ready(run(*argv, g))
                res[label] = (out, time.perf_counter() - t0)
            (cs, ws, stats, kept), _ = res['tight']
            f = np.asarray(cs) @ np.asarray(G).T
            ftt = np.asarray(res['tighter'][0][0]) @ np.asarray(G).T
            err = np.linalg.norm(f - reference, axis=1) / norm0
            gap = float(np.max(np.linalg.norm(f - ftt, axis=1)) / norm0)
            bound = min(1e-6, .01 * float(err.max())) if err.max() >= 1e-4 else 1e-6
            stats = np.asarray(stats)
            drift = np.linalg.norm(f - proj @ np.asarray(G).T, axis=1) / norm0
            # FD action of the unified residual at two reached states (non-B: fixed E)
            acts = []
            for ti in (1, steps // 2, steps):
                    wv = np.asarray(ws[ti - 1]); prev = np.asarray(cs[ti - 1])
                    Et = E
                    if m == 'B':  # the basis of step ti is a deterministic function of c_{ti-1}
                        _, Jb = C.value_jac(jnp.asarray(prev), jnp.asarray(prev), nu, data_a, n, dt)
                        evb, Vb = np.linalg.eigh((np.asarray(Jb) @ Rinv).T @ (np.asarray(Jb) @ Rinv))
                        Vk = Vb * (np.sqrt(np.maximum(evb, 0.)) >= kn * np.sqrt(max(evb[-1], 0.)))[None, :]
                        Et = Rinv @ Vk
                        # host eigenvectors may differ from the device ones by sign/rotation within the
                        # kept subspace: re-express the reached correction in this basis and require
                        # that it reproduces the reached state.
                        hz = np.asarray(head_coeff(params, Tj, jnp.asarray(wv[:16])))
                        wv = np.r_[wv[:16], Vk.T @ (Rmass @ (np.asarray(cs[ti]) - hz))]
                        if np.linalg.norm(np.asarray(cs[ti]) - (Et @ wv[16:] + hz)) > 1e-8 * np.linalg.norm(np.asarray(cs[ti])):
                            acts.append(np.inf); continue   # kept subspace does not contain the reached correction
                    r_, J_ = resid(jnp.asarray(wv), jnp.asarray(prev), nu, data_a, params, Tj, jnp.asarray(Et), jnp.asarray(pen))
                    dvec = np.random.default_rng(ti).normal(size=len(wv)); dvec /= np.linalg.norm(dvec)
                    an = (np.asarray(J_) @ dvec)[:M]
                    errs = []
                    for eps in (1e-4, 1e-5, 1e-6, 1e-7):
                        rp = resid(jnp.asarray(wv + eps * dvec), jnp.asarray(prev), nu, data_a, params, Tj, jnp.asarray(Et), jnp.asarray(pen))[0]
                        rm = resid(jnp.asarray(wv - eps * dvec), jnp.asarray(prev), nu, data_a, params, Tj, jnp.asarray(Et), jnp.asarray(pen))[0]
                        errs.append(float(np.linalg.norm(np.asarray(rp - rm)[:M] / (2 * eps) - an) / max(np.linalg.norm(an), 1e-300)))
                    acts.append(min(errs))
            item = dict(tag=tag, arm=arm, max_error=float(err.max()), initial_error=float(err[0]),
                        evolved_max_error=float(err[1:].max()), errors=err, drift=drift,
                        all_steps_stationary=bool(np.all(stats[:, 1] == 1)), max_stationarity=float(stats[:, 2].max()),
                        termination_counts={str(x): int(np.sum(stats[:, 1] == x)) for x in range(1, 5)},
                        lm_iterations=int(stats[:, 0].sum()), rejected=int(stats[:, 4].sum()),
                        solve_seconds_first=res['tight'][1], solve_seconds_warm=res['tight_rep'][1],
                        tighter_seconds=res['tighter'][1],
                        repeat_identical=bool(np.array_equal(np.asarray(cs), np.asarray(res['tight_rep'][0][0]))),
                        tight_tighter_gap=gap, tight_tighter_bound=bound, tight_tighter_pass=bool(gap <= bound),
                        tighter_max_error=float((np.linalg.norm(ftt - reference, axis=1) / norm0).max()),
                        jacobian_action=acts, jacobian_action_pass=bool(acts) and all(a <= 1e-5 for a in acts),
                        tighter_all_steps_stationary=bool(np.all(np.asarray(res['tighter'][0][2])[:, 1] == 1)),
                        tighter_termination_counts={str(x): int(np.sum(np.asarray(res['tighter'][0][2])[:, 1] == x)) for x in range(1, 5)},
                        tighter_max_stationarity=float(np.asarray(res['tighter'][0][2])[:, 2].max()),
                        tighter_failed_steps=[int(i) for i in np.nonzero(np.asarray(res['tighter'][0][2])[:, 1] != 1)[0]],
                        kept_directions=np.asarray(kept), unknowns=kk + p, rows=ra)
            fields[tag] = f
            np.savez_compressed(args.out / f'case{ci}-{tag}.npz', coefficients=np.asarray(cs), states=np.asarray(ws))
            case['runs'].append(item); save()
            print(f'case {ci} {tag} err={item["max_error"]:.4e} evolved={item["evolved_max_error"]:.4e} '
                  f't={item["solve_seconds_warm"]:.2f}s stat={item["all_steps_stationary"]} it={item["lm_iterations"]}', flush=True)
        ident = {}
        pairs = cfg.get('identities', []) + [['span', 'legacy_span'], ['span_common', 'legacy_span_common']]
        for x, y in pairs:
            ident[f'{x}|{y}'] = float(np.max(np.linalg.norm(fields[x] - fields[y], axis=1)) / norm0) if (x in fields and y in fields) else None
        case['identities'] = ident
        del fields
        save()
    report['complete'] = True
    save()
    print('done', flush=True)


if __name__ == '__main__':
    main()
