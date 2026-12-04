"""Round 2c, NS: full-width span (R'=64), test rule as round 2, with
  * an UNWEIGHTED residual (no viscosity-dependent row preconditioner) compressed once offline,
    exactly (rank 2400) and with importance-weighted truncation (weights from the bank's training
    spread: s_i for linear blocks, s_i s_j for the quadratic block), tolerances from the config;
  * a Galerkin/tangent solve: equations T(w)^T r(w) = 0 with T = [span tests | frame tangent], solved by
    the same LM on the square system.
Against the head at 584 tests; compiled timing for all. Development cases unless configured otherwise."""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import unified_ns as U
import compress as CP
import fast_lm as FL
S, P, A, F, SR, H = U.S, U.P, U.A, U.F, U.SR, U.H
np, jax, jnp = U.np, U.jax, U.jnp
HERE = Path(__file__).resolve().parent


def truncated_basis(A_, T_, lam, Dd_, sv, tol):
    sym = T_ + jnp.swapaxes(T_, 1, 2)
    r = A_.shape[1]
    iu = jnp.triu_indices(r)
    w_lin = jnp.asarray(sv); w_q = (w_lin[:, None] * w_lin[None, :])[iu]
    B = jnp.concatenate((A_ * w_lin, (lam[:, None] * A_) * w_lin, sym[:, iu[0], iu[1]] * w_q,
                         jnp.transpose(Dd_, (1, 0, 2)).reshape(A_.shape[0], -1) * jnp.tile(w_lin, 3)), axis=1)
    U_, s, _ = jnp.linalg.svd(B, full_matrices=False)
    keep = int(jnp.sum(s > tol * s[0]))
    Q = U_[:, :keep]
    c = lambda X: jnp.tensordot(Q.T, X, axes=(1, 0))
    return dict(A=c(A_), sym=c(sym), lamA=c(lam[:, None] * A_), Dd=jnp.transpose(c(jnp.transpose(Dd_, (1, 0, 2))), (1, 0, 2))), keep


def make_galerkin_eval(dt, n, r):
    """g(w) = [A_c^T r ; (Dd_c mid)^T r]: residual tested against the span (tests' image of the bank)
    and the three frame tangent directions; Jacobian by forward-mode AD of g."""
    _, _, resjac = SR.make_frozen_step(dt, n, r, 1, 1e-6)

    def g(w, prev, ops, Acols):
        rr, _ = resjac(w, prev, ops)
        mid = 0.5 * (w[:r] + prev)
        frame = -jnp.einsum('dmr,r->md', ops[4], mid)
        return jnp.concatenate((Acols.T @ rr, frame.T @ rr))

    @jax.jit
    def ev(w, prev, ops, hp, E, pen):          # signature shared with the LSPG arms; E carries A_c
        val = g(w, prev, ops, E)
        return val, jax.jacfwd(g)(w, prev, ops, E)
    return ev


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest' and jax.config.jax_enable_x64
    for s, _ in cfg['cohorts']:
        assert s not in (202609203, 202609211, 202609221)
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='span-r2c-ns-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(),
               driver_sha256=S.sha(__file__), cases=[])
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), S.dump(a.out / 'summary.json', rep))
    n, k, dt, r = cfg.get('n', 64), 8, cfg['dt'], 64; steps = round(cfg['horizon'] / dt)
    G, _ = S.learned_basis(n); basis = jnp.asarray(G)
    sv = np.load(HERE / 'assets/bank_selected.npz')['singular_values']; sv = sv / sv[0]
    hp, codes = S.load_head(HERE / 'assets/head_k8_n64.npz')
    hscale = (n / 64) ** 1.5   # bank columns are scaled n^{-3/2}; the 64^3 head outputs 64^3-scale coefficients
    if hscale != 1.0:
        hp = dict(hp, W3=hp['W3'] * hscale, b3=hp['b3'] * hscale, Ws=hp['Ws'] * hscale)
    cands = np.asarray(H.head_apply(hp, jnp.asarray(codes)))
    opsall, checks = SR.build_operators_fast(G, n, cfg['M_max'], check_modes=8)
    cap = np.cumsum(opsall['A'] ** 2, axis=0)
    ok = np.nonzero(np.all(cap >= cfg['energy_rule'], axis=1))[0]; m = int(4 * np.ceil((ok[0] + 1) / 4))
    raw = tuple(jnp.asarray(opsall[x])[:m] if x != 'Dd' else jnp.asarray(opsall[x])[:, :m] for x in ('A', 'T', 'lam', 'Dd'))
    tb = time.perf_counter()
    offline = {} if cfg.get('skip_exact') else {'exact': CP.offline_basis(*raw)}
    for tol in cfg['trunc_tols']:
        offline[f'trunc{tol:g}'] = truncated_basis(raw[0], raw[1], raw[2], raw[3], sv, tol)
    # large-scale test weighting w_m = (lam_1/lam_m)^s on the complete tests (rows scaled before compression)
    for spw in cfg.get('weight_powers', []):
        wv = (raw[2][0] / raw[2]) ** spw
        rw = (raw[0] * wv[:, None], raw[1] * wv[:, None, None], raw[2], raw[3] * wv[None, :, None])
        for tol in cfg.get('weight_tols', [1e-6]):
            offline[f'w{spw:g}_trunc{tol:g}'] = truncated_basis(rw[0], rw[1], rw[2], rw[3], sv, tol)
    rep.update(M_rule=m, offline_seconds=time.perf_counter() - tb, offline_rows={k_: v[1] for k_, v in offline.items()}); save()
    print('M_rule', m, rep['offline_rows'], flush=True)
    geom = F.geometry(n)
    truth_run = F.make_solver(cfg['reference']['dt'], round(cfg['horizon'] / cfg['reference']['dt']), round(dt / cfg['reference']['dt']), scheme='cnab2')
    fine_run = F.make_solver(cfg['reference']['check_dt'], round(cfg['horizon'] / cfg['reference']['check_dt']), round(dt / cfg['reference']['check_dt']), scheme='cnab2')
    train = json.loads((HERE / 'configs/original_dev64.json').read_text())
    _, prepare, _ = SR.make_frozen_step(dt, n, 64, 1, 1e-6)
    oa = tuple(jnp.asarray(opsall[x]) for x in ('A', 'T', 'lam', 'Dd'))
    gal_ev = make_galerkin_eval(dt, n, r)
    evals, fast = {}, {}
    cases = [(s, i) for s, c in cfg['cohorts'] for i in range(c)]
    if cfg.get('case_subset'):
        cases = [c for c in cases if list(c) in cfg['case_subset']]
    for seed, ci in cases:
        par = F.parameters(seed, dict(cfg['cohorts'])[seed])[ci]
        if seed == 2026112301:
            reg = json.loads((HERE / 'FRESH_COHORT_REGISTRATION.json').read_text())
            assert np.array_equal(np.asarray(reg['parameters'][ci]), par)
        init = F.initial(n, par); norm = float(np.linalg.norm(init)); nu = float(par[-1])
        _, fit = A.fit_initial_field(init, basis, hp, codes, cands, 1e-9, normalization=norm)
        z0, ahead, center, atarget = (np.asarray(fit[x]) for x in ('code', 'coefficients', 'center', 'target'))
        truth = np.asarray(truth_run(jnp.asarray(init), nu, geom))
        fine = np.asarray(fine_run(jnp.asarray(init), nu, geom))
        ref_gap = float(np.max(np.linalg.norm((truth - fine).reshape(steps + 1, -1), axis=1)) / norm); del fine
        if seed not in (202609202, 2026111901, 2026112301):   # fresh cohort: must coincide with no known case
            known = np.concatenate([F.parameters(s_, c_) for s_, c_ in ((202609202, 16), (2026111901, 16), (2026112301, 32), (2026120201, 32))
                                    if s_ != seed]
                                   + [F.parameters(train['train_seed'], train['train_cases'])])
            assert not np.any(np.all(np.isclose(known, par[None], rtol=0, atol=1e-12), axis=1)), 'fresh case coincides with a known case'
        floor = []
        for tr in truth:
            tg, ce = S.target_projection(jnp.asarray(tr), basis)
            floor.append(float(np.linalg.norm(np.asarray(P.reconstruct(basis, tg, ce)) - tr) / norm))
        case = dict(seed=seed, index=ci, fit_qualified=bool(fit['qualified']), projection_floor=floor, runs={}, reference_gap=ref_gap)
        ops584 = prepare(nu, oa[0][:584], oa[1][:584], oa[2][:584], oa[3][:, :584])
        jobs = [('head_584', 'head', ops584, None)]
        if cfg.get('span584', False):   # the paper's span (comparator re-measurement)
            jobs.append(('span_584', 'span', ops584, None))
        for name, (off, _) in offline.items():
            jobs.append((f'span_{name}', 'span', CP.prepare_unweighted(off, nu, dt, r), None))
        if cfg.get('galerkin', False):   # failed to converge in the local smoke (2026-12-02); off by default
            offx = offline['exact'][0]
            jobs.append(('span_galerkin', 'galerkin', CP.prepare_unweighted(offx, nu, dt, r), offx['A']))
        fields = {}
        for tag, kind, ops, Acols in jobs:
            kk = 'span' if kind == 'galerkin' else kind
            arm = dict(method=kk, init='consistent', tag=tag)
            Eg = Acols
            outs = {}
            for lab, gt in (('tight', 1e-9), ('loose', 1e-7)):
                if kind == 'galerkin':
                    outs[lab] = galerkin_rollout(gal_ev, Eg, atarget, center, ops, dt, steps, gt)
                else:
                    outs[lab] = U.rollout(arm, z0, ahead, atarget, center, hp, ops, None, None, dt, n, k, steps, gt, 250, np.ones(r), 1., evals)
            o = outs['tight']
            met, f = U.evaluate_fields(o['coefficients'], o['centers'], basis, truth, geom, norm)
            _, fl = U.evaluate_fields(outs['loose']['coefficients'], outs['loose']['centers'], basis, truth, geom, norm)
            err = np.asarray([x['relative_error'] for x in met])
            gap = float(np.max(np.linalg.norm((f - fl).reshape(steps + 1, -1), axis=1)) / norm)
            rec = dict(rows=int(ops[0].shape[0]), errors=err, evolved_max_error=float(err[1:].max()),
                       stationary=all(x['reason'] == 'stationarity' for x in o['records']),
                       loose_stationary=all(x['reason'] == 'stationarity' for x in outs['loose']['records']),
                       tight_loose_gap=gap, tight_loose_pass=bool(gap <= min(1e-6, .01 * err[1:].max())))
            if kind != 'galerkin':
                acts = U.action_checks(o['ev'], o, hp, o['pen'], ops, int(ops[0].shape[0]), range(steps))
                rec['jacobian_action'] = max(x['minimum'] for x in acts)
            # compiled timing
            use_head = kind == 'head'; p = 0 if use_head else r
            ev = gal_ev if kind == 'galerkin' else o['ev']
            key = (tag.split('_')[0] if kind != 'span' else 'span', kind, int(ops[0].shape[0]))
            if key not in fast and kind != 'galerkin':
                fast[key] = FL.make_rollout(ev, k, p, use_head, H.head_apply, steps, 250)
            E = np.zeros((r, 0)) if use_head else (np.asarray(Eg) if kind == 'galerkin' else np.eye(r))
            pen = np.zeros((0, p))
            if kind == 'galerkin':
                fast.setdefault(key, make_fast_galerkin(gal_ev, steps))
                argv = (jnp.asarray(np.r_[atarget, np.zeros(3)]), ops, jnp.asarray(E), jnp.float64(1e-9))
            else:
                w0 = np.r_[z0, np.zeros(3)] if use_head else np.r_[atarget, np.zeros(3)]
                argv = (jnp.asarray(w0), ops, hp, jnp.asarray(E), jnp.asarray(pen), jnp.float64(1e-9))
            jax.block_until_ready(fast[key](*argv))
            times = []
            for _ in range(5):
                U.burn(.2); tt = time.perf_counter(); res = jax.block_until_ready(fast[key](*argv)); times.append(time.perf_counter() - tt)
            ws, cs, st = (np.asarray(x) for x in res)
            cen = (center + np.cumsum(np.r_[np.zeros((1, 3)), ws[1:, -3:]], axis=0)) % 1.
            _, ff = U.evaluate_fields(cs, cen, basis, truth, geom, norm)
            rec.update(fast_seconds=float(np.median(times)), fast_all=times, fast_stationary=bool(np.all(st[:, 1] == 1)),
                       fast_iterations=int(st[:, 0].sum()),
                       fast_host_gap=float(np.max(np.linalg.norm((ff - f).reshape(steps + 1, -1), axis=1)) / norm))
            case['runs'][tag] = rec; fields[tag] = f
            print(f"case {seed}/{ci} {tag} rows={rec['rows']} err={rec['evolved_max_error']:.4e} floor={max(floor[1:]):.4e} "
                  f"fast={rec['fast_seconds']*1e3:.1f}ms it={rec['fast_iterations']} stat={rec['stationary']}/{rec['fast_stationary']}", flush=True)
        if 'span_exact' in fields:
            case['identity_trunc_vs_exact'] = {t: float(np.max(np.linalg.norm((fields[t] - fields['span_exact']).reshape(steps + 1, -1), axis=1)) / norm)
                                               for t in fields if t.startswith('span_trunc')}
        case['reference_passed'] = bool(ref_gap <= min(1e-5, .01 * min(r_['evolved_max_error'] for r_ in case['runs'].values())))
        rep['cases'].append(case); del fields, truth; save()
    rep['complete'] = True; save(); print('done', flush=True)


def galerkin_rollout(ev, Acols, atarget, center, ops, dt, steps, gtol):
    w = np.r_[atarget, np.zeros(3)]; old = w.copy(); cen = center.copy()
    states, centers, coeffs, records = [w.copy()], [cen.copy()], [atarget.copy()], []
    clock = 0.
    for t in range(steps):
        prev = coeffs[-1]; tick = time.perf_counter()
        guess = w + (w - old)
        new, rec = P.solve(ev, guess, (jnp.asarray(prev), ops, None, jnp.asarray(Acols), None), gtol, 250, record=True)
        rec.pop('history'); clock += time.perf_counter() - tick
        old, w = w, new; cen = (cen + w[-3:]) % 1.
        records.append(rec); states.append(w.copy()); centers.append(cen.copy()); coeffs.append(w[:-3].copy())
    return dict(states=np.asarray(states), centers=np.asarray(centers), coefficients=np.asarray(coeffs), records=records,
                solve_seconds=clock)


def make_fast_galerkin(ev, steps):
    @jax.jit
    def run(w0, ops, Acols, gtol):
        def step(carry, _):
            w, old = carry
            prev = w[:-3]
            new, st = FL.lm(lambda x: ev(x, prev, ops, None, Acols, None), w + (w - old), gtol, 250)
            return (new, w), (new, new[:-3], st)
        _, (ws, cs, st) = jax.lax.scan(step, (w0, w0), None, length=steps)
        return jnp.concatenate((w0[None], ws)), jnp.concatenate((w0[None, :-3], cs)), st
    return run


if __name__ == '__main__':
    main()
