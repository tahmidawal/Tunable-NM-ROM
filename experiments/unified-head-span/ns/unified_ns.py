"""Unified head+correction reduced model on NS 3D: a = h(z) + E beta (+ frame shifts).

Development and held-out driver. Reuses, unchanged, the vendored LM (`legacy_phase.solve`),
the frozen weak operator (`shift_rom.make_frozen_step`), the repaired initializer
(`fit_api.fit_initial_field`) and the reference contract of the 2026-11-23 held-out run.
The legacy head/span rollouts (`legacy_phase.rollout`) run in the same job as controls.
All large arrays are explicit JIT arguments.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
import support as S
import legacy_phase as P
import fit_api as A
np, jax, jnp, H, F, SR = S.np, S.jax, S.jnp, S.H, S.F, S.SR
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- model ------------
def make_eval(dt, n, r, k, p, use_head):
    """Residual/Jacobian of w=[z(k) if use_head, beta(p), s(3)] with a = h(z)+E beta.

    Penalty rows `pen @ beta` are appended (pen may have zero rows). Zero columns of E
    give zero Jacobian columns; the LM's column scaling floors them at 1e-30 so they
    never move and never affect stationarity (used to keep B's shape fixed).
    """
    _, prepare, resjac = SR.make_frozen_step(dt, n, r, 1, 1e-6)
    kk = k if use_head else 0

    @jax.jit
    def ev(w, prev, ops, hp, E, pen):
        beta = w[kk:kk + p]; s = w[kk + p:]
        if use_head:
            z = w[:k]
            a = H.head_apply(hp, z) + E @ beta
        else:
            a = E @ beta
        rr, jj = resjac(jnp.concatenate((a, s)), prev, ops)
        ja, js = jj[:, :r], jj[:, r:]
        blocks = [ja @ H.head_jacobian(hp, w[:k])] if use_head else []
        J = jnp.concatenate(blocks + [ja @ E, js], axis=1)
        rp = pen @ beta
        Jp = jnp.concatenate(([jnp.zeros((pen.shape[0], k))] if use_head else [])
                             + [pen, jnp.zeros((pen.shape[0], 3))], axis=1)
        return jnp.concatenate((rr, rp)), jnp.concatenate((J, Jp), axis=0)
    return ev, prepare, resjac


def coefficients(w, hp, E, k, p, use_head):
    kk = k if use_head else 0
    a = np.asarray(E) @ w[kk:kk + p]
    if use_head:
        a = a + np.asarray(H.head_apply(hp, jnp.asarray(w[:k])))
    return a


def visible_basis(resjac, a, s, prev, ops, r, tau):
    """Right singular vectors of the tested coefficient Jacobian with sigma >= tau sigma_1,
    padded with zero columns to a fixed r columns (G is orthonormal, so coefficient
    coordinates are physically orthonormal)."""
    _, jj = resjac(jnp.concatenate((jnp.asarray(a), jnp.asarray(s))), jnp.asarray(prev), ops)
    _, sv, vt = np.linalg.svd(np.asarray(jj[:, :r]), full_matrices=False)
    keep = sv >= tau * sv[0]
    E = np.zeros((r, r)); E[:, :keep.sum()] = vt[keep].T
    return E, int(keep.sum()), sv


def spec(arm, r, k, weights, sigma_hat):
    """(use_head, p, E, pen) for a fixed-E arm; B builds E per step."""
    m, kn = arm['method'], arm.get('knob')
    if m == 'head':
        return True, 0, np.zeros((r, 0)), np.zeros((0, 0))
    if m == 'span':
        return False, r, np.eye(r), np.zeros((0, r))
    if m in ('A', 'Aw'):
        wv = np.ones(r) if m == 'A' else weights
        return True, r, np.eye(r), kn * sigma_hat * np.diag(wv)
    if m == 'C':
        return True, kn, np.eye(r)[:, :kn], np.zeros((0, kn))
    if m == 'B':
        return True, r, None, np.zeros((0, r))
    raise ValueError(m)


def initial_beta(arm, d, E, weights, r):
    """Knob-controlled fit of the correction to d = a_target - h(z0) (identity operator)."""
    if arm.get('init', 'consistent') == 'common':
        return np.zeros(E.shape[1])
    m, kn = arm['method'], arm.get('knob')
    if m == 'span':
        return d.copy()            # caller passes d = a_target for the span (no head part)
    if m == 'A':
        return d / (1 + kn ** 2)
    if m == 'Aw':
        return d / (1 + (kn * weights) ** 2)
    return np.asarray(E).T @ d     # B, C: orthonormal projection (zero columns give zero)


def rollout(arm, z0, ahead, atarget, center, hp, ops, opsfull, resjac_ops, dt, n, k, steps,
            gtol, budget, weights, sigma_hat, evals):
    r = len(ahead)
    setup_tick = time.perf_counter()
    use_head, p, E, pen = spec(arm, r, k, weights, sigma_hat)
    key = (arm['method'], use_head, p)
    if key not in evals:
        evals[key] = make_eval(dt, n, r, k, p, use_head)
    ev, _, resjac = evals[key]
    setup_tick = time.perf_counter()
    if arm['method'] == 'B':
        E, nkeep, _ = visible_basis(resjac, ahead, np.zeros(3), ahead, ops, r, arm['knob'])
    d = (atarget if arm['method'] == 'span' else atarget - ahead)
    if arm['method'] == 'span' and arm.get('init') == 'common':
        beta0 = ahead.copy()
    else:
        beta0 = initial_beta(arm, d, E, weights, r)
    w = np.r_[z0 if use_head else [], beta0, np.zeros(3)]
    a0 = coefficients(w, hp, E, k, p, use_head)
    setup = time.perf_counter() - setup_tick
    old = w.copy(); cen = center.copy()
    states, centers, coeffs, records, kept = [w.copy()], [cen.copy()], [a0], [], []
    clock = setup
    Es = []
    for t in range(steps):
        prev = coeffs[-1]
        tick = time.perf_counter()
        guess = w + (w - old)
        if arm['method'] == 'B':
            apred = 2 * coeffs[-1] - coeffs[-2] if t > 0 else coeffs[-1]
            E, nkeep, _ = visible_basis(resjac, apred, guess[-3:], prev, ops, r, arm['knob'])
            zg = guess[:k]
            dg = apred - np.asarray(H.head_apply(hp, jnp.asarray(zg)))
            guess = np.r_[zg, E.T @ dg, guess[-3:]]
            kept.append(nkeep)
        new, rec = P.solve(ev, guess, (jnp.asarray(prev), ops, hp, jnp.asarray(E), jnp.asarray(pen)),
                           gtol, budget, record=True)
        rec.pop('history')
        old, w = w, new  # B: only z and s of `old` are used (its beta is re-projected)
        cen = (cen + w[-3:]) % 1.
        a = coefficients(w, hp, E, k, p, use_head)
        clock += time.perf_counter() - tick
        Es.append(np.asarray(E))
        rec['step_index'] = t
        rec['correction_norm'] = float(np.linalg.norm(a - (np.asarray(H.head_apply(hp, jnp.asarray(w[:k]))) if use_head else 0)))
        records.append(rec); states.append(w.copy()); centers.append(cen.copy()); coeffs.append(a)
    return dict(states=np.asarray(states), centers=np.asarray(centers), coefficients=np.asarray(coeffs),
                records=records, solve_seconds=clock, kept=kept, Es=Es, E_last=E, pen=pen, use_head=use_head, p=p,
                ev=ev)


def evaluate_fields(coeffs, centers, basis, truth, geom, norm):
    metrics, fields = [], []
    for a, c, tr in zip(coeffs, centers, truth):
        pred = P.reconstruct(basis, jnp.asarray(a), jnp.asarray(c))
        met = P.field_metrics(pred, jnp.asarray(tr), geom)
        metrics.append({'relative_error': float(met[0]) / norm, 'shape_aligned_relative_error': float(met[1]) / norm,
                        'relative_divergence': float(met[7])})
        fields.append(np.asarray(pred))
    return metrics, np.asarray(fields)


def action_checks(ev, out, hp, pen, ops, rows, idx):
    """Central-difference check of the Jacobian action on the PDE rows only (penalty rows
    excluded so an exact, dominant penalty block cannot hide a physical-block error)."""
    res = []
    for t in idx:
        w = out['states'][t + 1]; E = jnp.asarray(out['Es'][t])
        args = (jnp.asarray(out['coefficients'][t]), ops, hp, E, jnp.asarray(pen))
        d = np.random.default_rng(900 + t).normal(size=len(w)); d /= np.linalg.norm(d)
        _, J = ev(jnp.asarray(w), *args); ad = (np.asarray(J) @ d)[:rows]
        errs = []
        for eps in (1e-4, 1e-5, 1e-6):
            fd = (np.asarray(ev(jnp.asarray(w + eps * d), *args)[0]) - np.asarray(ev(jnp.asarray(w - eps * d), *args)[0]))[:rows] / (2 * eps)
            errs.append(float(np.linalg.norm(fd - ad) / max(np.linalg.norm(ad), 1e-30)))
        res.append({'minimum': min(errs), 'relative_errors': errs})
    return res


def burn(seconds):
    """Keep the GPU busy briefly before a timed rollout so clocks are ramped for every arm."""
    x = jnp.ones((2048, 2048)); end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        x = (x @ x) * 1e-3
    x.block_until_ready()


# ---------------------------------------------------------------- driver -----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    assert jax.default_backend() == 'gpu' and jax.config.jax_enable_x64
    assert os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    for seed, _ in cfg['cohorts']:
        assert seed not in (202609203, 202609211, 202609221), 'sealed cohort'
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {'schema': 'unified-ns-v1', 'config': cfg, 'source_commit': os.environ.get('SOURCE_COMMIT'),
              'job_id': os.environ.get('SLURM_JOB_ID'), 'backend': jax.default_backend(),
              'x64': jax.config.jax_enable_x64, 'matmul_precision': str(jax.config.jax_default_matmul_precision),
              'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(),
              'driver_sha256': S.sha(__file__), 'cases': []}

    def save():
        report['elapsed_seconds'] = time.perf_counter() - start
        S.dump(args.out / 'summary.json', report)
    n, k, dt, rows = cfg['n'], cfg['k'], cfg['dt'], cfg['rows']
    steps = round(cfg['horizon'] / dt)
    G, bank = S.learned_basis(n); basis = jnp.asarray(G); report['bank'] = bank
    report['basis_sha256'] = hashlib.sha256(np.asarray(G).tobytes()).hexdigest()
    ortho = float(np.max(np.abs(np.asarray(G).T @ np.asarray(G) - np.eye(G.shape[1]))))
    report['bank_orthonormality'] = ortho
    assert ortho < 1e-10, 'penalty/visibility assume an orthonormal bank'
    sv = np.load(HERE / 'assets/bank_selected.npz')['singular_values']
    weights = sv[0] / sv
    report['aw_weights'] = weights
    hp, codes = S.load_head(HERE / 'assets/head_k8_n64.npz')
    cands = np.asarray(H.head_apply(hp, jnp.asarray(codes)))
    opsall, checks = SR.build_operators_fast(G, n, cfg['expanded_rows'], check_modes=8)
    report['operator_checks'] = checks
    report['operator_pass'] = bool(max(checks[x] for x in ('A_relative', 'derivative_relative', 'diffusion_relative',
                                   'tensor_relative', 'subset_test_orthogonality')) <= 1e-9 and checks['shift_sign_relative'] <= 1e-5)
    geom = F.geometry(n)
    tdt, fdt = cfg['reference']['dt'], cfg['reference']['check_dt']
    truth_run = F.make_solver(tdt, round(cfg['horizon'] / tdt), round(dt / tdt), scheme='cnab2')
    fine_run = F.make_solver(fdt, round(cfg['horizon'] / fdt), round(dt / fdt), scheme='cnab2')
    gt, gl = min(cfg['solver_gtols']), max(cfg['solver_gtols'])
    evals = {}
    case_list = [(seed, i) for seed, count in cfg['cohorts'] for i in range(count)]
    if cfg.get('case_subset'):
        case_list = [c for c in case_list if list(c) in cfg['case_subset']]
    for seed, ci in case_list:
        par = F.parameters(seed, max(c for s, c in cfg['cohorts'] if s == seed))[ci]
        if seed == 2026112301:
            reg = json.loads((HERE / 'FRESH_COHORT_REGISTRATION.json').read_text())
            assert np.array_equal(np.asarray(reg['parameters'][ci]), par), 'held-out parameter mismatch'
        directory = args.out / f'case_{seed}_{ci:03d}'; directory.mkdir()
        initial = F.initial(n, par); norm = float(np.linalg.norm(initial))
        fits = {g: A.fit_initial_field(initial, basis, hp, codes, cands, g, normalization=norm) for g in cfg['fit_gtols']}
        tight = fits[min(cfg['fit_gtols'])][1]
        ic_gap = float(np.linalg.norm(fits[max(cfg['fit_gtols'])][0] - fits[min(cfg['fit_gtols'])][0]) / norm)
        init_ok = all(f[1]['qualified'] for f in fits.values()) and ic_gap <= 1e-6
        z0 = np.asarray(tight['code']); ahead = np.asarray(tight['coefficients'])
        center = np.asarray(tight['center']); atarget = np.asarray(tight['target'])
        truth = np.asarray(truth_run(jnp.asarray(initial), float(par[-1]), geom))
        fine = np.asarray(fine_run(jnp.asarray(initial), float(par[-1]), geom))
        ref_gap = np.linalg.norm((truth - fine).reshape(steps + 1, -1), axis=1) / norm
        del fine
        _, prepare, resjac = SR.make_frozen_step(dt, n, len(ahead), 1, 1e-6)
        oa = tuple(jnp.asarray(opsall[x]) for x in ('A', 'T', 'lam', 'Dd'))
        wide = prepare(float(par[-1]), *oa)
        ops = prepare(float(par[-1]), oa[0][:rows], oa[1][:rows], oa[2][:rows], oa[3][:, :rows])
        _, j0 = resjac(jnp.concatenate((jnp.asarray(ahead), jnp.zeros(3))), jnp.asarray(ahead), ops)
        sig0 = np.linalg.svd(np.asarray(j0[:, :len(ahead)]), compute_uv=False)
        sigma_hat = float(sig0[0])
        case = {'seed': seed, 'index': ci, 'parameters': par, 'normalization': norm,
                'initial_qualified': bool(init_ok), 'initial_tolerance_gap': ic_gap,
                'head_initial_error': tight['initial_field_error'],
                'span_native_initial_error': float(np.linalg.norm(np.asarray(P.reconstruct(basis, jnp.asarray(atarget), jnp.asarray(center))) - initial) / norm),
                'sigma_hat': sigma_hat, 'initial_span_singular_values': sig0,
                'reference': {'dt': tdt, 'check_dt': fdt, 'max_gap': float(ref_gap.max()),
                              'truth_sha256': hashlib.sha256(truth.tobytes()).hexdigest()},
                'runs': [], 'legacy': []}
        report['cases'].append(case); save()
        fields_tight = {}
        # Legacy controls: unchanged head/span rollouts of the parent lanes.
        if cfg.get('legacy_controls', True):
            for arm in ('head_common', 'span_common', 'span_native'):
                kind = 'head' if arm == 'head_common' else 'span'
                a0 = atarget if arm == 'span_native' else ahead
                ans = P.rollout(kind, a0, z0, center, hp, ops, wide, dt, n, k, steps, gt, cfg['budget'],
                                basis, truth, geom, norm, codes, cands, False, rows)
                err = np.asarray([m['relative_error'] for m in ans['metrics']])
                case['legacy'].append({'arm': arm, 'evolved_max_error': float(err[1:].max()), 'errors': err,
                                       'all_steps_stationary': all(x['reason'] == 'stationarity' for x in ans['records'])})
                fields_tight['legacy_' + arm] = ans['fields']
            save()
        for arm in cfg['arms']:
            tag = arm['tag']
            out = {}
            for label, g in (('tight', gt), ('tight_rep', gt), ('loose', gl)):
                burn(.3)
                o = rollout(arm, z0, ahead, atarget, center, hp, ops, wide, resjac, dt, n, k, steps, g,
                            cfg['budget'], weights, sigma_hat, evals)
                out[label] = o
            o = out['tight']
            metrics, fields = evaluate_fields(o['coefficients'], o['centers'], basis, truth, geom, norm)
            _, floose = evaluate_fields(out['loose']['coefficients'], out['loose']['centers'], basis, truth, geom, norm)
            err = np.asarray([m['relative_error'] for m in metrics])
            gap = np.linalg.norm((fields - floose).reshape(steps + 1, -1), axis=1) / norm
            bound = min(1e-6, .01 * float(err[1:].max()))
            acts = action_checks(o['ev'], o, hp, o['pen'], ops, rows, range(steps))
            recs = o['records']
            item = {'tag': tag, 'arm': arm, 'initial_error': float(err[0]), 'evolved_max_error': float(err[1:].max()),
                    'errors': err, 'all_steps_stationary': all(x['reason'] == 'stationarity' for x in recs),
                    'max_gradient': max(x['gradient'] for x in recs),
                    'termination_counts': {x: sum(y['reason'] == x for y in recs) for x in sorted({y['reason'] for y in recs})},
                    'lm_iterations': int(sum(x['iterations'] for x in recs)),
                    'solve_seconds_first': o['solve_seconds'], 'solve_seconds_warm': out['tight_rep']['solve_seconds'],
                    'loose_solve_seconds': out['loose']['solve_seconds'],
                    'loose_all_steps_stationary': all(x['reason'] == 'stationarity' for x in out['loose']['records']),
                    'tight_loose_gap': float(gap.max()), 'tight_loose_bound': bound, 'tight_loose_pass': bool(gap.max() <= bound),
                    'repeat_identical': bool(np.array_equal(o['coefficients'], out['tight_rep']['coefficients'])),
                    'jacobian_action': [x['minimum'] for x in acts], 'jacobian_action_pass': bool(acts) and all(x['minimum'] <= 1e-6 for x in acts),
                    'correction_norm': [x['correction_norm'] for x in recs], 'kept_directions': o['kept'],
                    'unknowns': (k if o['use_head'] else 0) + o['p'] + 3}
            fields_tight[tag] = fields
            np.savez_compressed(directory / f'{tag}.npz', coefficients=o['coefficients'], centers=o['centers'], states=o['states'])
            case['runs'].append(item); save()
            print(f'case {seed}/{ci} {tag} err={item["evolved_max_error"]:.4e} t={item["solve_seconds_warm"]:.2f}s '
                  f'stat={item["all_steps_stationary"]} it={item["lm_iterations"]}', flush=True)
        # In-job identities: limits of every family against the head/span arms.
        def gap_between(x, y):
            return float(np.max(np.linalg.norm((fields_tight[x] - fields_tight[y]).reshape(steps + 1, -1), axis=1)) / norm)
        ident = {}
        for x, y in cfg.get('identities', []):
            ident[f'{x}|{y}'] = gap_between(x, y) if (x in fields_tight and y in fields_tight) else None
        case['identities'] = ident
        case['reference']['passed'] = bool(ref_gap.max() <= min(1e-5, .01 * min(r['evolved_max_error'] for r in case['runs'])))
        del fields_tight, truth
        save()
    report['complete'] = True
    save()
    print('done', flush=True)


if __name__ == '__main__':
    main()
