"""Round 2, NS: the span with a test space chosen by the bank-energy rule, raw and exactly compressed,
against the head at the paper's 584 tests. Host LM (as round 1) for errors and gates; compiled LM for
timing on an equal footing. Development cases unless the config says otherwise.

Test-count rule (fixed before this run, from the bank alone): M_rule = smallest multiple of 4 such that
every (orthonormal) bank function has at least `energy_rule` of its energy in the first M tests.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
import unified_ns as U
import compress as CP
import fast_lm as FL
S, P, A, F, SR, H = U.S, U.P, U.A, U.F, U.SR, U.H
np, jax, jnp = U.np, U.jax, U.jnp
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest' and jax.config.jax_enable_x64
    for s, _ in cfg['cohorts']:
        assert s not in (202609203, 202609211, 202609221)
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='span-rich-ns-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(),
               driver_sha256=S.sha(__file__), cases=[])
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), S.dump(a.out / 'summary.json', rep))
    n, k, dt, rows0 = 64, 8, cfg['dt'], cfg['rows_head']; steps = round(cfg['horizon'] / dt)
    G, bank = S.learned_basis(n); basis = jnp.asarray(G)
    hp, codes = S.load_head(HERE / 'assets/head_k8_n64.npz'); cands = np.asarray(H.head_apply(hp, jnp.asarray(codes)))
    opsall, checks = SR.build_operators_fast(G, n, cfg['M_max'], check_modes=8)
    cap = np.cumsum(opsall['A'] ** 2, axis=0)                      # (M_max, 64) energy in first m tests
    ok = np.nonzero(np.all(cap >= cfg['energy_rule'], axis=1))[0]
    assert ok.size, 'M_max too small for the energy rule'
    m_rule = int(4 * np.ceil((ok[0] + 1) / 4))
    rep.update(operator_checks=checks, M_rule=m_rule, energy_at_M_rule=cap[m_rule - 1].tolist(),
               energy_at_584=cap[583].tolist()); save()
    print(f'M_rule={m_rule}', flush=True)
    geom = F.geometry(n)
    truth_run = F.make_solver(cfg['reference']['dt'], round(cfg['horizon'] / cfg['reference']['dt']), round(dt / cfg['reference']['dt']), scheme='cnab2')
    fine_run = F.make_solver(cfg['reference']['check_dt'], round(cfg['horizon'] / cfg['reference']['check_dt']), round(dt / cfg['reference']['check_dt']), scheme='cnab2')
    _, prepare, resjac = SR.make_frozen_step(dt, n, 64, 1, 1e-6)
    oa = tuple(jnp.asarray(opsall[x]) for x in ('A', 'T', 'lam', 'Dd'))
    evals, fast = {}, {}
    cases = [(s, i) for s, c in cfg['cohorts'] for i in range(c)]
    if cfg.get('case_subset'):
        cases = [c for c in cases if list(c) in cfg['case_subset']]
    for seed, ci in cases:
        par = F.parameters(seed, dict(cfg['cohorts'])[seed])[ci]
        if seed == 2026112301:
            reg = json.loads((HERE / 'FRESH_COHORT_REGISTRATION.json').read_text())
            assert np.array_equal(np.asarray(reg['parameters'][ci]), par)
        init = F.initial(n, par); norm = float(np.linalg.norm(init))
        fits = {g: A.fit_initial_field(init, basis, hp, codes, cands, g, normalization=norm) for g in (1e-7, 1e-9)}
        z0, ahead, center, atarget = (np.asarray(fits[1e-9][1][x]) for x in ('code', 'coefficients', 'center', 'target'))
        fit_ok = all(f[1]['qualified'] for f in fits.values()) and float(np.linalg.norm(fits[1e-7][0] - fits[1e-9][0]) / norm) <= 1e-6
        truth = np.asarray(truth_run(jnp.asarray(init), float(par[-1]), geom))
        fine = np.asarray(fine_run(jnp.asarray(init), float(par[-1]), geom))
        ref_gap = float(np.max(np.linalg.norm((truth - fine).reshape(steps + 1, -1), axis=1)) / norm); del fine
        floor = []
        for tr in truth:
            tg, ce = S.target_projection(jnp.asarray(tr), basis)
            floor.append(float(np.linalg.norm(np.asarray(P.reconstruct(basis, tg, ce)) - tr) / norm))
        nu = float(par[-1])
        ops584 = prepare(nu, oa[0][:rows0], oa[1][:rows0], oa[2][:rows0], oa[3][:, :rows0])
        opsR = prepare(nu, oa[0][:m_rule], oa[1][:m_rule], oa[2][:m_rule], oa[3][:, :m_rule])
        tc = time.perf_counter(); opsC, rank = CP.compress(opsR); jax.block_until_ready(opsC); t_comp = time.perf_counter() - tc
        case = dict(seed=seed, index=ci, fit_qualified=bool(fit_ok), reference_gap=ref_gap, projection_floor=floor,
                    compressed_rank=rank, compress_seconds=t_comp, runs={}, fast={})
        fields = {}
        arms = [('head_584', 'head', ops584), ('span_584', 'span', ops584), ('span_rule', 'span', opsR),
                ('span_rule_compressed', 'span', opsC), ('head_rule_compressed', 'head', opsC)]
        for tag, kind, ops in arms:
            arm = dict(method=kind, init='consistent', tag=tag)
            outs = {}
            for lab, g in (('tight', 1e-9), ('loose', 1e-7)):
                U.burn(.2)
                outs[lab] = U.rollout(arm, z0, ahead, atarget, center, hp, ops, None, resjac, dt, n, k, steps, g, 250, np.ones(64), 1., evals)
            o = outs['tight']
            met, f = U.evaluate_fields(o['coefficients'], o['centers'], basis, truth, geom, norm)
            _, fl = U.evaluate_fields(outs['loose']['coefficients'], outs['loose']['centers'], basis, truth, geom, norm)
            err = np.asarray([m['relative_error'] for m in met])
            gap = float(np.max(np.linalg.norm((f - fl).reshape(steps + 1, -1), axis=1)) / norm)
            rows = int(ops[0].shape[0])
            acts = U.action_checks(o['ev'], o, hp, o['pen'], ops, rows, range(steps))
            case['runs'][tag] = dict(rows=rows, errors=err, evolved_max_error=float(err[1:].max()),
                                     stationary=all(r['reason'] == 'stationarity' for r in o['records']),
                                     loose_stationary=all(r['reason'] == 'stationarity' for r in outs['loose']['records']),
                                     tight_loose_gap=gap, tight_loose_pass=bool(gap <= min(1e-6, .01 * err[1:].max())),
                                     jacobian_action=max(x['minimum'] for x in acts), host_seconds=o['solve_seconds'],
                                     lm_iterations=int(sum(r['iterations'] for r in o['records'])))
            fields[tag] = (f, o)
            # compiled timing on the same arm
            use_head = kind == 'head'; p = 0 if use_head else 64
            key = (kind, rows)
            ev = o['ev']
            if key not in fast:
                fast[key] = FL.make_rollout(ev, k, p, use_head, H.head_apply, steps, 250)
            E = np.zeros((64, 0)) if use_head else np.eye(64); pen = np.zeros((0, p))
            w0 = np.r_[z0, np.zeros(3)] if use_head else np.r_[atarget, np.zeros(3)]
            argv = (jnp.asarray(w0), ops, hp, jnp.asarray(E), jnp.asarray(pen), jnp.float64(1e-9))
            jax.block_until_ready(fast[key](*argv))                     # compile + warm
            times = []
            for _ in range(3):
                U.burn(.2); tt = time.perf_counter(); res = jax.block_until_ready(fast[key](*argv)); times.append(time.perf_counter() - tt)
            ws, cs, st = (np.asarray(x) for x in res)
            cen = (center + np.cumsum(np.r_[np.zeros((1, 3)), ws[1:, -3:]], axis=0)) % 1.
            metf, ff = U.evaluate_fields(cs, cen, basis, truth, geom, norm)
            case['fast'][tag] = dict(seconds=sorted(times)[1], all_seconds=times,
                                     evolved_max_error=float(max(m['relative_error'] for m in metf[1:])),
                                     stationary=bool(np.all(st[:, 1] == 1)), iterations=int(st[:, 0].sum()),
                                     host_gap=float(np.max(np.linalg.norm((ff - f).reshape(steps + 1, -1), axis=1)) / norm))
            if tag == 'span_rule_compressed':
                case['fast'][tag]['compiled_seconds_with_compression'] = case['fast'][tag]['seconds'] + t_comp
            print(f"case {seed}/{ci} {tag} rows={rows} err={err[1:].max():.4e} floor={max(floor[1:]):.4e} host={o['solve_seconds']:.2f}s "
                  f"fast={case['fast'][tag]['seconds']:.3f}s stat={case['runs'][tag]['stationary']}", flush=True)
        case['identity_compressed_vs_raw'] = float(np.max(np.linalg.norm((fields['span_rule_compressed'][0] - fields['span_rule'][0]).reshape(steps + 1, -1), axis=1)) / norm)
        rep['cases'].append(case); del fields, truth; save()
    rep['complete'] = True; save(); print('done', flush=True)


if __name__ == '__main__':
    main()
