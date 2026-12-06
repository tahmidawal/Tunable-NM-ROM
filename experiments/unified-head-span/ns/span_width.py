"""Round 2b, NS: span prefixes of width R' (the paper's width knob) under the same bank-energy test rule
(applied to the first R' functions), exactly compressed, compiled LM timing against the head at 584 tests.
Development cases unless configured otherwise."""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import unified_ns as U
import compress as CP
import fast_lm as FL
S, P, A, F, SR, H = U.S, U.P, U.A, U.F, U.SR, U.H
np, jax, jnp = U.np, U.jax, U.jnp
HERE = Path(__file__).resolve().parent


def prefix_ops(ops, r):
    Apre, sym, jconst, lamApre, Ddpre = ops
    return (Apre[:, :r], sym[:, :r, :r], jconst[:, :r], lamApre[:, :r], Ddpre[:, :, :r])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest' and jax.config.jax_enable_x64
    for s, _ in cfg['cohorts']:
        assert s not in (202609203, 202609211, 202609221)
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='span-width-ns-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(),
               driver_sha256=S.sha(__file__), cases=[])
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), S.dump(a.out / 'summary.json', rep))
    n, k, dt = 64, 8, cfg['dt']; steps = round(cfg['horizon'] / dt)
    G, _ = S.learned_basis(n); basis = jnp.asarray(G)
    hp, codes = S.load_head(HERE / 'assets/head_k8_n64.npz'); cands = np.asarray(H.head_apply(hp, jnp.asarray(codes)))
    opsall, checks = SR.build_operators_fast(G, n, cfg['M_max'], check_modes=8)
    cap = np.cumsum(opsall['A'] ** 2, axis=0)
    m_rule = {}
    for r in cfg['widths']:
        ok = np.nonzero(np.all(cap[:, :r] >= cfg['energy_rule'], axis=1))[0]
        m_rule[r] = int(4 * np.ceil((ok[0] + 1) / 4))
    rep.update(operator_checks=checks, M_rule={str(r): m for r, m in m_rule.items()}); save()
    print('M_rule', m_rule, flush=True)
    geom = F.geometry(n)
    truth_run = F.make_solver(cfg['reference']['dt'], round(cfg['horizon'] / cfg['reference']['dt']), round(dt / cfg['reference']['dt']), scheme='cnab2')
    _, prepare, _ = SR.make_frozen_step(dt, n, 64, 1, 1e-6)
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
        init = F.initial(n, par); norm = float(np.linalg.norm(init)); nu = float(par[-1])
        _, fit = A.fit_initial_field(init, basis, hp, codes, cands, 1e-9, normalization=norm)
        z0, ahead, center, atarget = (np.asarray(fit[x]) for x in ('code', 'coefficients', 'center', 'target'))
        truth = np.asarray(truth_run(jnp.asarray(init), float(par[-1]), geom))
        case = dict(seed=seed, index=ci, fit_qualified=bool(fit['qualified']), runs={})
        # head comparator (host + compiled), as in span_rich
        ops584 = prepare(nu, oa[0][:584], oa[1][:584], oa[2][:584], oa[3][:, :584])
        jobs = [('head_584', 64, ops584, 'head')]
        for r in cfg['widths']:
            m = m_rule[r]
            opsR = prefix_ops(prepare(nu, oa[0][:m], oa[1][:m], oa[2][:m], oa[3][:, :m]), r)
            tc = time.perf_counter(); opsC, rank = CP.compress(opsR); jax.block_until_ready(opsC); tcomp = time.perf_counter() - tc
            jobs.append((f'span_R{r}', r, opsC, 'span', rank, tcomp))
        for job in jobs:
            tag, r, ops, kind = job[:4]
            arm = dict(method=kind, init='consistent', tag=tag)
            bas = basis if kind == 'head' else basis[:, :r]
            ah, at = (ahead, atarget) if kind == 'head' else (ahead[:r], atarget[:r])
            outs = {}
            for lab, g in (('tight', 1e-9), ('loose', 1e-7)):
                outs[lab] = U.rollout(arm, z0, ah, at, center, hp, ops, None, None, dt, n, k, steps, g, 250, np.ones(r), 1., evals)
            o = outs['tight']
            met, f = U.evaluate_fields(o['coefficients'], o['centers'], bas, truth, geom, norm)
            _, fl = U.evaluate_fields(outs['loose']['coefficients'], outs['loose']['centers'], bas, truth, geom, norm)
            err = np.asarray([x['relative_error'] for x in met])
            gap = float(np.max(np.linalg.norm((f - fl).reshape(steps + 1, -1), axis=1)) / norm)
            acts = U.action_checks(o['ev'], o, hp, o['pen'], ops, int(ops[0].shape[0]), range(steps))
            use_head = kind == 'head'; p = 0 if use_head else r
            key = (kind, r, int(ops[0].shape[0]))
            if key not in fast:
                fast[key] = FL.make_rollout(o['ev'], k, p, use_head, H.head_apply, steps, 250)
            E = np.zeros((r, 0)) if use_head else np.eye(r); pen = np.zeros((0, p))
            w0 = np.r_[z0, np.zeros(3)] if use_head else np.r_[at, np.zeros(3)]
            argv = (jnp.asarray(w0), ops, hp, jnp.asarray(E), jnp.asarray(pen), jnp.float64(1e-9))
            jax.block_until_ready(fast[key](*argv))
            times = []
            for _ in range(5):
                U.burn(.2); tt = time.perf_counter(); res = jax.block_until_ready(fast[key](*argv)); times.append(time.perf_counter() - tt)
            ws, cs, st = (np.asarray(x) for x in res)
            cen = (center + np.cumsum(np.r_[np.zeros((1, 3)), ws[1:, -3:]], axis=0)) % 1.
            _, ff = U.evaluate_fields(cs, cen, bas, truth, geom, norm)
            rec = dict(width=r, rows=int(ops[0].shape[0]), errors=err, evolved_max_error=float(err[1:].max()),
                       stationary=all(x['reason'] == 'stationarity' for x in o['records']),
                       loose_stationary=all(x['reason'] == 'stationarity' for x in outs['loose']['records']),
                       tight_loose_gap=gap, tight_loose_pass=bool(gap <= min(1e-6, .01 * err[1:].max())),
                       jacobian_action=max(x['minimum'] for x in acts), lm_iterations=int(sum(x['iterations'] for x in o['records'])),
                       fast_seconds=float(np.median(times)), fast_all=times, fast_stationary=bool(np.all(st[:, 1] == 1)),
                       fast_iterations=int(st[:, 0].sum()),
                       fast_host_gap=float(np.max(np.linalg.norm((ff - f).reshape(steps + 1, -1), axis=1)) / norm))
            if kind == 'span':
                rec.update(M_rule=m_rule[r], compressed_rank=job[4], compress_seconds=job[5])
            case['runs'][tag] = rec
            print(f"case {seed}/{ci} {tag} rows={rec['rows']} err={rec['evolved_max_error']:.4e} fast={rec['fast_seconds']*1e3:.1f}ms "
                  f"it={rec['fast_iterations']} stat={rec['stationary']}", flush=True)
        rep['cases'].append(case); del truth; save()
    rep['complete'] = True; save(); print('done', flush=True)


if __name__ == '__main__':
    main()
