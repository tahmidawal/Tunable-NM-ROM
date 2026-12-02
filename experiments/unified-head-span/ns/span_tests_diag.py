"""NS span with much richer tests: is the span's drift caused by bank content the 584 tests miss?

For M up to the complete dealiased divergence-free test space (159012 rows = full residual) record:
  * energy of every (orthonormal) bank function captured by the first M tests,
  * relative visibility sigma_min/sigma_1 of the tested span Jacobian at the initial state,
  * span (native start) and head solve errors and warm solve times at that M,
  * the span's best possible fit of the reference at every time (projection floor, free frame at the
    reference centroid), so error = floor + drift can be read off.
Development cases only. Reuses unified_ns (same LM, initializer, reference contract).
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import unified_ns as U
S, P, A, F, SR, H = U.S, U.P, U.A, U.F, U.SR, U.H
np, jax, jnp = U.np, U.jax, U.jnp
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='span-tests-diag-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'),
               job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip(), cases=[])
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), S.dump(a.out / 'summary.json', rep))
    n, k, dt = 64, 8, cfg['dt']; steps = round(cfg['horizon'] / dt); Ms = cfg['Ms']; Mmax = max(Ms)
    G, bank = S.learned_basis(n); basis = jnp.asarray(G)
    hp, codes = S.load_head(HERE / 'assets/head_k8_n64.npz'); cands = np.asarray(H.head_apply(hp, jnp.asarray(codes)))
    tb = time.perf_counter()
    opsall, checks = SR.build_operators_fast(G, n, Mmax, check_modes=8)
    rep['operator_build_seconds'] = time.perf_counter() - tb; rep['operator_checks'] = checks
    Afull = opsall['A']
    rep['energy_captured'] = {str(m): (np.sum(Afull[:m] ** 2, axis=0)).tolist() for m in Ms}
    rep['lam_at_M'] = {str(m): float(opsall['lam'][m - 1]) for m in Ms}
    save()
    geom = F.geometry(n)
    tdt = cfg['reference_dt']
    truth_run = F.make_solver(tdt, round(cfg['horizon'] / tdt), round(dt / tdt), scheme='cnab2')
    evals = {}
    _, prepare, resjac = SR.make_frozen_step(dt, n, 64, 1, 1e-6)
    oa = tuple(jnp.asarray(opsall[x]) for x in ('A', 'T', 'lam', 'Dd'))
    for seed, ci in cfg['cases']:
        par = F.parameters(seed, cfg['cohort_counts'][str(seed)])[ci]
        init = F.initial(n, par); norm = float(np.linalg.norm(init))
        field, fit = A.fit_initial_field(init, basis, hp, codes, cands, 1e-9, normalization=norm)
        z0, ahead, center, atarget = (np.asarray(fit[x]) for x in ('code', 'coefficients', 'center', 'target'))
        truth = np.asarray(truth_run(jnp.asarray(init), float(par[-1]), geom))
        floor = []
        for tr in truth:
            tgt, cen = S.target_projection(jnp.asarray(tr), basis)
            rec = np.asarray(P.reconstruct(basis, tgt, cen))
            floor.append(float(np.linalg.norm(rec - tr) / norm))
        case = dict(seed=seed, index=ci, projection_floor=floor, fit_qualified=fit['qualified'], by_M={})
        rep['cases'].append(case); save()
        for m in Ms:
            ops = prepare(float(par[-1]), oa[0][:m], oa[1][:m], oa[2][:m], oa[3][:, :m])
            _, j0 = resjac(jnp.concatenate((jnp.asarray(ahead), jnp.zeros(3))), jnp.asarray(ahead), ops)
            sv = np.linalg.svd(np.asarray(j0[:, :64]), compute_uv=False)
            res = dict(visibility_ratio=float(sv[-1] / sv[0]), sigma_max=float(sv[0]))
            for arm in (dict(method='span', init='consistent', tag='span'), dict(method='head', init='consistent', tag='head')):
                outs = []
                for rep_i in range(2):
                    U.burn(.3)
                    outs.append(U.rollout(arm, z0, ahead, atarget, center, hp, ops, None, resjac, dt, n, k, steps,
                                          cfg['gtol'], cfg['budget'], np.ones(64), sv[0], evals))
                o = outs[1]
                met, _ = U.evaluate_fields(o['coefficients'], o['centers'], basis, truth, geom, norm)
                err = [x['relative_error'] for x in met]
                res[arm['tag']] = dict(errors=err, evolved_max=float(max(err[1:])), warm_seconds=o['solve_seconds'],
                                       stationary=all(r['reason'] == 'stationarity' for r in o['records']),
                                       iterations=int(sum(r['iterations'] for r in o['records'])))
            case['by_M'][str(m)] = res; save()
            print(f"case {seed}/{ci} M={m} vis={res['visibility_ratio']:.4f} span={res['span']['evolved_max']:.3e} "
                  f"head={res['head']['evolved_max']:.3e} floor={max(floor[1:]):.3e} t_span={res['span']['warm_seconds']:.2f} "
                  f"t_head={res['head']['warm_seconds']:.2f} stat={res['span']['stationary']}", flush=True)
            del ops
    rep['complete'] = True; save(); print('done', flush=True)


if __name__ == '__main__':
    main()
