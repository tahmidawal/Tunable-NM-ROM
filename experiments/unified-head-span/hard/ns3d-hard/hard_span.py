"""Item 4: the energy-rule span on the paper's harder NS family (per-mesh POD bank, rank r prefix).

Arms on one cohort and mesh, all from the same frozen bank and the benchmark's alias-free (padded) operators:
  head_frozen   the paper's frozen head arm for rank r (frozen_rank/frozen_{n}.json)
  span_frozen   the paper's frozen span arm for rank r (M = 2336)
  rule_s{steps}_i{iters}  the span tested against M_rule tests, unweighted residual, offline
                importance-weighted compression (tol from config), same fixed damped Gauss-Newton sweeps
Errors exactly as the benchmark (pipeline.rel_err / stats: max over the 5 evolved output frames per case).
Times: warm full calls (initial projection + rollout + 6 output frames), interleaved, median, on the
timing cases; compression and operator build are offline.

Energy rule: M_rule = smallest multiple of 4 at which every bank column has >= rule of its energy in the
first M tests. If unreachable inside the complete dealiased test space, the registered fallback is the
smallest M at which every column has >= rule of the energy the complete test space captures.
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import numpy as np
import pipeline as P
from pipeline import jax, jnp, SR, HEAD, log, jdump, stats
import rank as RK
import compress as CP


def make_rule_run(dt, nsteps, out_every, n, r, iters, damping):
    solve, _, _ = SR.make_frozen_step(dt, n, r, iters, damping)

    @jax.jit
    def run(u0, nu, basis, oA, oS, oL, oD):
        lamApre = nu * oL
        ops = (oA, oS, oA + 0.5 * dt * lamApre, lamApre, oD)
        c0 = SR.grid_centroid(u0)
        a0 = basis.T @ SR.shift_field(u0, -c0 * n).ravel()
        w0 = jnp.concatenate((a0, jnp.zeros(3)))

        def step(carry, _):
            w, previous, c = carry
            new, rn = solve(w + (w - previous), w[:r], ops)
            return (new, w, (c + new[r:]) % 1.0), rn

        def block(carry, _):
            carry, rn = jax.lax.scan(step, carry, None, length=out_every)
            w, _, c = carry
            return carry, (SR.shift_field((basis @ w[:r]).reshape(3, n, n, n), c * n), rn)

        frame0 = SR.shift_field((basis @ a0).reshape(3, n, n, n), c0 * n)
        _, (fields, rn) = jax.lax.scan(block, (w0, w0, c0), None, length=nsteps // out_every)
        return jnp.concatenate((frame0[None], fields))
    return run


def capture_curve(G, n, chunk=8):
    """Energy of every (orthonormal) column in the first M tests, for all M up to the complete space."""
    maxk = int(np.ceil(n / 3)) - 1
    full = ((2 * maxk + 1) ** 3 - 1) // 2 * 4
    ids, _ = SR.test_mode_ids(n, full)
    arrays = SR.ids_to_arrays(ids, n)
    r = G.shape[1]
    A = np.empty((full, r))
    for s in range(0, r, chunk):
        block = jnp.asarray(G[:, s:s + chunk].T.reshape(-1, 3, n, n, n))
        base, _ = SR.extract_tests(block, arrays, n)
        A[:, s:s + chunk] = np.asarray(base).T
    return np.cumsum(A ** 2, axis=0), full


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert '2026111113' not in json.dumps(cfg['cohort']) and 'genB_test' not in json.dumps(cfg['cohort']), 'sealed test cohort'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='hard-span-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(), arms={})
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), jdump(a.out / 'summary.json', rep))
    n, r, T = cfg['mesh'], cfg['rank'], cfg['horizon']
    Gfull, ops = P.load_rom(cfg['bank'], n)
    G = np.ascontiguousarray(Gfull[:, :r])
    orth = float(np.max(np.abs(G.T @ G - np.eye(r))))
    if orth > 1e-10:   # same subspace, re-orthonormalised for the padded builder (recorded)
        Q, Rq = np.linalg.qr(G); G = np.ascontiguousarray(Q * np.sign(np.diag(Rq))[None, :])
    rep['bank_orthonormality_before'] = orth
    bank = json.loads((Path(cfg['bank']) / 'output/bank.json').read_text())
    ev = np.asarray(bank['meshes'][str(n)]['pod_eigenvalues'], dtype=np.float64)[:r]
    sv = np.sqrt(np.maximum(ev, 0)); sv = sv / sv[0]
    # ---- energy rule
    cap, full = capture_curve(G, n)
    rule = cfg['energy_rule']
    ok = np.nonzero(np.all(cap >= rule, axis=1))[0]
    if ok.size:
        m_rule, basis_rule = int(4 * np.ceil((ok[0] + 1) / 4)), 'absolute'
    else:
        rel = cap / cap[-1][None]
        ok = np.nonzero(np.all(rel >= rule, axis=1))[0]
        m_rule, basis_rule = int(4 * np.ceil((ok[0] + 1) / 4)), 'relative to complete test space (registered fallback)'
    rep['energy'] = dict(complete_tests=full, min_capture_complete=float(cap[-1].min()), median_capture_complete=float(np.median(cap[-1])),
                         min_capture_2336=float(cap[2335].min()), M_rule=m_rule, rule_basis=basis_rule,
                         min_capture_M_rule=float(cap[m_rule - 1].min()))
    log(f"energy rule: {rep['energy']}"); save()
    tb = time.perf_counter()
    ops_rule, checks = P.build_ops(G, n, m_rule)
    off, rows = CP.truncated_basis(jnp.asarray(ops_rule['A']), jnp.asarray(ops_rule['T']), jnp.asarray(ops_rule['lam']),
                                   jnp.asarray(ops_rule['Dd']), sv, cfg['trunc_tol'])
    del ops_rule
    rep['offline'] = dict(seconds=time.perf_counter() - tb, compressed_rows=rows, operator_checks=checks); save()
    log(f"offline: {rep['offline']['seconds']:.0f}s rows={rows}")
    # ---- cohort
    arrs, pars = P.load_truth(cfg['cohort'])
    truth = [P.to_mesh(f, n) for f in P.iter_cases(arrs)]
    if cfg.get('cases'):
        truth = truth[:cfg['cases']]; pars = pars[:cfg['cases']]
    nus = pars[:, -1]
    rep['cases'] = len(truth)
    # ---- arms
    fz = json.loads((Path(cfg['frozen']) / f'frozen_{n}.json').read_text())['arms']
    arms = RK.RankArms(n, T, Gfull, ops); del ops
    calls = {}
    for name, c in fz.items():
        if c['rank'] != r or name.endswith('_fast'):
            continue
        if c['kind'] == 'head':
            tag = (r, c['k'], c['width'])
            arms.add_head(tag, r, RK.load_head(Path(cfg['heads']) / 'output' / RK.head_file(*tag)))
            calls['head_frozen'] = (arms.head(tag, c['M'], c['steps'], c['iters']), c)
        else:
            calls['span_frozen'] = (arms.span(r, c['M'], c['steps'], c['iters']), c)
    Gj = jnp.asarray(G)
    oargs = (off['A'], off['sym'], off['lamA'], off['Dd'])
    for steps in cfg['rule_steps']:
        for iters in cfg['rule_iters']:
            run = make_rule_run(T / steps, steps, steps // 5, n, r, iters, HEAD['damping'])
            calls[f'rule_s{steps}_i{iters}'] = ((lambda run: lambda u0, nu: run(u0, nu, Gj, *oargs))(run),
                                               dict(kind='span_rule', rank=r, M=m_rule, rows=rows, steps=steps, iters=iters))
    outs = {}
    for name, (call, c) in calls.items():
        keep = set(range(len(truth))) if name.startswith('rule') else None
        errs, kept = P.run_cohort(call, truth, nus, keep=keep)
        rep['arms'][name] = dict(cfg=c, stats=stats(errs), errors=errs.tolist())
        if keep:
            outs[name] = kept
        log(f"{name}: {rep['arms'][name]['stats'].get('evolved_worst'):.4e} / {rep['arms'][name]['stats'].get('evolved_median'):.4e}")
        save()
    # convergence of the fixed sweeps: field gap between iteration counts at equal steps
    for steps in cfg['rule_steps']:
        names = [f'rule_s{steps}_i{i}' for i in cfg['rule_iters']]
        lo, hi = names[0], names[-1]
        gaps = [float(np.max(np.linalg.norm((outs[lo][c] - outs[hi][c]).reshape(6, -1), axis=1)) / np.linalg.norm(np.asarray(truth[c][0])))
                for c in range(len(truth))]
        rep['arms'][lo]['gap_to_more_iterations'] = dict(compare=hi, max=float(max(gaps)), median=float(np.median(gaps)))
    del outs
    # ---- timing (warm full calls, interleaved)
    tcases = [c for c in cfg['timing_cases'] if c < len(truth)]
    timing = {}
    for c in tcases:
        u0, nu = jnp.asarray(truth[c][0]), float(nus[c])
        samples, _ = P.time_block2({k: (lambda f: (lambda: f(u0, nu)))(v[0]) for k, v in calls.items()},
                                   cfg['reps'], 2, 20261203 + c)
        for k, v in samples.items():
            timing.setdefault(k, []).append(float(np.median(v)))
    rep['timing_ms'] = {k: dict(per_case_median=v, median=float(np.median(v))) for k, v in timing.items()}
    rep['complete'] = True; save(); log('done')


if __name__ == '__main__':
    main()
