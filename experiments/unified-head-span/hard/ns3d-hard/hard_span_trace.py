"""Amendment 2 trace: where does the rule span's early error on the harder family come from?

For the frozen head and the item-4 rule span (old tests, control-identical), at every output frame:
  error            as the benchmark (relative to ||u0||)
  displacement     distance between the energy centroids of prediction and reference (domain lengths)
  aligned error    error after translating the prediction so the centroids coincide
  in-bank drift    || a_pred - a_ref || with both fields centred on their own centroid and projected on
                   the bank (bank orthonormal), relative to ||u0||
  out-of-bank      part of the centred prediction outside the bank (zero up to round-off for a span field)
and the same for the best fit (projection of each reference frame). Diagnostic only; no bar."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pipeline as P
from pipeline import jax, jnp, SR, HEAD, log, jdump
import rank as RK
import hard_span as HS
import hard_span_wide as W


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert '2026111113' not in json.dumps(cfg['cohort']) and 'genB_test' not in json.dumps(cfg['cohort'])
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='hard-span-trace-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'), arms={})
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), jdump(a.out / 'summary.json', rep))
    n, r, T = cfg['mesh'], cfg['rank'], cfg['horizon']
    Gfull, ops = P.load_rom(cfg['bank'], n)
    G = np.ascontiguousarray(Gfull[:, :r])
    if float(np.max(np.abs(G.T @ G - np.eye(r)))) > 1e-10:
        Q, Rq = np.linalg.qr(G); G = np.ascontiguousarray(Q * np.sign(np.diag(Rq))[None, :])
    bank = json.loads((Path(cfg['bank']) / 'output/bank.json').read_text())
    sv = np.sqrt(np.maximum(np.asarray(bank['meshes'][str(n)]['pod_eigenvalues'], dtype=np.float64)[:r], 0)); sv = sv / sv[0]
    kold = int(np.ceil(n / 3)) - 1
    ids, lam = SR.test_mode_ids(n, ((2 * kold + 1) ** 3 - 1) // 2 * 4)
    A, Dd = W.tested_bank(G, n, ids)
    m, basis = W.rule_count(np.cumsum(A ** 2, axis=0), cfg['energy_rule'])
    off, rows, info = W.prepare_rule(G, n, ids, lam, A, Dd, m, sv, cfg['trunc_tol'])
    rep['offline'] = dict(M=m, rows=rows, rule_basis=basis); log(f'offline M={m} rows={rows}'); save()
    arrs, pars = P.load_truth(cfg['cohort'])
    truth = [P.to_mesh(f, n) for f in P.iter_cases(arrs)]
    nus = pars[:, -1]
    fz = json.loads((Path(cfg['frozen']) / f'frozen_{n}.json').read_text())['arms']
    arms = RK.RankArms(n, T, Gfull, ops); del ops
    Gj = jnp.asarray(G); calls = {}
    for name, c in fz.items():
        if c['rank'] == r and c['kind'] == 'head' and not name.endswith('_fast'):
            tag = (r, c['k'], c['width'])
            arms.add_head(tag, r, RK.load_head(Path(cfg['heads']) / 'output' / RK.head_file(*tag)))
            calls['head_frozen'] = arms.head(tag, c['M'], c['steps'], c['iters'])
    oargs = (off['A'], off['sym'], off['lamA'], off['Dd'])
    for steps, iters in cfg['settings']:
        run = HS.make_rule_run(T / steps, steps, steps // 5, n, r, iters, HEAD['damping'])
        calls[f'old_s{steps}_i{iters}'] = (lambda run: lambda u0, nu: run(u0, nu, Gj, *oargs))(run)

    @jax.jit
    def measure(pred, tr):
        norm = jnp.sqrt(jnp.sum(tr[0] ** 2))
        def one(p, t):
            cp, ct = SR.grid_centroid(p), SR.grid_centroid(t)
            d = (cp - ct + 0.5) % 1.0 - 0.5
            al = SR.shift_field(p, -d * n)
            ap = Gj.T @ SR.shift_field(p, -cp * n).ravel(); at = Gj.T @ SR.shift_field(t, -ct * n).ravel()
            out = jnp.sqrt(jnp.maximum(jnp.sum(p ** 2) - jnp.sum(ap ** 2), 0.))
            return jnp.stack((jnp.sqrt(jnp.sum((p - t) ** 2)) / norm, jnp.sqrt(jnp.sum(d ** 2)), jnp.sqrt(jnp.sum((al - t) ** 2)) / norm,
                              jnp.sqrt(jnp.sum((ap - at) ** 2)) / norm, out / norm))
        return jax.vmap(one)(pred, tr)

    @jax.jit
    def best(tr):
        def one(t):
            c = SR.grid_centroid(t)
            return SR.shift_field((Gj @ (Gj.T @ SR.shift_field(t, -c * n).ravel())).reshape(3, n, n, n), c * n)
        return jax.vmap(one)(tr)
    calls = dict(best_fit=None, **calls)
    for name, call in calls.items():
        vals = []
        for c in range(len(truth)):
            tr = jnp.asarray(truth[c])
            pred = best(tr) if call is None else call(tr[0], float(nus[c]))
            vals.append(np.asarray(measure(pred, tr)))
        vals = np.asarray(vals)                                 # (cases, 6 frames, 5 measures)
        rep['arms'][name] = dict(measures=['error', 'displacement', 'aligned_error', 'in_bank_drift', 'out_of_bank'], values=vals.tolist(),
                                 median_by_frame=np.median(vals, axis=0).tolist())
        log(f"{name}: median by frame error {np.round(100 * np.median(vals[:, :, 0], 0), 3)} aligned {np.round(100 * np.median(vals[:, :, 2], 0), 3)} "
            f"drift {np.round(100 * np.median(vals[:, :, 3], 0), 3)} disp {np.median(vals[:, :, 1], 0)}")
        save()
    rep['complete'] = True; save(); log('done')


if __name__ == '__main__':
    main()
