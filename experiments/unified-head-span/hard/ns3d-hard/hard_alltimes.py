"""Matched-solver speedup of the harder-family reduced models, measured at the output times and at all times
(ALLTIMES-PROTOCOL.md).

For each reduced arm (frozen heads; 21-frame-bank spans) and each classical configuration of a solver ladder
(mesh, CNAB2 or RK4, step count), on the same development cases at evaluation mesh n: errors at every 0.01
(21 frames) against the regenerated 192^3 reference truncated to n, with the benchmark's spectral error formula
for the classical solver (pipeline.fom_ladder) and rel_err for the reduced arms. Every callable returns its
21-frame trajectory and is timed the same way (warm, median of `reps` after 2 burn-in calls, per timing case;
median over timing cases). Speedup = time of the cheapest classical configuration at least as accurate, by the
stated statistic, divided by the arm's time.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
import numpy as np
import pipeline as P
from pipeline import jax, jnp, SR, HEAD, F, H, D, HR, log, jdump
import rank as RK
import hard_dense as HD

FR = 21


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def timed(fn, reps):
    for _ in range(2):
        jax.block_until_ready(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(fn()); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def stats4(e):
    e = np.asarray(e)
    if not np.all(np.isfinite(e)):
        return dict(finite=False)
    out = e[:, list(range(4, FR, 4))].max(axis=1); allt = e[:, 1:].max(axis=1)
    return dict(finite=True, out_worst=float(out.max()), out_median=float(np.median(out)),
                all_worst=float(allt.max()), all_median=float(np.median(allt)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert '2026111113' not in json.dumps(cfg) and 'genB_test' not in json.dumps(cfg), 'sealed test cohort'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='hard-alltimes-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(), arms={}, ladder={})
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), jdump(a.out / 'summary.json', rep))
    n, T, fam = cfg['mesh'], cfg['horizon'], H.FAMILIES[cfg['family']]
    assert sha(cfg['dense_bank']) == cfg['dense_bank_sha256'], 'dense bank file differs from the manifest'
    # ---- references: dense at n, and the initial field on every ladder mesh
    arrs, pars = P.load_truth([cfg['cohort']])
    nc = cfg['cases']; pars = pars[:nc]
    assert np.array_equal(pars, P.cohort_params('dev', 64, fam)[:nc])
    steps = D.nsteps_for(cfg['truth_dt'], fam['horizon'])
    solver = F.make_solver(cfg['truth_dt'], steps, steps // (FR - 1)); geom = F.geometry(cfg['truth_n'])
    truth_hat, u0s, gaps = [], [], []
    for i, p in enumerate(pars):
        x = solver(jnp.asarray(H.initial(cfg['truth_n'], p, fam)), float(p[-1]), geom)
        hat = F.fft(x)
        st = np.asarray(jnp.stack([H.truncate_field(x[t], arrs[0].shape[-1]) for t in range(0, FR, 4)]))
        gaps.append(float(np.max(np.linalg.norm((st - np.asarray(arrs[0][i])).reshape(6, -1), axis=1)) / np.linalg.norm(np.asarray(arrs[0][i][0]))))
        truth_hat.append(np.asarray(H.truncate_hat(hat, n)))                       # host memory; moved per use
        u0s.append({m: np.asarray(F.ifft(H.truncate_hat(hat[0], m))) for m in cfg['fom_meshes']})
        del x, hat
    rep['reproduction_gap_max'] = max(gaps); save()
    assert max(gaps) < 1e-8
    truth = [np.asarray(F.ifft(jnp.asarray(th))) for th in truth_hat]
    tn2 = [np.asarray(P._sq(jnp.asarray(th))) for th in truth_hat]
    nus = pars[:, -1]; tcases = [c for c in cfg['timing_cases'] if c < nc]
    log(f'references ready, reproduction gap {max(gaps):.1e}')
    # ---- classical ladder
    for m in cfg['fom_meshes']:
        g = F.geometry(m)
        for scheme, sl in (('cnab2', cfg['cn_steps']), ('rk4', cfg['rk_steps'])):
            for s in sl:
                run = F.make_solver(T / s, s, s // (FR - 1), scheme=scheme)
                errs = []
                for c in range(nc):
                    pred = run(jnp.asarray(u0s[c][m]), float(nus[c]), g)
                    q = min(m, n)
                    ph = F.fft(pred) * jnp.asarray(H.keep_mask(m))
                    pa = ph if q == m else H.truncate_hat(ph, q)
                    th = jnp.asarray(truth_hat[c]); ts = th if q == n else H.truncate_hat(th, q)
                    e2 = P._sq(pa - ts) + jnp.asarray(tn2[c]) - P._sq(ts)
                    e = np.sqrt(np.maximum(np.asarray(e2), 0) / float(tn2[c][0]))
                    errs.append([float(x) if np.isfinite(x) else float('inf') for x in e])
                sec = [timed(lambda: run(jnp.asarray(u0s[c][m]), float(nus[c]), g), cfg['reps']) for c in tcases] if np.all(np.isfinite(errs)) else []
                rep['ladder'][f'{scheme}|{m}|{s}'] = dict(scheme=scheme, mesh=m, steps=s, errors=errs, stats=stats4(errs),
                                                          seconds=sec, seconds_median=float(np.median(sec)) if sec else None)
        log(f'ladder mesh {m} done'); save()
    # ---- reduced arms
    Gfull, ops = P.load_rom(cfg['bank'], n)
    fz = json.loads((Path(cfg['frozen']) / f'frozen_{n}.json').read_text())['arms']
    arms = RK.RankArms(n, T, Gfull, ops); del ops
    Gd_all = np.load(cfg['dense_bank']); evd = np.load(cfg['dense_eigenvalues'])
    calls = {}
    for name in cfg['head_arms']:
        c_ = fz[name]; r = c_['rank']; tag = (r, c_['k'], c_['width'])
        if tag not in arms.heads:
            arms.add_head(tag, r, RK.load_head(Path(cfg['heads']) / 'output' / RK.head_file(*tag)))
        rr, k, p, Z, Hc, Hn = arms.heads[tag]
        assert c_['steps'] % (FR - 1) == 0
        hrun = HR.make_head_run(T / c_['steps'], c_['steps'], c_['steps'] // (FR - 1), n, r, k, 0, iters=c_['iters'],
                                damping=HEAD['damping'], ic_iters=HEAD['ic_iters'])
        hargs = (arms.prefix(r), *arms.sliced(r, c_['M']), p, jnp.zeros((r, 0)), Hc, Hn, Z)
        calls[name] = ((lambda hrun, hargs: lambda u0, nu: hrun(u0, nu, *hargs))(hrun, hargs), c_)
    for r in cfg['span_ranks']:
        Gd = np.ascontiguousarray(Gd_all[:, :r]); sv = np.sqrt(np.maximum(evd[:r], 0)); sv /= sv[0]
        off, info = HD.rule_ops(Gd, n, sv, cfg['energy_rule'], cfg['trunc_tol'])
        for s, it in cfg['span_settings']:
            calls[f'span21_r{r}_s{s}_i{it}'] = (HD.rule_call(Gd, off, n, r, s, it, T, s // (FR - 1)),
                                                dict(kind='span', rank=r, steps=s, iters=it, M=info['M'], rows=info['compressed_rows'], rule_basis=info['rule_basis']))
    for name, (call, c_) in calls.items():
        errs = HD.run_errors(call, truth, nus)
        sec = [timed(lambda: call(jnp.asarray(truth[c][0]), float(nus[c])), cfg['reps']) for c in tcases]
        rep['arms'][name] = dict(cfg=c_, errors=errs.tolist(), stats=stats4(errs), seconds=sec, seconds_median=float(np.median(sec)))
        log(f"{name}: {rep['arms'][name]['stats']} {1e3 * rep['arms'][name]['seconds_median']:.1f} ms"); save()
    rep['complete'] = True; save(); log('done')


if __name__ == '__main__':
    main()
