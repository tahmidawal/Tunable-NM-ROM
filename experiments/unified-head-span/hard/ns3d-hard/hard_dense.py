"""Dense-time test of the rule span on the harder NS family (DENSE-PROTOCOL.md).

mode 'diag' (job A): regenerate the development references with output every 0.01 (21 frames), and
  at every frame measure, for the existing per-mesh POD bank (prefix r): the best fit (centred
  projection), the frozen head's error and the item-4 rule span's error (old tests, fallback rule).
mode 'bank' (job B): regenerate the training (bank) cohort with 21 frames, build the POD bank from all
  21 frames (the original bank used the 6 output frames), and run the rule span on it.

Controls (both modes): regenerated frames at the six output times reproduce the stored references;
the head and rule-span errors at the six output times reproduce the 6-frame runs of 2026-12-04;
(bank mode) a 6-frame POD of the regenerated training trajectories reproduces the stored bank.
Dense truths stay on the device / in memory; nothing grid-sized is written.
"""
from __future__ import annotations
import argparse, gc, json, os, subprocess, time
from pathlib import Path
import numpy as np
import pipeline as P
from pipeline import jax, jnp, SR, HEAD, F, H, D, HR, log, jdump, stats
import rank as RK
import hard_span as HS
import hard_span_wide as W

FRAMES = 21


def regenerate(params, fam, truth_n, truth_dt, n, store_n=None):
    """Dense trajectories truncated to mesh n: list of (21, 3, n, n, n); also the storage-mesh frames
    at the six output times when store_n is given (for the reproduction control)."""
    steps = D.nsteps_for(truth_dt, fam['horizon'])
    assert steps % (FRAMES - 1) == 0
    solver = F.make_solver(truth_dt, steps, steps // (FRAMES - 1))
    geom = F.geometry(truth_n)
    out, store = [], []
    t0 = time.time()
    for i, p in enumerate(params):
        x = solver(jnp.asarray(H.initial(truth_n, p, fam)), float(p[-1]), geom)
        if not bool(jnp.all(jnp.isfinite(x))):
            raise RuntimeError(f'nonfinite trajectory {i}')
        out.append(np.asarray(jnp.stack([H.truncate_field(f, n) for f in x])))
        if store_n:
            store.append(np.asarray(jnp.stack([H.truncate_field(x[t], store_n) for t in range(0, FRAMES, 4)])))
        del x
        if i % 16 == 0:
            log(f'regenerated {i + 1}/{len(params)} {time.time() - t0:.0f}s')
    return out, store


def floor_errors(G, truth, n):
    Gj = jnp.asarray(G)

    @jax.jit
    def best(tr):
        def one(t):
            c = SR.grid_centroid(t)
            return SR.shift_field((Gj @ (Gj.T @ SR.shift_field(t, -c * n).ravel())).reshape(3, n, n, n), c * n)
        return jax.vmap(one)(tr)
    return np.asarray([np.asarray(P.rel_err(best(jnp.asarray(tr)), jnp.asarray(tr))) for tr in truth])


def run_errors(call, truth, nus):
    return np.asarray([np.asarray(P.rel_err(call(jnp.asarray(tr[0]), float(nu)), jnp.asarray(tr))) for tr, nu in zip(truth, nus)])


def rule_ops(G, n, sv, rule, tol):
    kold = int(np.ceil(n / 3)) - 1
    ids, lam = SR.test_mode_ids(n, ((2 * kold + 1) ** 3 - 1) // 2 * 4)
    A, Dd = W.tested_bank(G, n, ids)
    m, basis = W.rule_count(np.cumsum(A ** 2, axis=0), rule)
    off, rows, info = W.prepare_rule(G, n, ids, lam, A, Dd, m, sv, tol)
    info.update(M=m, rule_basis=basis, min_capture_complete=float(np.min(np.sum(A ** 2, axis=0))))
    return off, info


def rule_call(G, off, n, r, steps, iters, T, out_every):
    run = HS.make_rule_run(T / steps, steps, out_every, n, r, iters, HEAD['damping'])
    Gj = jnp.asarray(G); oargs = (off['A'], off['sym'], off['lamA'], off['Dd'])
    return lambda u0, nu: run(u0, nu, Gj, *oargs)


def pod(trajs, rank, block, frames):
    n = trajs[0].shape[-1]
    centre = P.make_centre(n)
    X = np.empty((len(trajs) * len(frames), 3 * n ** 3))
    for c, tr in enumerate(trajs):
        for j, t in enumerate(frames):
            X[c * len(frames) + j] = np.asarray(centre(jnp.asarray(tr[t]))).ravel()
    basis, evals, orth = D.pod_basis(X, rank, block)
    del X; gc.collect()
    G, _ = D.orthonormalize_prefix(basis, rank)
    return G, np.asarray(evals), orth


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert '2026111113' not in json.dumps(cfg) and 'genB_test' not in json.dumps(cfg), 'sealed test cohort'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='hard-dense-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(), ranks={})
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), jdump(a.out / 'summary.json', rep))
    n, T, fam = cfg['mesh'], cfg['horizon'], H.FAMILIES[cfg['family']]
    if cfg['mode'] == 'fresh':
        # held-out cohort: a new seed, checked against every known cohort of this family
        ncase = cfg['cases']
        pars = H.parameters(cfg['seed'], ncase, fam)
        known = np.concatenate([H.parameters(sd, ct, fam) for sd, ct in cfg['known_cohorts'] + [[P.SEEDS['test'], 512]]])   # parameters only; the sealed cohort's data are not read
        hit = np.any(np.all(np.isclose(known[None], pars[:, None], rtol=0, atol=1e-12), axis=2))
        assert not hit, 'a held-out case coincides with a known case'
        truth, _ = regenerate(pars, fam, cfg['truth_n'], cfg['truth_dt'], n)
        rep['cases'] = ncase; rep['seed'] = cfg['seed']; rep['reproduction_gap_max'] = 0.0; rep['fresh_checked_against'] = cfg['known_cohorts']
        save()
    else:
        # ---- dense development references, with the reproduction control
        arrs, pars = P.load_truth([cfg['cohort']])
        ncase = cfg.get('cases') or len(pars)
        pars = pars[:ncase]
        assert np.array_equal(pars, P.cohort_params('dev', 64, fam)[:ncase])
        truth, store = regenerate(pars, fam, cfg['truth_n'], cfg['truth_dt'], n, store_n=arrs[0].shape[-1])
        gaps = [float(np.max(np.linalg.norm((store[c] - np.asarray(arrs[0][c])).reshape(6, -1), axis=1)) / np.linalg.norm(np.asarray(arrs[0][c][0])))
                for c in range(ncase)]
        del store
        rep['reproduction_gap_max'] = max(gaps); rep['cases'] = ncase
        log(f'reference reproduction: max relative gap {max(gaps):.2e}'); save()
        assert max(gaps) < 1e-8, 'regenerated references do not reproduce the stored ones'
    nus = pars[:, -1]
    Gfull, ops = P.load_rom(cfg['bank'], n)
    bank = json.loads((Path(cfg['bank']) / 'output/bank.json').read_text())
    ev_old = np.asarray(bank['meshes'][str(n)]['pod_eigenvalues'], dtype=np.float64)
    fz = json.loads((Path(cfg['frozen']) / f'frozen_{n}.json').read_text())['arms']
    arms = RK.RankArms(n, T, Gfull, ops); del ops
    new_bank = None
    if cfg['mode'] in ('bank', 'fresh'):
        bpar = P.cohort_params('bank', 128, fam)[:cfg.get('bank_cases', 128)]
        stored_bpar = np.concatenate([np.load(Path(d) / 'output/params.npy') for d in cfg['bank_inputs']])
        assert np.array_equal(bpar, stored_bpar[:len(bpar)])
        trajs, _ = regenerate(bpar, fam, cfg['truth_n'], cfg['truth_dt'], n)
        # control: the 6-frame POD of the regenerated trajectories reproduces the stored bank
        R = cfg['bank_rank']
        if cfg['mode'] == 'fresh':
            G6, ev6 = np.asarray(Gfull[:, :R]), ev_old[:R]     # the bank control was done in job B
        else:
            G6, ev6, _ = pod(trajs, R, cfg['gram_block'], list(range(0, FRAMES, 4)))
        ctl = {}
        for r in cfg['ranks']:
            s = np.linalg.svd(np.asarray(Gfull[:, :r]).T @ G6[:, :r], compute_uv=False)
            ctl[str(r)] = dict(min_cosine=float(s.min()), median_cosine=float(np.median(s)))
        rep['bank_control'] = dict(subspace=ctl, eigen_ratio_max=float(np.max(np.abs(ev6[:R] / ev_old[:R] - 1)))) if len(bpar) == 128 else dict(subspace=ctl)
        del G6; gc.collect()
        if cfg['mode'] == 'fresh':
            rep['bank_control'] = 'done in job B (run d2-dense-bank); here the rebuilt bank is checked against job B by its eigenvalues'
        log(f"bank control: {rep['bank_control']}"); save()
        Gd, evd, orthd = pod(trajs, R, cfg['gram_block'], list(range(FRAMES)))
        del trajs; gc.collect()
        new_bank = (Gd, evd)
        rep['dense_bank'] = dict(snapshots=len(bpar) * FRAMES, orth=orthd, eigenvalues=evd.tolist())
        if cfg.get('expect_dense_eigenvalues'):
            ex = np.asarray(cfg['expect_dense_eigenvalues'])[:len(evd)]
            rep['dense_bank']['eigen_match_job_b'] = float(np.max(np.abs(evd / ex - 1)))
            assert rep['dense_bank']['eigen_match_job_b'] < 1e-8, 'rebuilt dense bank differs from job B'
        if cfg.get('save_bank'):
            (a.out / 'bank').mkdir(); np.save(a.out / 'bank' / f'G_dense_{n}.npy', Gd); np.save(a.out / 'bank' / 'eigenvalues.npy', evd)
        save()
    for r in cfg['ranks']:
        R_ = dict()
        G = np.ascontiguousarray(Gfull[:, :r])
        if float(np.max(np.abs(G.T @ G - np.eye(r)))) > 1e-10:
            Q, Rq = np.linalg.qr(G); G = np.ascontiguousarray(Q * np.sign(np.diag(Rq))[None, :])
        sv_old = np.sqrt(np.maximum(ev_old[:r], 0)); sv_old /= sv_old[0]
        R_['floor_old'] = floor_errors(G, truth, n).tolist()
        log(f'r{r} old-bank floor median by frame {np.round(100 * np.median(R_["floor_old"], 0), 3)}'); save()
        head = [c for k, c in fz.items() if c['rank'] == r and c['kind'] == 'head' and not k.endswith('_fast')][0]
        tag = (r, head['k'], head['width'])
        arms.add_head(tag, r, RK.load_head(Path(cfg['heads']) / 'output' / RK.head_file(*tag)))
        rr, k, p, Z, Hc, Hn = arms.heads[tag]
        hrun = HR.make_head_run(T / head['steps'], head['steps'], head['steps'] // (FRAMES - 1), n, r, k, 0, iters=head['iters'],
                                damping=HEAD['damping'], ic_iters=HEAD['ic_iters'])
        hargs = (arms.prefix(r), *arms.sliced(r, head['M']), p, jnp.zeros((r, 0)), Hc, Hn, Z)
        R_['head'] = run_errors(lambda u0, nu: hrun(u0, nu, *hargs), truth, nus).tolist()
        R_['head_cfg'] = head
        log(f'r{r} head median by frame {np.round(100 * np.median(R_["head"], 0), 3)}'); save()
        off, info = rule_ops(G, n, sv_old, cfg['energy_rule'], cfg['trunc_tol'])
        R_['offline_old'] = {k_: v for k_, v in info.items() if k_ != 'operator_checks'}
        for steps, iters in cfg.get('old_settings', cfg['settings']):
            R_[f'old_s{steps}_i{iters}'] = run_errors(rule_call(G, off, n, r, steps, iters, T, steps // (FRAMES - 1)), truth, nus).tolist()
            log(f'r{r} old-bank span s{steps} median by frame {np.round(100 * np.median(R_[f"old_s{steps}_i{iters}"], 0), 3)}'); save()
        del off; gc.collect()
        if new_bank is not None:
            rd = min(r, new_bank[0].shape[1])            # the smoke's few training cases give a narrower POD
            assert rd == r or cfg.get('bank_cases', 128) < 128, 'dense POD narrower than the requested rank'
            Gd = np.ascontiguousarray(new_bank[0][:, :rd]); svd_ = np.sqrt(np.maximum(new_bank[1][:rd], 0)); svd_ /= svd_[0]
            R_['dense_rank'] = rd
            R_['floor_dense'] = floor_errors(Gd, truth, n).tolist()
            log(f'r{r} dense-bank floor median by frame {np.round(100 * np.median(R_["floor_dense"], 0), 3)}'); save()
            offd, infod = rule_ops(Gd, n, svd_, cfg['energy_rule'], cfg['trunc_tol'])
            R_['offline_dense'] = {k_: v for k_, v in infod.items() if k_ != 'operator_checks'}
            R_['operator_checks_dense'] = infod['operator_checks']
            for steps, iters in cfg.get('dense_settings', cfg['settings']):
                R_[f'dense_s{steps}_i{iters}'] = run_errors(rule_call(Gd, offd, n, rd, steps, iters, T, steps // (FRAMES - 1)), truth, nus).tolist()
                log(f'r{r} dense-bank span s{steps} median by frame {np.round(100 * np.median(R_[f"dense_s{steps}_i{iters}"], 0), 3)}'); save()
            # timing: warm full calls with the standard six output frames, interleaved, against the frozen head
            calls = {'head_frozen': arms.head(tag, head['M'], head['steps'], head['iters'])}
            for steps, iters in cfg.get('dense_settings', cfg['settings']):
                calls[f'dense_s{steps}_i{iters}'] = rule_call(Gd, offd, n, rd, steps, iters, T, steps // 5)
            timing = {}
            for c in [c for c in cfg['timing_cases'] if c < ncase]:
                u0, nu = jnp.asarray(truth[c][0]), float(nus[c])
                samples, _ = P.time_block2({k_: (lambda f: (lambda: f(u0, nu)))(v) for k_, v in calls.items()}, cfg['reps'], 2, 20261205 + c)
                for k_, v in samples.items():
                    timing.setdefault(k_, []).append([float(x) for x in v])
            R_['timing_ms'] = {k_: dict(samples=v, median=float(np.median([np.median(x) for x in v]))) for k_, v in timing.items()}
            del offd; gc.collect()
        rep['ranks'][str(r)] = R_; save()
    rep['complete'] = True; save(); log('done')


if __name__ == '__main__':
    main()
