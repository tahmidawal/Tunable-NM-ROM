"""DHEAD registered experiment. Reuses the frozen paper training/solver routines."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import pipeline as P
from pipeline import jax, jnp, H, F, D, HR, HEAD, log, jdump
import rank as RK


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dense_bank(cfg, rep):
    root = Path(cfg['dense_bank'])
    checks = {}
    for name, expected in cfg['bank_hashes'].items():
        got = sha(root / name)
        assert got == expected, (name, got, expected)
        checks[name] = got
    rep['bank_hashes_verified'] = checks
    G = np.load(root / 'G_dense_64.npy')
    assert G.shape == (3 * cfg['mesh'] ** 3, 128) and G.dtype == np.float64
    return G


def data(cfg, out, rep, save):
    G = jnp.asarray(dense_bank(cfg, rep))
    fam = H.FAMILIES[cfg['family']]
    start, count = cfg['start'], cfg['count']
    pars = P.cohort_params('head', 512, fam)[start:start + count]
    steps = D.nsteps_for(cfg['truth_dt'], fam['horizon'])
    solver = F.make_solver(cfg['truth_dt'], steps, steps // 20)
    geom = F.geometry(cfg['truth_n'])
    proj = P.make_project(cfg['mesh'])
    coeff, outside, energy, seconds = [], [], [], []
    for i, p in enumerate(pars):
        t0 = time.perf_counter()
        x = solver(jnp.asarray(H.initial(cfg['truth_n'], p, fam)), float(p[-1]), geom)
        assert bool(jnp.all(jnp.isfinite(x)))
        ca, co, ce = [], [], []
        for frame in x:
            c, o, e = proj(H.truncate_field(frame, cfg['mesh']), G)
            ca.append(np.asarray(c)); co.append(float(o)); ce.append(float(e))
        coeff.append(ca); outside.append(co); energy.append(ce)
        seconds.append(time.perf_counter() - t0)
        del x
        rep['generated_cases'] = i + 1
        if i % 8 == 0:
            log(f'DHEAD data {i+1}/{count} case_seconds={seconds[-1]:.2f}'); save()
    dst = out / 'coeff_64.npz'
    np.savez(dst, a=np.asarray(coeff), outside=np.asarray(outside), energy=np.asarray(energy), params=pars, start=start)
    rep.update(case_seconds=seconds, coefficient_sha256=sha(dst), shape=list(np.asarray(coeff).shape),
               parameters=pars.tolist(), start=start, count=count)


def training_data(cfg, rep):
    shards = sorted((np.load(Path(d) / 'coeff_64.npz') for d in cfg['coefficient_dirs']), key=lambda x: int(x['start']))
    pos = 0
    for z in shards:
        assert int(z['start']) == pos
        pos += len(z['a'])
    coef = np.concatenate([z['a'] for z in shards])
    outside = np.concatenate([z['outside'] for z in shards])
    energy = np.concatenate([z['energy'] for z in shards])
    pars = np.concatenate([z['params'] for z in shards])
    assert np.array_equal(pars, P.cohort_params('head', 512, H.FAMILIES['B'])[:pos])
    assert coef.shape == (pos, 21, 128)
    assert all(np.isfinite(x).all() for x in (coef, outside, energy))
    assert np.all(energy > 0)
    if not cfg.get('smoke'):
        assert pos == 512
    count = cfg.get('training_cases', pos)
    rep['coefficient_hashes'] = {str(Path(d) / 'coeff_64.npz'): sha(Path(d) / 'coeff_64.npz') for d in cfg['coefficient_dirs']}
    return coef[:count], outside[:count], energy[:count]


def fit_summary(p, Z, coeffs, outside, u0sq, case_of, tr, va):
    Zj = jnp.asarray(Z); Hc = HR.head_apply(p, Zj)
    fit, errors = {}, {}
    for label, mask in [('train', tr), ('val', va)]:
        e = np.asarray(HR.head_floor_errors(p, Zj, Hc, coeffs[mask, None, :], outside[mask, None],
                                           u0sq[case_of[mask]], jnp.zeros((coeffs.shape[-1], 0)), HEAD['ic_iters']))[:, 0]
        floor = np.sqrt(outside[mask] / u0sq[case_of[mask]])
        assert np.isfinite(e).all()
        fit[label] = dict(median=float(np.median(e)), worst=float(np.max(e)),
                          bank_only_median=float(np.median(floor)), bank_only_worst=float(np.max(floor)))
        errors[label] = e.tolist()
    return fit, errors


def train(cfg, out, rep, save):
    if cfg['bank_kind'] == 'dense':
        del_bank = dense_bank(cfg, rep); del del_bank
    coef, outside, energy = training_data(cfg, rep)
    ncase, frames, _ = coef.shape
    case_of = np.repeat(np.arange(ncase), frames)
    u0sq = energy[:, 0]
    weights = 1.0 / u0sq[case_of]; weights /= weights.mean()
    va = case_of % HEAD['val_every'] == HEAD['val_every'] - 1; tr = ~va
    assert va.any() and tr.any()
    rep['split'] = dict(cases=ncase, frames=frames, train_states=int(tr.sum()), val_states=int(va.sum()),
                        validation_cases=np.where(np.arange(ncase) % 8 == 7)[0].tolist())
    rep['recipe'] = dict(HEAD, k=8, actual_seed=HEAD['seed'] + 8)
    rep['ranks'] = {}
    for r in cfg['ranks']:
        t0 = time.perf_counter()
        coeffs = np.ascontiguousarray(coef[..., :r].reshape(-1, r))
        o = np.maximum(outside + np.sum(coef[..., r:] ** 2, axis=-1), 0).reshape(-1)
        steps = 400 if cfg.get('smoke') else HEAD['steps']
        p, codes, info = HR.init_head(jax.random.PRNGKey(HEAD['seed'] + 8), coeffs[tr], weights[tr], 8, HEAD['width'])
        p, codes, curve = HR.train_head(p, codes, coeffs[tr], weights[tr], steps, HEAD['lr'], HEAD['floor_lr'],
                                        HEAD['code_reg'], log=log, log_every=200 if cfg.get('smoke') else 20000)
        Z = HR.best_codes(p, codes, coeffs[tr])
        fit, errors = fit_summary(p, Z, coeffs, o, u0sq, case_of, tr, va)
        dst = out / RK.head_file(r, 8, HEAD['width'])
        np.savez(dst, Z=Z, **{f'p_{key}': np.asarray(v) for key, v in p.items()})
        row = dict(fit=fit, errors=errors, curve=curve, steps=steps, init=info, seconds=time.perf_counter() - t0,
                   checkpoint_sha256=sha(dst))
        if cfg['bank_kind'] == 'old':
            prior = json.loads((Path(cfg['old_heads']) / 'romdev.json').read_text())
            expected = prior['ranks'][str(r)]['heads']['k8_w256']['fit']
            hd = RK.load_head(Path(cfg['old_heads']) / RK.head_file(r, 8, 256))
            oldfit, olderrors = fit_summary({key: jnp.asarray(v) for key, v in hd['p'].items()}, hd['Z'],
                                           coeffs, o, u0sq, case_of, tr, va)
            ratios = {key: fit['val'][key] / expected['val'][key] for key in ('median', 'worst')}
            row['control'] = dict(expected=expected, frozen_refit=oldfit, frozen_refit_errors=olderrors,
                                  val_ratios=ratios, pass_approximate=all(abs(v-1) <= .05 for v in ratios.values()))
        rep['ranks'][str(r)] = row
        log(f'DHEAD train {cfg["bank_kind"]} rank={r} fit={fit}'); save()
        jax.clear_caches(); gc.collect()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(); cfg = json.loads(args.config.read_text())
    assert jax.default_backend() == 'gpu' and jax.config.x64_enabled
    assert os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert 'genB_test' not in json.dumps(cfg)
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    rep = dict(schema='DHEAD-v1', config=cfg, config_sha256=sha(args.config), source_commit=os.environ.get('SOURCE_COMMIT'),
               job_id=os.environ.get('SLURM_JOB_ID'), gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid',
               '--format=csv,noheader'], text=True).strip(), f64=True, precision='highest', complete=False)
    def save():
        rep['elapsed_seconds'] = time.perf_counter() - t0
        jdump(args.out / 'summary.json', rep)
    save()
    {'data': data, 'train': train}[cfg['mode']](cfg, args.out, rep, save)
    rep['complete'] = True; save(); log('DHEAD complete')


if __name__ == '__main__':
    main()
