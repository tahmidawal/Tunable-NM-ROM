"""Development selection and once-only DHEAD confirmation; DHEAD-PROTOCOL.md."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import pipeline as P
from pipeline import jax, jnp, H, HR, HEAD, log, jdump
import rank as RK
import hard_dense as HD
from dhead import dense_bank, sha


def head_call(arms, r, hd, setting, dense):
    tag = (r, 8, 256)
    if tag not in arms.heads:
        arms.add_head(tag, r, hd)
    _, k, p, Z, Hc, Hn = arms.heads[tag]
    steps, iters, M = (setting[key] for key in ('steps', 'iters', 'M'))
    intervals = 20 if dense else 5
    assert steps % intervals == 0
    key = ('dhead', r, steps, iters, intervals)
    if key not in arms.cache:
        arms.cache[key] = HR.make_head_run(.2 / steps, steps, steps // intervals, 64, r, k, 0,
                                          iters=iters, damping=HEAD['damping'], ic_iters=HEAD['ic_iters'])
    run = arms.cache[key]
    args = (arms.prefix(r), *arms.sliced(r, M), p, jnp.zeros((r, 0)), Hc, Hn, Z)
    return lambda u0, nu: run(u0, nu, *args)


def errors(call, truths, nus, indices):
    result = []
    for tr, nu in zip(truths, nus):
        pred = call(jnp.asarray(tr[0]), float(nu))
        e = np.asarray(P.rel_err(pred, jnp.asarray(tr[indices])))
        result.append(e.tolist())
    return result


def reference(cfg, rep, save):
    fam = H.FAMILIES['B']; ncase = cfg['cases']
    if cfg['mode'] == 'fresh':
        frozen = json.loads(Path(cfg['frozen_file']).read_text())
        assert frozen['heldout_seed'] == cfg['seed'] and frozen['status'] == 'frozen-before-heldout'
        assert not cfg.get('smoke')
        rep['freeze_sha256'] = sha(cfg['frozen_file'])
        pars = H.parameters(cfg['seed'], ncase, fam)
        collisions = {}
        for seed in cfg['known_seeds']:
            known = H.parameters(seed, 512, fam)  # sealed seed: parameter draws only
            collisions[str(seed)] = int(np.all(np.isclose(pars[:, None], known[None], rtol=0, atol=1e-12), axis=2).sum())
        assert not any(collisions.values())
        rep['seed_check'] = dict(coincidences=collisions, parameters=pars.tolist())
        save()
        truths, _ = HD.regenerate(pars, fam, cfg['truth_n'], cfg['truth_dt'], 64)
    else:
        arrs, pars = P.load_truth([cfg['cohort']]); pars = pars[:ncase]
        assert np.array_equal(pars, P.cohort_params('dev', 64, fam)[:ncase])
        truths, store = HD.regenerate(pars, fam, cfg['truth_n'], cfg['truth_dt'], 64, store_n=arrs[0].shape[-1])
        gaps = [float(np.max(np.linalg.norm((store[c] - np.asarray(arrs[0][c])).reshape(6, -1), axis=1)) /
                      np.linalg.norm(np.asarray(arrs[0][c][0]))) for c in range(ncase)]
        rep['reference_control'] = dict(gaps=gaps, max_gap=max(gaps), passed=max(gaps) < 1e-8)
        assert rep['reference_control']['passed']
        del store, arrs
    rep['parameters'] = pars.tolist(); save()
    return truths, pars[:, -1]


def timed(calls, truth, nus, cases, reps):
    result = {name: dict(samples=[], errors=[], cases=[]) for name in calls}
    for c in cases:
        if c >= len(truth): continue
        u0, nu = jnp.asarray(truth[c][0]), float(nus[c])
        invoke = {name: (lambda f: lambda: f(u0, nu))(call) for name, (call, idx) in calls.items()}
        for name, call in invoke.items():
            for _ in range(2): jax.block_until_ready(call())
        # Sustained device work before each measured block; no timings from clock ramp.
        end = time.perf_counter() + 2.0
        while time.perf_counter() < end:
            for call in invoke.values(): jax.block_until_ready(call())
        samples = {name: [] for name in calls}; errs = {name: [] for name in calls}
        rng = np.random.default_rng(2026120622 + c)
        for _ in range(reps):
            for name in rng.permutation(list(calls)):
                t0 = time.perf_counter(); pred = invoke[name](); jax.block_until_ready(pred)
                elapsed = (time.perf_counter() - t0) * 1000
                # Accuracy belongs to this timed solver invocation; error evaluation is outside timing.
                e = np.asarray(P.rel_err(pred, jnp.asarray(truth[c][calls[name][1]])))
                samples[name].append(elapsed); errs[name].append(e.tolist())
        for name in calls:
            result[name]['samples'].append(samples[name]); result[name]['errors'].append(errs[name])
            result[name]['cases'].append(c)
    for row in result.values():
        row['median_ms'] = float(np.median(np.median(row['samples'], axis=1)))
        row['max_ms'] = float(np.max(row['samples']))
        row['outliers_above_2x_case_median'] = int(np.sum(np.asarray(row['samples']) > 2*np.median(row['samples'], axis=1)[:, None]))
    return result


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and jax.config.x64_enabled
    assert os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest' and 'genB_test' not in json.dumps(cfg)
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='DHEAD-eval-v1', config=cfg, config_sha256=sha(a.config), source_commit=os.environ.get('SOURCE_COMMIT'),
               job_id=os.environ.get('SLURM_JOB_ID'), gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid',
               '--format=csv,noheader'], text=True).strip(), f64=True, precision='highest', complete=False, ranks={})
    def save():
        rep['elapsed_seconds'] = time.perf_counter()-t0; jdump(a.out/'summary.json', rep)
    save()
    Gdense = dense_bank(cfg, rep)
    if cfg.get('dense_ops'):
        assert sha(cfg['dense_ops']) == cfg['dense_ops_sha256']
        ops = dict(np.load(cfg['dense_ops']))
        rep['operators'] = dict(loaded=cfg['dense_ops'], sha256=cfg['dense_ops_sha256'])
    else:
        ops, checks = P.build_ops(Gdense, 64, max(cfg['modes']))
        rep['operators'] = checks
        np.savez(a.out/'ops_dense.npz', **ops)
        rep['operators']['sha256'] = sha(a.out/'ops_dense.npz')
    arms = RK.RankArms(64, .2, Gdense, ops); del ops
    Gold, oldops = P.load_rom(cfg['old_bank'], 64)
    rep['old_bank_sha256'] = sha(Path(cfg['old_bank'])/'output/G_64.npy')
    rep['old_ops_sha256'] = sha(Path(cfg['old_bank'])/'output/ops_64.npz')
    if cfg['mode']=='fresh':
        pinned = json.loads(Path(cfg['frozen_file']).read_text())
        assert rep['old_bank_sha256'] == pinned['old_bank_sha256']
        assert rep['old_ops_sha256'] == pinned['old_ops_sha256']
        assert rep['bank_hashes_verified'] == pinned['bank_hashes']
        assert cfg['dense_ops_sha256'] == pinned['dense_ops_sha256']
        for r in cfg['ranks']:
            for key,folder in [('checkpoint_sha256',cfg['heads']),('old_checkpoint_sha256',cfg['old_heads'])]:
                assert sha(Path(folder)/RK.head_file(r,8,256)) == pinned['arms'][str(r)][key]
    oldarms = RK.RankArms(64, .2, Gold, oldops); del oldops
    oldev = np.asarray(json.loads((Path(cfg['old_bank'])/'output/bank.json').read_text())['meshes']['64']['pod_eigenvalues'])
    newev = np.load(Path(cfg['dense_bank'])/'eigenvalues.npy')
    frozen_old = json.loads(Path(cfg['paper_frozen']).read_text())['arms']
    frozen_new = json.loads(Path(cfg['frozen_file']).read_text())['arms'] if cfg['mode']=='fresh' else None
    if frozen_new:
        for r in cfg['ranks']:
            paper = next(c for k,c in frozen_old.items() if c['kind']=='head' and c['rank']==r and not k.endswith('_fast'))
            assert paper == frozen_new[str(r)]['paper_setting']
    # No held-out fields are generated until every frozen input has been checked.
    truths, nus = reference(cfg, rep, save)
    dense_idx = np.arange(21); output_idx = np.arange(0,21,4)
    for r in cfg['ranks']:
        rr = dict(development_rows=[], errors={}, settings={}, timing={}); rep['ranks'][str(r)] = rr
        path = Path(cfg['heads'])/RK.head_file(r,8,256)
        rr['checkpoint_sha256'] = sha(path)
        hd = RK.load_head(path)
        if frozen_new:
            assert rr['checkpoint_sha256'] == frozen_new[str(r)]['checkpoint_sha256']
            selected = frozen_new[str(r)]['setting']
        else:
            for M in cfg['modes']:
                for steps, iters in cfg['grid']:
                    setting = dict(M=M,steps=steps,iters=iters)
                    dense = steps % 20 == 0
                    idx = dense_idx if dense else output_idx
                    e = np.asarray(errors(head_call(arms,r,hd,setting,dense),truths,nus,idx))
                    oe = e[:,::4] if dense else e
                    row = dict(setting=setting, output_stats=P.stats(oe), errors_output=oe.tolist(),
                               errors_dense=e.tolist() if dense else None,
                               dense_unavailable_reason=None if dense else 'Ten integration steps do not visit every 0.01.')
                    rr['development_rows'].append(row)
                    log(f'DHEAD dev r={r} {setting} {row["output_stats"]}'); save()
            good = [x for x in rr['development_rows'] if x['output_stats']['finite']]
            assert good, 'all development settings nonfinite'
            best = min(x['output_stats']['evolved_worst'] for x in good)
            near = [x for x in good if x['output_stats']['evolved_worst'] <= 1.05*best]
            choice = min(near,key=lambda x:(x['setting']['steps']*x['setting']['iters'], x['setting']['M']))
            selected = choice['setting']
            rr['selection'] = dict(rule='minimum worst output error; cheapest within 5%', minimum_worst=best, selected=selected)
        rr['settings']['new_head'] = selected
        old = next(c for k,c in frozen_old.items() if c['kind']=='head' and c['rank']==r and not k.endswith('_fast'))
        oldhd = RK.load_head(Path(cfg['old_heads'])/RK.head_file(r,8,256))
        rr['old_checkpoint_sha256'] = sha(Path(cfg['old_heads'])/RK.head_file(r,8,256))
        if frozen_new:
            assert rr['old_checkpoint_sha256'] == frozen_new[str(r)]['old_checkpoint_sha256']
            assert old == frozen_new[str(r)]['paper_setting']
        rr['settings']['frozen_head'] = old
        calls = {}
        for name, aa, hh, setting in [('new_head',arms,hd,selected),('frozen_head',oldarms,oldhd,old)]:
            dense = setting['steps'] % 20 == 0
            call = head_call(aa,r,hh,setting,dense)
            idx = dense_idx if dense else output_idx
            rr['errors'][name] = dict(indices=idx.tolist(),values=errors(call,truths,nus,idx))
            calls[name+'_output'] = (head_call(aa,r,hh,setting,False),output_idx)
            if dense: calls[name+'_dense'] = (call,dense_idx)
        if cfg.get('expected_frozen_errors'):
            expected = np.asarray(cfg['expected_frozen_errors'][str(r)])[:len(truths)]
            got = np.asarray(rr['errors']['frozen_head']['values'])
            gap = float(np.max(np.abs(got-expected)/np.maximum(np.abs(expected),1e-15)))
            rr['frozen_error_control'] = dict(max_relative_gap=gap,passed=gap<1e-6)
            assert gap < 1e-6
        if cfg.get('spans',True):
            for name,G,ev,steps in [('dense_span',Gdense,newev,40),('old_span',Gold,oldev,20)]:
                g = np.ascontiguousarray(G[:,:r])
                # Match hard_dense's old-bank orthogonality repair exactly.
                if np.max(np.abs(g.T@g-np.eye(r))) > 1e-10:
                    Q,Rq = np.linalg.qr(g); g = np.ascontiguousarray(Q*np.sign(np.diag(Rq))[None,:])
                sv = np.sqrt(np.maximum(ev[:r],0)); sv /= sv[0]
                off, info = HD.rule_ops(g,64,sv,.98,1e-6)
                rr['settings'][name] = dict(steps=steps,iters=3,offline=info)
                call = HD.rule_call(g,off,64,r,steps,3,.2,steps//20)
                rr['errors'][name] = dict(indices=dense_idx.tolist(),values=errors(call,truths,nus,dense_idx))
                calls[name+'_dense'] = (call,dense_idx)
                calls[name+'_output'] = (HD.rule_call(g,off,64,r,steps,3,.2,steps//5),output_idx)
                save()
        rr['timing'] = timed(calls,truths,nus,cfg['timing_cases'],cfg['reps']); save()
        del calls; gc.collect()
    rep['complete'] = True; save(); log('DHEAD evaluation complete')


if __name__ == '__main__':
    main()
