"""conv-complexity 2D job `c2order`: time-step ladder and quadrature ladder of the 2D Burgers span model. One GPU.

Built on jcp-combined's c2common (setup, bank, settings, queries; imported unchanged). Per setting (R', main rule):
  1  ladder: every (form, scheme) in cfg['ladder']['forms_schemes'] at dt = DT0 * f for every f in dt_factors, at
     every level in cfg['ladder']['levels'] ('prod' = deployed tolerances, 'tight' = the order-check tolerances of
     jcp-p1-scaling), on every case (dev6 + val32); plus 'tighter' at the factors in cfg['ladder']['tighter_factors']
     (solver-contamination check of the finest steps);
  2  quadrature panel (optional, cfg['quad'] for this setting): one (form, scheme, dt, level) with the main rule replaced
     by each rule of cfg['quad']['rules'];
  3  G1a (jcp-combined): the generic LSPG-BE query at dt0, prod, must equal the vendor backward-Euler query.
Saved per setting: W_<setting>.npz (W (cases, runs, 6, R'), w0, run keys, case ids) in jcp-combined c2grid's schema, so
jcp-combined/score.py scores it unchanged (first-order in-job gate with --check, E0 offline). Run keys:
'<form>|<scheme>|<dt:.8g>|<level>' and, for the quadrature panel, '<form>|<scheme>|<dt:.8g>|<level>|rule=<rule>'.
Rows record in-job first-order errors (e_ST/e_S/e_TX per time, as c2grid), solver statistics and wall seconds of the
first call (compilation included for the first case of each run key; descriptive only, not a timing claim).

    python c2order.py --config configs/<attempt>.json --out <dir> [--dry-run]
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'jcp-combined'))

import numpy as np  # noqa: E402
import c2common as CC  # noqa: E402
from c2common import Q, QS, T2, DT0, sha  # noqa: E402
import jax  # noqa: E402

LEVELS = ('prod', 'tight', 'tighter')


def key(form, sc, dt, lev, rule=None):
    k = f'{form}|{sc}|{dt:.8g}|{lev}'
    return k if rule is None else f'{k}|rule={rule}'


def plan(cfg, spec):
    """[(role, form, scheme, dt, level, rule-or-None)] for one setting: ladder first, then the quadrature panel."""
    g = cfg['ladder']
    assert all(l in LEVELS for l in g['levels'])
    runs = [('main', form, sc, DT0 * f, lev, None) for form, sc in g['forms_schemes'] for f in g['dt_factors']
            for lev in g['levels']]
    runs += [('main', form, sc, DT0 * f, 'tighter', None) for form, sc in g['forms_schemes']
             for f in g.get('tighter_factors', []) if 'tighter' not in g['levels']]
    qd = cfg.get('quad')
    if qd and spec['name'] in qd['settings']:
        form, sc, f, lev = qd['run']
        for rule in qd['rules']:
            runs.append((f'q_{rule}' if rule != spec['rule'] else 'main', form, sc, DT0 * f, lev, rule))
    keys = [key(r[1], r[2], r[3], r[4], r[5]) for r in runs]
    assert len(set(keys)) == len(keys), 'duplicate run keys'
    return runs, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.dry_run:
        inv = {}
        for spec in cfg['settings']:
            runs, keys = plan(cfg, spec)
            inv[spec['name']] = dict(runs=len(runs), steps_per_case=sum(int(round(.25 / r[3])) for r in runs), keys=keys)
        print(json.dumps(inv, indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    CC.check_env(cfg)
    begin = time.perf_counter()
    el = lambda: round(time.perf_counter() - begin, 1)
    L = int(cfg['mesh'])
    s256 = max(1, L // 256)
    rep = dict(config=cfg, commit=CC.os.environ.get('SOURCE_COMMIT'), job_id=CC.os.environ.get('SLURM_JOB_ID'),
               backend=jax.default_backend(), gpu=jax.devices()[0].device_kind, nvidia_smi=CC.gpu_info(),
               jax_version=jax.__version__, mesh=L, checkpoint_sha256=QS.sha_file(T2.CKPT), cohorts={}, references={},
               setup={}, rows=[], g1a=[], complete=False)
    save = lambda: json.dump(QS.clean(rep), open(out / 'result.json', 'w'), indent=1)
    QS.burn(.05)
    cases = CC.load_cases(cfg, rep)
    refs = CC.load_refs(cfg, cases, rep)
    print('CASES', len(cases), 'REFS', len(refs), el(), flush=True)
    bank = CC.Bank(cfg, L)
    rep['setup']['bank'] = dict(edges=bank.edges, seconds=bank.seconds, M_max=bank.Mmax)
    U0 = {}
    for coh, c, ph in cases:
        u0n = Q.e.initial(L, ph)
        U0[(coh, c)] = (jax.numpy.asarray(u0n), float(ph[4]), float(np.linalg.norm(u0n[::s256, ::s256])))
    print('BANK', el(), flush=True)

    for spec in cfg['settings']:
        runs, keys = plan(cfg, spec)
        extra = {role: rule for role, _, _, _, _, rule in runs if role != 'main'}
        st = CC.Setting(bank, spec, rules=extra)
        rep['setup'][st.name] = dict(Rp=st.Rp, M=st.M, rule=spec['rule'], m=dict(st.m), trust=st.trust,
                                     A=T2.a_conditioning(st.base['A']), run_keys=keys)
        Wset = np.full((len(cases), len(runs), 6, st.Rp), np.nan)
        w0set = np.full((len(cases), st.Rp), np.nan)
        for ci, (coh, c, ph) in enumerate(cases):
            u0, nu, n0r = U0[(coh, c)]
            for i, (role, form, sc, dt, lev, rule) in enumerate(runs):
                t1 = time.perf_counter()
                v = st.call(role, form, sc, dt, lev, u0, nu)
                jax.block_until_ready(v)
                secs = time.perf_counter() - t1
                W = np.asarray(v['W'])
                Wset[ci, i] = W
                w0 = np.asarray(v['w0'])
                if i == 0:
                    w0set[ci] = w0
                assert np.array_equal(w0, w0set[ci]), 'initial coefficients differ across runs'
                stt = {k: np.asarray(x) for k, x in v['stats'].items()}
                fr = np.asarray(v['fields'][:, ::s256, ::s256])
                rep['rows'].append(dict(setting=st.name, run=keys[i], role=role, rule=rule or spec['rule'], form=form,
                                        scheme=sc, dt=dt, level=lev, cohort=coh, case=c, seconds_first=secs, stats=stt,
                                        finite=bool(np.isfinite(fr).all()),
                                        verified=bool(int(stt['nfail']) == 0 and np.isfinite(W).all()),
                                        **CC.errs(fr, refs, coh, c, n0r)))
                del v
            # G1a (jcp-combined): generic LSPG-BE dt0 prod must equal the vendor backward-Euler query
            ig = keys.index(key('LSPG', 'BE', DT0, 'prod'))
            vv = st.vendor(u0, nu)
            jax.block_until_ready(vv)
            Wv = np.asarray(vv['internal'])[::int(round(.05 / DT0))]
            g_ = dict(setting=st.name, cohort=coh, case=c,
                      w0_rel=float(np.linalg.norm(w0set[ci] - Wv[0]) / np.linalg.norm(Wv[0])),
                      W_rel=float(np.max(np.linalg.norm(Wset[ci, ig] - Wv, axis=1)) / np.linalg.norm(Wv[0])))
            g_['passed'] = bool(g_['W_rel'] <= 1e-8 and g_['w0_rel'] <= 1e-12)
            rep['g1a'].append(g_)
            if not g_['passed']:
                save()
                print('G1a FAILED: generic LSPG-BE differs from the vendor query; stopping', g_, flush=True)
                raise SystemExit(3)
            del vv
            print('CASE', st.name, ci, coh, c, el(), flush=True)
            if ci % 8 == 7:
                save()
        np.savez_compressed(out / f'W_{st.name}.npz', W=Wset, w0=w0set, runs=np.array(keys),
                            cases=np.array([f'{coh}|{c}' for coh, c, _ in cases]))
        try:
            rep['setup'][st.name]['peak_bytes'] = int(jax.devices()[0].memory_stats().get('peak_bytes_in_use', -1))
        except Exception:  # noqa: BLE001
            rep['setup'][st.name]['peak_bytes'] = -1
        save()
        del st
        gc.collect()
    rep['elapsed_seconds'] = el()
    rep['complete'] = True
    save()
    (out / 'COMPLETE').write_text('complete\n')
    print('C2ORDER COMPLETE', el(), flush=True)


if __name__ == '__main__':
    main()
