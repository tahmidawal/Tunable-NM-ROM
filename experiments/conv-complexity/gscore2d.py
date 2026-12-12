"""G-score for this lane's 2D c2order archives (replaces `score.py --check`, which reads c2grid-only config fields).

Same contract as jcp-combined/score.py score2d's check (codex-code-1 item 1): the archived coefficients W are decoded
through score.py's independent path (bank at the reference lattice, `score2d(check=False)`) and scored against the
ORIGINAL first-order references (registry entry 2d_first_order); every in-job error e_{ST,S,TX} at every output time of
every row must be reproduced (|x - y| <= 1e-13 + 1e-10 |y|); rows, archive entries and the driver's planned inventory
(c2order.plan) must coincide exactly; the negative controls (case swap, output-time shift, ST/S swap, coordinate shift
of the dev6/0 field at t = 0.05) must each break agreement by > 1e-6. The result is bound to result.json by sha256.
Exit status 1 on fail.

    python gscore2d.py --run <archive>/output --out checks/gscore-<attempt>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'jcp-combined'))
import score as SC  # noqa: E402  (imports `offline` first: CPU, x64, highest)
import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE))
import c2order as C2O  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run = Path(a.run)
    res = json.loads((run / 'result.json').read_text())
    assert res.get('complete'), 'run not complete'
    cfg = res['config']
    ent = SC.validate_entry('2d_first_order')
    out, _, _, _ = SC.score2d(ent, run, False)
    gate = dict(compared=0, expected=0, worst=0., failures=0, nonfinite=0)
    rows = {(r['setting'], r['run'], r['cohort'], int(r['case'])): r for r in res['rows']}
    assert len(rows) == len(res['rows']), 'duplicate result rows'
    for (s, k, coh, c), r in rows.items():
        sc = out.get(f'{s}|{k}|{coh}|{c}')
        for t in ('ST', 'S', 'TX'):
            gate['expected'] += 6
            if sc is None:
                continue
            for j in range(6):
                x = sc[t]['per_time'][j]
                y = r[f'e_{t}_per_time'][j]
                y = np.nan if y is None else y
                gate['compared'] += 1
                if not (np.isfinite(x) and np.isfinite(y)):
                    gate['nonfinite'] += 1
                    ok_nf = not (np.isfinite(x) or np.isfinite(y)) and not r.get('verified', True)
                    gate['failures'] += 0 if ok_nf else 1
                    continue
                gate['worst'] = max(gate['worst'], abs(x - y))
                gate['failures'] += 0 if SC.tol_ok(x, y) else 1
    # coverage: planned inventory == rows == archive
    cases_ = [(coh, int(c)) for coh in cfg['cohorts'] for c in
              (cfg.get('case_subset', {}).get(coh) if cfg.get('case_subset', {}).get(coh) is not None
               else range(res['cohorts'][coh]['n']))]
    expected, arch = set(), set()
    for spec in cfg['settings']:
        _, keys = C2O.plan(cfg, spec)
        assert keys == res['setup'][spec['name']]['run_keys'], 'result run keys differ from the plan'
        expected |= {(spec['name'], k, coh, c) for k in keys for coh, c in cases_}
        z = np.load(run / f"W_{spec['name']}.npz")
        assert [str(k) for k in z['runs']] == keys, 'archive run keys differ from the plan'
        arch |= {(spec['name'], str(k), str(cc).split('|')[0], int(str(cc).split('|')[1])) for k in z['runs'] for cc in z['cases']}
    rowk = set(rows)
    gate.update(rows_without_archive=len(rowk - arch), archive_without_rows=len(arch - rowk),
                inventory_mismatch=len(expected ^ rowk), unverified_rows=sum(not r.get('verified', False) for r in res['rows']),
                g1a_all_passed=bool(res['g1a']) and all(g['passed'] for g in res['g1a']), g1a_count=len(res['g1a']))
    # negative controls (score.py score2d, on the first setting's LSPG-BE dt0 prod run of dev6/0)
    s0 = cfg['settings'][0]['name']
    z = np.load(run / f'W_{s0}.npz')
    W, keys, cases = z['W'], [str(k) for k in z['runs']], [str(c) for c in z['cases']]
    k0 = keys.index(C2O.key('LSPG', 'BE', C2O.DT0, 'prod'))
    ci0 = cases.index('dev6|0')
    r0 = rows[(s0, keys[k0], 'dev6', 0)]
    Q, G = SC.bank2d(W.shape[-1])
    n0 = float(np.linalg.norm(Q.e.initial(256, np.asarray(res['cohorts']['dev6']['physical'][0]))))
    refs = SC.load_ref2d(ent, 'dev6', 0)
    U = SC.decode2d(G, W[ci0, k0])
    e = lambda U_, R_: max(float(np.linalg.norm(U_[j] - R_[j])) / n0 for j in range(1, 6))
    other = next((i for i in range(len(cases)) if i != ci0), None)
    ctrl = dict(case_swap=abs(e(SC.decode2d(G, W[other, k0]), refs['ST']) - r0['e_ST']) if other is not None else None,
                time_shift=abs(e(np.roll(U, 1, 0), refs['ST']) - r0['e_ST']),
                ST_S_swap=abs(e(U, refs['S']) - r0['e_ST']))
    _, Gs = SC.bank2d(W.shape[-1], shift=1)
    ctrl['coordinate_shift_field_t005'] = float(np.linalg.norm(SC.decode2d(Gs, W[ci0, k0])[1] - U[1])) / n0
    ctrl['all_break'] = bool(other is not None and all(v is not None and v > 1e-6 for v in ctrl.values()))
    ok = (gate['compared'] == gate['expected'] and gate['failures'] == 0 and ctrl['all_break'] and gate['g1a_all_passed']
          and gate['rows_without_archive'] == 0 and gate['archive_without_rows'] == 0 and gate['inventory_mismatch'] == 0)
    gate['status'] = 'pass' if ok else 'fail'
    rep = dict(run=str(run), result_sha256=SC.sha_file(run / 'result.json'), smoke=bool(cfg.get('smoke')),
               attempt=cfg.get('attempt'), gate=gate, controls=ctrl)
    Path(a.out).write_text(json.dumps(rep, indent=1) + '\n')
    print(a.out, gate, ctrl)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
