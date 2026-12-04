"""Round-2 held-out verdict (committed before the held-out runs). Reads runs/r2h-*/output/summary.json."""
import glob, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
C = json.loads((HERE / 'configs/criteria.json').read_text())['success_bar']
out = {}
# Strict after Codex review r2 (2026-12-02): cohort identity, completeness, compiled==host equivalence, no defaults.
nsf = [json.load(open(f)) for f in sorted(glob.glob(str(HERE / 'runs/r2h-ns-*/output/summary.json')))]
ns = [c for d in nsf for c in d['cases']]
ns_ids = sorted((c['seed'], c['index']) for c in ns)
ns_cohort_ok = all(d.get('complete') for d in nsf) and ns_ids == [(2026120201, i) for i in range(32)]
if ns:
    U, B = 'span_trunc1e-06', 'head_584'
    e = np.array([c['runs'][U]['evolved_max_error'] for c in ns]); eb = np.array([c['runs'][B]['evolved_max_error'] for c in ns])
    t = np.array([c['runs'][U]['fast_seconds'] for c in ns]); tb = np.array([c['runs'][B]['fast_seconds'] for c in ns])
    g = lambda r: (r['stationary'] and r['loose_stationary'] and r['tight_loose_pass'] and 'jacobian_action' in r
                   and r['jacobian_action'] <= 1e-6 and r['fast_stationary'] and r['fast_host_gap'] <= 1e-8)
    gates = [g(c['runs'][U]) and g(c['runs'][B]) and c['reference_passed'] and c['fit_qualified'] for c in ns]
    out['ns'] = dict(cases=len(ns), median_ratio=float(np.median(e / eb)), worst_ratio=float(e.max() / eb.max()),
                     time_ratio=float(np.median(t / tb)), gates=int(sum(gates)), unified_median=float(np.median(e)), head_median=float(np.median(eb)),
                     cohort_ok=bool(ns_cohort_ok), max_compiled_host_gap=float(max(c['runs'][x]['fast_host_gap'] for c in ns for x in (U, B))),
                     comparator='head (fixed in FROZEN-R2.md; not re-selected on this cohort)')
buf = [json.load(open(f)) for f in sorted(glob.glob(str(HERE / 'runs/r2h-burgers-*/output/summary.json')))]
assert all(len(d['cases']) == 1 for d in buf)
bu = [d['cases'][0] for d in buf]
bu_cohort_ok = all(d.get('complete') and d['config']['fresh_seed'] == 2026120202 for d in buf) and sorted(c['index'] for c in bu) == list(range(8))
if bu:
    R = [{r['tag']: r for r in c['runs']} for c in bu]
    e = np.array([x['span_rule']['max_error'] for x in R]); eb = np.array([x['span']['max_error'] for x in R])
    t = np.array([x['span_rule']['solve_seconds_warm'] for x in R]); tb = np.array([x['span']['solve_seconds_warm'] for x in R])
    g = lambda r: r['all_steps_stationary'] and r['tighter_all_steps_stationary'] and r['tight_tighter_pass'] and r['jacobian_action_pass'] and r['repeat_identical']
    fit = lambda c: c['reference_ok']   # the span arms start from their own projection: no head fit enters S4
    gates = [g(x['span_rule']) and g(x['span']) and fit(c) for x, c in zip(R, bu)]
    out['burgers'] = dict(cases=len(bu), median_ratio=float(np.median(e / eb)), worst_ratio=float(e.max() / eb.max()),
                          time_ratio=float(np.median(t / tb)), gates=int(sum(gates)), head_median_ratio=float(np.median([x['head']['max_error'] for x in R] / eb)),
                          cohort_ok=bool(bu_cohort_ok), comparator='span at 8192 tests (fixed in FROZEN-R2.md; head measured too)')
for p, v in out.items():
    v['S1'] = v['median_ratio'] <= C['S1_median_paired_error_ratio_max']; v['S2'] = v['worst_ratio'] <= C['S2_worst_case_error_ratio_max']
    v['S3'] = v['time_ratio'] <= C['S3_median_paired_warm_time_ratio_max']; v['S4'] = v['gates'] == v['cases']
    v['pass'] = all(v[s] for s in ('S1', 'S2', 'S3', 'S4')) and v['cohort_ok']
out['success'] = bool(len(out) == 2 and all(out[p]['pass'] for p in ('ns', 'burgers')) and out['ns']['cases'] == 32 and out['burgers']['cases'] == 8)
(HERE / 'analysis/r2_verdict.json').write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out, indent=1))
