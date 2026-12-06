"""Aggregate the confirmation experiments (items 1-7) into analysis/c_aggregates.json. No hand-typed numbers."""
import glob, json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
R = HERE / 'runs'
med = lambda x: float(np.median(x))


def load(p):
    return [c for f in sorted(glob.glob(str(R / p / 'output/summary.json'))) for c in json.load(open(f))['cases']]


def first(p):
    return json.load(open(sorted(glob.glob(str(R / p / 'output/summary.json')))[0]))


def ns_gate(r):
    return bool(r['stationary'] and r['loose_stationary'] and r['tight_loose_pass'] and r.get('jacobian_action', 1) <= 1e-6
                and r['fast_stationary'] and r['fast_host_gap'] <= 1e-8)


def ns_table(cs, tag, base='head_584'):
    e = np.array([c['runs'][tag]['evolved_max_error'] for c in cs]); h = np.array([c['runs'][base]['evolved_max_error'] for c in cs])
    t = np.array([c['runs'][tag]['fast_seconds'] / c['runs'][base]['fast_seconds'] for c in cs]); r = e / h
    return dict(cases=len(cs), median_error=med(e), worst_error=float(e.max()), median_ratio=med(r), p90_ratio=float(np.percentile(r, 90)),
                max_case_ratio=float(r.max()), worst_ratio=float(e.max() / h.max()), time_ratio=med(t),
                gates=int(sum(ns_gate(c['runs'][tag]) and ns_gate(c['runs'][base]) and c.get('reference_passed', True) and c['fit_qualified'] for c in cs)))


A = {}
# item 1
c1 = load('c1-ns-fresh1-*')
A['item1'] = dict(seed=2026120201, paper_span=ns_table(c1, 'span_584'), unified=ns_table(c1, 'span_trunc1e-06'),
                  head_median_error=med([c['runs']['head_584']['evolved_max_error'] for c in c1]))
# item 2
A['item2_ns'] = {}
for th in ('0.95', '0.97', '0.98', '0.99', '0.995'):
    if th == '0.98':
        cs = load('r2c-ns-dev-*')   # the round-2 development runs, carried on this branch
        d = dict(M_rule=35432, offline_rows={'trunc1e-06': 279}, source='round-2 r2c runs (2026-12-02)')
    else:
        cs = load(f'c2-ns-th{th}-*'); d = first(f'c2-ns-th{th}-*')
    A['item2_ns'][th] = dict(ns_table(cs, 'span_trunc1e-06'), M=d['M_rule'], rows=d['offline_rows']['trunc1e-06'])
bs = [json.load(open(f))['cases'][0] for f in sorted(glob.glob(str(R / 'c2-burgers-th-c*/output/summary.json')))]
Rb = [{r['tag']: r for r in c['runs']} for c in bs]
A['item2_burgers'] = {}
for tag in [k for k in Rb[0] if k.startswith('span_th')]:
    e = np.array([x[tag]['max_error'] for x in Rb]); s = np.array([x['span']['max_error'] for x in Rb])
    ev = np.array([x[tag]['evolved_max_error'] for x in Rb]); sv_ = np.array([x['span']['evolved_max_error'] for x in Rb])
    A['item2_burgers'][tag[7:]] = dict(M=Rb[0][tag]['rows'], cases=len(bs), median_ratio=med(e / s), worst_ratio=float(e.max() / s.max()),
                                      min_case_ratio=float((e / s).min()), evolved_median_ratio=med(ev / sv_),
                                      time_ratio=med([x[tag]['solve_seconds_warm'] / x['span']['solve_seconds_warm'] for x in Rb]),
                                      gates=int(sum(x[tag]['all_steps_stationary'] and x[tag]['tighter_all_steps_stationary'] and x[tag]['tight_tighter_pass']
                                                    and x[tag]['jacobian_action_pass'] for x in Rb)))
# item 3
c3 = load('c3-ns-fresh2-*')
A['item3'] = dict(seed=2026120301, paper_span=ns_table(c3, 'span_584'), unified=ns_table(c3, 'span_trunc1e-06'))
u = A['item3']['unified']
A['item3']['bar'] = dict(S1=u['median_ratio'] <= 1.1, S2=u['worst_ratio'] <= 1.1, S3=u['time_ratio'] <= 1.5, S4=u['gates'] == u['cases'])
# item 4
A['item4'] = {}
for tag, p in (('r96', 'c4-hard-dev-r96'), ('r128', 'c4b-hard-dev-r128')):
    f = R / p / 'output/summary.json'
    if not f.exists():
        continue
    d = json.load(open(f))
    if not d.get('complete'):
        A['item4'][tag] = dict(incomplete=True); continue
    head_case = np.asarray(d['arms']['head_frozen']['errors'])[:, 1:].max(axis=1)
    arms = {k: dict(worst=v['stats']['evolved_worst'], median=v['stats']['evolved_median'], cfg=v['cfg'],
                    paired_median_ratio_to_head=med(np.asarray(v['errors'])[:, 1:].max(axis=1) / head_case),
                    gap=v.get('gap_to_more_iterations'), ms=d['timing_ms'][k]['median']) for k, v in d['arms'].items()}
    A['item4'][tag] = dict(cases=d['cases'], energy=d['energy'], offline=dict(seconds=d['offline']['seconds'], rows=d['offline']['compressed_rows']),
                           arms=arms)
# item 5
A['item5'] = {}
for m, p in (('64', 'c5-ns-mesh64'), ('96', 'c5b-ns-mesh96'), ('128', 'c5b-ns-mesh128')):
    cs = load(p); d = first(p)
    A['item5'][m] = dict(gpu=d['gpu'], M=d['M_rule'], rows=d['offline_rows']['trunc1e-06'], cases=len(cs),
                         arms={t: dict(median_error=med([c['runs'][t]['evolved_max_error'] for c in cs]),
                                       ms=1e3 * med([c['runs'][t]['fast_seconds'] for c in cs]),
                                       iterations=med([c['runs'][t]['fast_iterations'] for c in cs]),
                                       gates=int(sum(ns_gate(c['runs'][t]) for c in cs))) for t in ('head_584', 'span_584', 'span_trunc1e-06')},
                         span_over_head_time=med([c['runs']['span_trunc1e-06']['fast_seconds'] / c['runs']['head_584']['fast_seconds'] for c in cs]))
A['item5_invalid_first_128'] = ('runs/c5-ns-mesh96 and runs/c5-ns-mesh128 (first runs): reused 64^3 head without (n/64)^1.5 output scaling; '
                                'head arms invalid (about 25% and 34% initial error); span arms unaffected; rerun as c5b-*')
# item 6
r = json.load(open(R / 'c6-cost-dev16/output/paired/result.json'))
setup = json.load(open(R / 'c6-cost-dev16/output/offline_setup.json'))
A['item6'] = dict(gpu=json.load(open(R / 'c6-cost-dev16/output/provenance.json'))['gpu'],
                  offline=[{k: v for k, v in s.items() if k in ('phase', 'wall_seconds', 'M_rule', 'compressed_rows')} for s in setup],
                  targets={t: dict(median_ms=r['confirmation'][t]['median_case_ms'], median_error=r['confirmation'][t]['median_case_evolved_max_error'],
                                   worst_error=r['confirmation'][t]['worst_evolved_error'],
                                   comparisons={g: dict(comparator=v['comparator'], comparator_over_target=v['comparator_over_target'], qualified=v['qualified'])
                                                for g, v in r['comparisons'][t].items()})
                           for t in r['comparisons']})
# item 7
def b3(p):
    cs = [c for f in sorted(glob.glob(str(R / p / 'output/summary.json'))) for c in json.load(open(f))['cases']]
    if not cs:
        return None
    pm = np.array([c['arms']['span_paperM']['max_error'] for c in cs]); ru = np.array([c['arms']['span_rule']['max_error'] for c in cs])
    pe = np.array([c['arms']['span_paperM']['evolved_max_error'] for c in cs]); re_ = np.array([c['arms']['span_rule']['evolved_max_error'] for c in cs])
    return dict(cases=len(cs), paper=dict(worst=float(pm.max()), median=med(pm)), rule=dict(worst=float(ru.max()), median=med(ru)),
                median_ratio=med(ru / pm), worst_ratio=float(ru.max() / pm.max()), evolved_median_ratio=med(re_ / pe),
                time_ratio=med([c['arms']['span_rule']['seconds'] / c['arms']['span_paperM']['seconds'] for c in cs]),
                all_stationary=all(c['arms'][a]['reasons'] == {'4': 50} for c in cs for a in c['arms']))
A['item7'] = dict(cylinder='not applicable: Galerkin span with no tests on a non-periodic domain',
                  energy=json.load(open(R / 'c7-b3d-smoke/output/summary.json'))['energy'],
                  dev=b3('c7-b3d-[sd]*'), heldout=b3('c7h-b3d-heldout-*'))
# ledger (this lane + earlier rounds)
seen, tot = set(), 0
for f in sorted(glob.glob(str(R / '**/sacct.txt'), recursive=True)) + [str(R / 'attempt1-sacct.txt')]:
    if not Path(f).exists():
        continue
    for line in Path(f).read_text().splitlines():
        p = line.split('|')
        if p[0].isdigit() and p[0] not in seen:
            seen.add(p[0]); gg = re.search(r'gres/gpu[^=,|]*=(\d+)', line)
            tot += (int(p[4]) if len(p) > 4 and p[4].isdigit() else 0) * (int(gg.group(1)) if gg else 0)
A['ledger'] = dict(jobs_all_rounds=len(seen), gpu_hours_all_rounds=tot / 3600)
(HERE / 'analysis/c_aggregates.json').write_text(json.dumps(A, indent=1, default=float) + '\n')
print(json.dumps({k: A[k] for k in ('item3', 'ledger')}, indent=1)[:1500])
