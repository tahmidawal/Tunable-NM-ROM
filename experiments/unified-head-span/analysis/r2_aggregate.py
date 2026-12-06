"""Collect every round-2 table from the run JSONs into analysis/r2_aggregates.json (no hand-typed numbers)."""
import glob, json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
R = HERE / 'runs'
med = lambda x: float(np.median(x))


def load(pat):
    return [c for f in sorted(glob.glob(str(R / pat / 'output/summary.json'))) for c in json.load(open(f))['cases']]


def ratios(cases, tag, base, err='evolved_max_error', tkey=None, getrun=lambda c, t: c['runs'][t]):
    e = np.array([getrun(c, tag)[err] for c in cases]); eb = np.array([getrun(c, base)[err] for c in cases])
    out = dict(cases=len(cases), median_error=med(e), worst_error=float(e.max()), median_ratio=med(e / eb), worst_ratio=float(e.max() / eb.max()))
    if tkey:
        t = np.array([getrun(c, tag)[tkey] for c in cases]); tb = np.array([getrun(c, base)[tkey] for c in cases])
        out['time_ratio'] = med(t / tb)
    return out


A = {}
# S1: test-count sweep (8 dev cases)
s1 = load('span-tests-a') + []
full = {f"{c['seed']}/{c['index']}": c for c in load('span-tests-full')}
d = json.load(open(R / 'span-tests-a/output/summary.json'))
rows = []
for m in d['config']['Ms'] + [159012]:
    src = s1 if m != 159012 else list(full.values())
    sp = np.array([c['by_M'][str(m)]['span']['evolved_max'] for c in src]); hd = np.array([c['by_M'][str(m)]['head']['evolved_max'] for c in src])
    h584 = np.array([c['by_M']['584']['head']['evolved_max'] for c in s1]) if m != 159012 else \
        np.array([{f"{x['seed']}/{x['index']}": x for x in s1}[k]['by_M']['584']['head']['evolved_max'] for k in full])
    vis = [c['by_M'][str(m)]['visibility_ratio'] for c in src]
    en = d['energy_captured'].get(str(m))
    rows.append(dict(M=m, cases=len(src), visibility_median=med(vis), energy_min=float(min(en)) if en else None,
                     energy_median=med(en) if en else None, span_over_head584_min=float((sp / h584).min()),
                     span_over_head584_max=float((sp / h584).max()), span_over_head584_median=med(sp / h584)))
A['s1_test_sweep'] = rows
# 32-case NS dev, preconditioned rule span (round 2a)
c2 = load('r2-ns-dev-*')
A['ns_dev_rule'] = {t: ratios(c2, t, 'head_584', tkey='seconds', getrun=lambda c, t: dict(c['runs'][t], seconds=c['fast'][t]['seconds']))
                    for t in ('span_584', 'span_rule', 'span_rule_compressed', 'head_rule_compressed')}
A['ns_dev_rule_controls'] = dict(compressed_vs_raw_max=max(c['identity_compressed_vs_raw'] for c in c2),
                                 compiled_vs_host_max=max(c['fast'][t]['host_gap'] for c in c2 for t in c['fast']),
                                 M_rule=json.load(open(R / 'r2-ns-dev-0/output/summary.json'))['M_rule'],
                                 compress_seconds_median=med([c['compress_seconds'] for c in c2]))
# width sweep
cw = load('r2b-ns-width-*')
A['ns_width'] = {str(w): dict(ratios(cw, f'span_R{w}', 'head_584', tkey='fast_seconds'), rows=cw[0]['runs'][f'span_R{w}']['rows'],
                              M_rule=cw[0]['runs'][f'span_R{w}']['M_rule']) for w in (16, 24, 32, 40, 48, 56, 64)}
# r2c compression variants and weighting
for name, pat in (('ns_dev_compression', 'r2c-ns-dev-*'), ('ns_dev_weight_large', 'r2w-ns-dev-*'), ('ns_dev_weight_small', 'r2n-ns-dev-*')):
    cs = load(pat)
    A[name] = {t: dict(ratios(cs, t, 'head_584', tkey='fast_seconds'), rows=cs[0]['runs'][t]['rows'],
                       gates=int(sum(c['runs'][t]['stationary'] and c['runs'][t]['loose_stationary'] and c['runs'][t]['tight_loose_pass']
                                     and c['runs'][t].get('jacobian_action', 0) <= 1e-6 and c['runs'][t]['fast_stationary'] for c in cs)))
               for t in cs[0]['runs'] if t != 'head_584'}
# time-step diagnostic (4 worst dev cases); identify dt from config
A['dt_diag'] = {}
for f in sorted(glob.glob(str(R / 'diag-dt*/output/summary.json'))):
    dd = json.load(open(f)); dt = dd['config']['dt']
    A['dt_diag'][str(dt)] = [dict(case=f"{c['seed']}/{c['index']}", span_rule=c['by_M']['35432']['span']['evolved_max'],
                                  head584=c['by_M']['584']['head']['evolved_max'], head_rule=c['by_M']['35432']['head']['evolved_max'],
                                  floor=max(c['projection_floor'][1:])) for c in dd['cases']]
# Burgers development (amendment 4)
bd = [json.load(open(f))['cases'][0] for f in sorted(glob.glob(str(R / 'r2d-burgers-dev-c*/output/summary.json')))]
gb = lambda c, t: {r['tag']: r for r in c['runs']}[t]
A['burgers_dev'] = {t: dict(ratios(bd, t, 'span', err='max_error', tkey='solve_seconds_warm', getrun=gb),
                            gates=int(sum(gb(c, t)['all_steps_stationary'] and gb(c, t)['tighter_all_steps_stationary'] and gb(c, t)['tight_tighter_pass']
                                          and gb(c, t)['jacobian_action_pass'] for c in bd)), rows=gb(bd[0], t)['rows'])
                    for t in ('head', 'span_common', 'span_rule', 'head_rule')}
A['burgers_m_rule'] = json.load(open(HERE / 'analysis/burgers_m_rule.json'))
# option 2
co = load('opt2-dev-*')
A['option2'] = {t: dict(ratios(co, t, 'head_584', tkey='seconds'), stationary=int(sum(c['runs'][t]['stationary'] for c in co)))
                for t in ('span', 'span_noframe', 'span_dt005')}
# held-out
A['heldout'] = json.load(open(HERE / 'analysis/r2_verdict.json'))
nh = load('r2h-ns-*'); bh = [json.load(open(f))['cases'][0] for f in sorted(glob.glob(str(R / 'r2h-burgers-*/output/summary.json')))]
A['heldout_tables'] = dict(
    ns={t: ratios(nh, t, 'head_584', tkey='fast_seconds') for t in ('span_trunc1e-06',)},
    ns_head_median_error=med([c['runs']['head_584']['evolved_max_error'] for c in nh]),
    burgers={t: ratios(bh, t, 'span', err='max_error', tkey='solve_seconds_warm', getrun=gb) for t in ('head', 'span_common', 'span_rule', 'head_rule')},
    burgers_span_median_error=med([gb(c, 'span')['max_error'] for c in bh]))
# ledger
seen, tot = set(), 0
for f in sorted(glob.glob(str(R / '**/sacct.txt'), recursive=True)) + [str(R / 'attempt1-sacct.txt')]:
    for line in Path(f).read_text().splitlines():
        p = line.split('|')
        if p[0].isdigit() and p[0] not in seen:
            seen.add(p[0]); g = re.search(r'gres/gpu[^=,|]*=(\d+)', line)
            tot += (int(p[4]) if len(p) > 4 and p[4].isdigit() else 0) * (int(g.group(1)) if g else 0)
A['ledger'] = dict(jobs=len(seen), gpu_hours=tot / 3600)
(HERE / 'analysis/r2_aggregates.json').write_text(json.dumps(A, indent=1, default=float) + '\n')
print(json.dumps({k: A[k] for k in ('heldout', 'ledger')}, indent=1))
