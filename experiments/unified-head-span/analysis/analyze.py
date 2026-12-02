"""Aggregate every run JSON of the lane into analysis/aggregates.json (no hand-typed numbers).

Per problem and cohort: baseline table (head, span, span common start), every unified arm
against the knob (median and worst error, paired ratios to the better variant, warm solve time
ratio, LM iterations, numerical gates), in-job identity controls, reproduction of the published
numbers, and the GPU-second ledger.
"""
from __future__ import annotations
import glob, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
RUNS = HERE / 'runs'
CRIT = json.loads((HERE / 'configs/criteria.json').read_text())
HEADMECH = Path('/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-jcp-head-mechanism/experiments/jcp-head-mechanism/runs/p03b/output/summary.json')


def load(pattern):
    out = []
    for f in sorted(glob.glob(str(RUNS / pattern / 'output/summary.json'))):
        d = json.loads(Path(f).read_text())
        d['_run'] = Path(f).parents[1].name
        out.append(d)
    return out


def ledger():
    rows, total = [], 0
    for f in sorted(glob.glob(str(RUNS / '**/sacct.txt'), recursive=True)) + [str(RUNS / 'attempt1-sacct.txt')]:
        if not Path(f).exists():
            continue
        for line in Path(f).read_text().splitlines():
            parts = line.split('|')
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            gpus = int(m.group(1)) if (m := re.search(r'gres/gpu[^=]*=(\d+)', line)) else 0
            sec = int(parts[4] if len(parts) >= 6 and parts[4].isdigit() else parts[3]) if any(p.isdigit() for p in parts[3:5]) else 0
            rows.append(dict(job=parts[0], name=parts[1], state=parts[2], seconds=sec, gpus=gpus, gpu_seconds=sec * gpus))
            total += sec * gpus
    seen, uniq = set(), []
    for r in rows:
        if r['job'] not in seen:
            seen.add(r['job']); uniq.append(r)
    total = sum(r['gpu_seconds'] for r in uniq)
    return dict(jobs=uniq, allocated_gpu_seconds=total, allocated_gpu_hours=total / 3600,
                ceiling_gpu_hours=CRIT['budget_gpu_hours'])


def case_key(problem, c):
    return f"{c['seed']}/{c['index']}" if problem == 'ns' else f"{c['index']}"


def collect(problem, pattern):
    """case -> tag -> run record (first occurrence; base arms repeat in every family job)."""
    table, cases, ident, legacy, extra = {}, {}, {}, {}, {}
    for d in load(pattern):
        for c in d['cases']:
            key = case_key(problem, c)
            cases.setdefault(key, c)
            for r in c['runs']:
                tab = table.setdefault(key, {})
                if r['tag'] not in tab:
                    tab[r['tag']] = dict(r, _run=d['_run'], _gpu=d['gpu'])
                else:  # base arms repeated in another job: keep cross-job agreement
                    a = tab[r['tag']]
                    err = 'evolved_max_error' if problem == 'ns' else 'max_error'
                    a.setdefault('_repeats', []).append(abs(a[err] - r[err]) / a[err])
            ident.setdefault(key, {}).update({f"{d['_run']}:{k}": v for k, v in c.get('identities', {}).items()})
            legacy.setdefault(key, {}).update({l.get('arm', l.get('tag')): l for l in c.get('legacy', [])})
    return table, cases, ident, legacy


def gates(problem, r):
    ok = r['all_steps_stationary'] and r['jacobian_action_pass'] and \
        (r['tight_loose_pass'] if problem == 'ns' else r['tight_tighter_pass'])
    return bool(ok)


def summarize(problem, table, cases, ref_tag=None):
    err = 'evolved_max_error' if problem == 'ns' else 'max_error'
    keys = sorted(table)
    tags = sorted({t for k in keys for t in table[k]})
    full = [t for t in tags if all(t in table[k] for k in keys)]
    med = {t: float(np.median([table[k][t][err] for k in keys])) for t in full}
    worst = {t: float(np.max([table[k][t][err] for k in keys])) for t in full}
    better = min(('head', 'span'), key=lambda t: med[t])
    rows = {}
    for t in full:
        e = np.array([table[k][t][err] for k in keys])
        eb = np.array([table[k][better][err] for k in keys])
        tt = np.array([table[k][t]['solve_seconds_warm'] for k in keys])
        tb = np.array([table[k][better]['solve_seconds_warm'] for k in keys])
        eh = np.array([table[k]['head'][err] for k in keys])
        es = np.array([table[k]['span'][err] for k in keys])
        g = [gates(problem, table[k][t]) for k in keys]
        rows[t] = dict(arm=table[keys[0]][t]['arm'], cases=len(keys), median_error=med[t], worst_error=worst[t],
                       median_ratio_to_better=float(np.median(e / eb)), worst_ratio_to_better=float(e.max() / eb.max()),
                       median_ratio_to_head=float(np.median(e / eh)), median_ratio_to_span=float(np.median(e / es)),
                       wins_vs_head=int(np.sum(e < eh)), wins_vs_span=int(np.sum(e < es)),
                       median_time_ratio_to_better=float(np.median(tt / tb)), median_warm_seconds=float(np.median(tt)),
                       median_lm_iterations=float(np.median([table[k][t]['lm_iterations'] for k in keys])),
                       gates_pass=int(sum(g)), unknowns=table[keys[0]][t]['unknowns'])
        r = rows[t]
        r['meets_S1_S4'] = bool(r['median_ratio_to_better'] <= CRIT['success_bar']['S1_median_paired_error_ratio_max']
                                and r['worst_ratio_to_better'] <= CRIT['success_bar']['S2_worst_case_error_ratio_max']
                                and r['median_time_ratio_to_better'] <= CRIT['success_bar']['S3_median_paired_warm_time_ratio_max']
                                and r['gates_pass'] == len(keys))
    return dict(better_variant=better, cases=keys, rows=rows, incomplete_tags=[t for t in tags if t not in full])


def per_case(problem, table, tags):
    err = 'evolved_max_error' if problem == 'ns' else 'max_error'
    return {k: {t: table[k][t][err] for t in tags if t in table[k]} for k in sorted(table)}


def ns_reproduction(table):
    """Published p03b (seed 202609202, M=584, dt=0.01, gtol 1e-9) vs this lane's head/span."""
    if not HEADMECH.exists():
        return None
    p = json.loads(HEADMECH.read_text())
    pub = {}
    for c in p['cases']:
        for r in c['runs']:
            if r['rows'] == 584 and r['dt'] == 0.01 and r['gtol'] == 1e-9:
                pub.setdefault(c['index'], {})[r['arm']] = r['evolved_worst']
    rows = []
    for i, v in sorted(pub.items()):
        k = f'202609202/{i}'
        if k not in table:
            continue
        rows.append(dict(case=k, published_head=v['head_common'], published_span=v['span_common'],
                         head=table[k]['head']['evolved_max_error'], span_common=table[k]['span_common']['evolved_max_error'],
                         span=table[k]['span']['evolved_max_error']))
    if not rows:
        return None
    pr = np.median([r['published_span'] / r['published_head'] for r in rows])
    mr = np.median([r['span_common'] / r['head'] for r in rows])
    rel = max(max(abs(r['head'] / r['published_head'] - 1), abs(r['span_common'] / r['published_span'] - 1)) for r in rows)
    tol = CRIT['controls']['published_reproduction_relative']
    return dict(rows=rows, published_median_ratio=float(pr), lane_median_ratio=float(mr),
                worst_case_relative_difference=float(rel),
                passed=bool(abs(mr / pr - 1) <= tol and rel <= tol))


def identity_check(ident, table, problem):
    """Limit identities: gap <= max(1e-6, 1% of the case error)."""
    err = 'evolved_max_error' if problem == 'ns' else 'max_error'
    worst, fails = {}, []
    for k, d in ident.items():
        for name, gap in d.items():
            pair = name.split(':', 1)[1]
            x = pair.split('|')[0]
            scale = table[k][x][err] if x in table.get(k, {}) else 0
            bound = max(CRIT['controls']['limit_field_gap_absolute_relative_to_u0'],
                        CRIT['controls']['limit_field_gap_fraction_of_case_error'] * scale)
            worst[pair] = max(worst.get(pair, 0), gap)
            if gap > bound:
                fails.append(dict(case=k, pair=name, gap=gap, bound=bound))
    return dict(worst_gap=worst, failures=fails, passed=not fails)


def main():
    out = {'ledger': ledger()}
    for problem, pats in (('ns', {'dev': 'ns-dev-*', 'heldout': 'ns-heldout-*'}),
                          ('burgers', {'dev': 'burgers-dev-*', 'heldout': 'burgers-heldout-*'})):
        for cohort, pat in pats.items():
            table, cases, ident, legacy = collect(problem, pat)
            if not table:
                continue
            s = summarize(problem, table, cases)
            s['identities'] = identity_check(ident, table, problem)
            s['per_case'] = per_case(problem, table, list(s['rows']))
            s['case_info'] = {k: {x: c.get(x) for x in ('sigma_hat', 'head_initial_error', 'span_native_initial_error',
                                                       'span_initial_error', 'initial_qualified', 'reference', 'head_fit',
                                                       'reference_ok')} for k, c in cases.items()}
            if problem == 'ns' and cohort == 'dev':
                s['published_reproduction'] = ns_reproduction(table)
            out[f'{problem}_{cohort}'] = s
    (HERE / 'analysis/aggregates.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    for key, s in out.items():
        if key == 'ledger':
            print('GPU-hours', round(s['allocated_gpu_hours'], 3))
            continue
        print(f"== {key}: better={s['better_variant']} cases={len(s['cases'])} identities_pass={s['identities']['passed']}")
        for t, r in sorted(s['rows'].items(), key=lambda x: (x[1]['arm']['method'], x[1]['arm'].get('init', ''), x[1]['arm'].get('knob', 0))):
            print(f"  {t:18s} med={r['median_error']:.3e} worst={r['worst_error']:.3e} r_med={r['median_ratio_to_better']:.3f} "
                  f"r_worst={r['worst_ratio_to_better']:.3f} t={r['median_time_ratio_to_better']:.2f} it={r['median_lm_iterations']:.0f} "
                  f"gates={r['gates_pass']}/{r['cases']} S={r['meets_S1_S4']}")


if __name__ == '__main__':
    main()
