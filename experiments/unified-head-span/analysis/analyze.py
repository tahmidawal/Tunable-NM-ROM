"""Aggregate every run JSON of the lane into analysis/aggregates.json (no hand-typed numbers).

Rules (after the 2026-12-01 Codex code review):
* every unified arm is paired with the head/span arms **of its own job** (same GPU, same
  process), for errors and for time; the baseline table uses the family-A job of each case;
* S4 = the arm's own gates (stationary at both tolerances, refinement gap, FD Jacobian action,
  repeat identity) AND the comparator's gates AND the case's reference/initial-fit gates;
* a cohort counts only if every registered case is present in a complete job;
* controls (limit identities present and within bound; reproduction of published numbers) are
  reported and are a precondition for any verdict.
"""
from __future__ import annotations
import glob, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
RUNS = HERE / 'runs'
CRIT = json.loads((HERE / 'configs/criteria.json').read_text())
HEADMECH = Path('/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-jcp-head-mechanism/experiments/jcp-head-mechanism/runs/p03b/output/summary.json')
F01 = Path('/home/tahmid/Dev/Tunable-NM-ROM-Claude/reports/2026-11-23-jcp-ns-initializer-assets/measured-values.json')
EXPECTED = {'ns_dev': 32, 'ns_heldout': 32, 'burgers_dev': 6, 'burgers_heldout': 8}
BASE = ('head', 'span', 'span_common')


def load(pattern):
    out = []
    for f in sorted(glob.glob(str(RUNS / pattern / 'output/summary.json'))):
        d = json.loads(Path(f).read_text())
        d['_run'] = Path(f).parents[1].name
        out.append(d)
    return out


def ledger():
    rows = {}
    files = sorted(glob.glob(str(RUNS / '**/sacct.txt'), recursive=True)) + [str(RUNS / 'attempt1-sacct.txt')]
    for f in files:
        if not Path(f).exists():
            continue
        for line in Path(f).read_text().splitlines():
            p = line.split('|')
            if not p[0].isdigit() or p[0] in rows:
                continue
            gpus = int(m.group(1)) if (m := re.search(r'gres/gpu[^=,|]*=(\d+)', line)) else 0
            sec = next((int(x) for x in p[3:5] if x.isdigit()), 0)
            if len(p) >= 6 and p[4].isdigit():
                sec = int(p[4])
            rows[p[0]] = dict(job=p[0], name=p[1], state=p[2], seconds=sec, gpus=gpus, gpu_seconds=sec * gpus)
    total = sum(r['gpu_seconds'] for r in rows.values())
    return dict(jobs=list(rows.values()), allocated_gpu_seconds=total, allocated_gpu_hours=total / 3600,
                ceiling_gpu_hours=CRIT['budget_gpu_hours'])


def err_key(problem):
    return 'evolved_max_error' if problem == 'ns' else 'max_error'


def arm_gates(problem, r):
    second = r.get('loose_all_steps_stationary' if problem == 'ns' else 'tighter_all_steps_stationary')
    refine = r['tight_loose_pass'] if problem == 'ns' else r['tight_tighter_pass']
    return dict(stationary=bool(r['all_steps_stationary']), second_tolerance_stationary=second,
                refinement=bool(refine), jacobian=bool(r['jacobian_action_pass'] and r['jacobian_action']),
                repeat=bool(r['repeat_identical']))


def gates_ok(g, strict):
    # `second_tolerance_stationary` is None for runs made before the review fix (not recorded)
    vals = [v for k, v in g.items() if not (k == 'second_tolerance_stationary' and v is None and not strict)]
    return all(bool(v) for v in vals)


def case_ok(problem, c):
    if problem == 'ns':
        return bool(c['initial_qualified'] and c['reference'].get('passed', False))
    h = c['head_fit']  # AMENDMENT-3 floor rule (recomputed: dev jobs predate it)
    cs = np.asarray(h['costs']); spread = float(np.max(np.abs(cs - cs.min())) / max(cs.min(), 1e-300))
    floor = h['reason'] == 1 or (h['reason'] == 2 and h['stationarity'] <= 1e-8 and spread <= 1e-12)
    return bool(c['reference_ok'] and floor and h['tolerance_gap'] <= 1e-6)


def collect(problem, pattern):
    """records[case][run][tag] = run record; cases[case] = case record of the first job."""
    rec, cases, ident, complete = {}, {}, {}, {}
    for d in load(pattern):
        complete[d['_run']] = bool(d.get('complete'))
        for c in d['cases']:
            key = f"{c['seed']}/{c['index']}" if problem == 'ns' else str(c['index'])
            cases.setdefault(key, c)
            rec.setdefault(key, {})[d['_run']] = {r['tag']: r for r in c['runs']}
            for k, v in c.get('identities', {}).items():
                ident.setdefault(key, {})[f"{d['_run']}:{k}"] = v
    return rec, cases, ident, complete


def summarize(problem, rec, cases, complete, strict):
    ek = err_key(problem)
    keys = sorted(rec)
    # baseline table: base arms from the family-A job (first job alphabetically containing '-A-' / '-A')
    def base_run(k):
        runs = sorted(rec[k])
        a = [r for r in runs if re.search(r'-A(-|$)', r)]
        return (a or runs)[0]
    better = None
    med = {t: float(np.median([rec[k][base_run(k)][t][ek] for k in keys])) for t in BASE}
    better = min(('head', 'span'), key=lambda t: med[t])
    rows = {}
    tags = sorted({(run, t) for k in keys for run in rec[k] for t in rec[k][run]})
    by_tag = {}
    for run, t in tags:
        by_tag.setdefault(t, set()).add(run)
    for t in sorted(by_tag):
        e, eb, eh, es, tt, tb, it, g_ok, cov = [], [], [], [], [], [], [], [], 0
        fails = {}
        for k in keys:
            if t in BASE:
                runs = [base_run(k)]
            else:
                runs = [r for r in rec[k] if t in rec[k][r]]
            if not runs:
                continue
            run = runs[0]; R = rec[k][run]
            cov += 1
            a, b = R[t], R[better]
            e.append(a[ek]); eb.append(b[ek]); eh.append(R['head'][ek]); es.append(R['span'][ek])
            tt.append(a['solve_seconds_warm']); tb.append(b['solve_seconds_warm']); it.append(a['lm_iterations'])
            g_ok.append(gates_ok(arm_gates(problem, a), strict) and gates_ok(arm_gates(problem, b), strict)
                        and case_ok(problem, cases[k]))
            for gk, gv in arm_gates(problem, a).items():
                if gv is False:
                    fails[gk] = fails.get(gk, 0) + 1
            if not case_ok(problem, cases[k]):
                fails['case_reference_or_initial_fit'] = fails.get('case_reference_or_initial_fit', 0) + 1
            if not gates_ok(arm_gates(problem, b), strict):
                fails['comparator'] = fails.get('comparator', 0) + 1
        if cov != len(keys):
            continue
        e, eb, eh, es, tt, tb = map(np.asarray, (e, eb, eh, es, tt, tb))
        arm = next(rec[k][r][t]['arm'] for k in keys for r in rec[k] if t in rec[k][r])
        row = dict(arm=arm, cases=len(keys), median_error=float(np.median(e)), worst_error=float(e.max()),
                   median_ratio_to_better=float(np.median(e / eb)), worst_ratio_to_better=float(e.max() / eb.max()),
                   median_ratio_to_head=float(np.median(e / eh)), median_ratio_to_span=float(np.median(e / es)),
                   wins_vs_head=int(np.sum(e < eh * (1 - 1e-6))), wins_vs_span=int(np.sum(e < es * (1 - 1e-6))),
                   median_time_ratio_to_better=float(np.median(tt / tb)), median_warm_seconds=float(np.median(tt)),
                   median_lm_iterations=float(np.median(it)), gates_pass=int(sum(g_ok)), gate_failures=fails)
        row['meets_S1_S4'] = bool(row['median_ratio_to_better'] <= CRIT['success_bar']['S1_median_paired_error_ratio_max']
                                  and row['worst_ratio_to_better'] <= CRIT['success_bar']['S2_worst_case_error_ratio_max']
                                  and row['median_time_ratio_to_better'] <= CRIT['success_bar']['S3_median_paired_warm_time_ratio_max']
                                  and row['gates_pass'] == len(keys))
        rows[t] = row
    return dict(better_variant=better, cases=keys, rows=rows, all_jobs_complete=all(complete.values()),
                strict_second_tolerance_gate=strict)


def per_case(problem, rec, tags):
    ek = err_key(problem)
    out = {}
    for k in sorted(rec):
        out[k] = {}
        for run in sorted(rec[k]):
            for t in tags:
                if t in rec[k][run] and t not in out[k]:
                    out[k][t] = rec[k][run][t][ek]
    return out


def identity_check(ident, rec, problem):
    ek = err_key(problem)
    worst, fails = {}, []
    for k, d in ident.items():
        for name, gap in d.items():
            run, pair = name.split(':', 1)
            x = pair.split('|')[0]
            if gap is None:
                fails.append(dict(case=k, pair=name, gap=None, reason='missing')); continue
            scale = rec[k][run][x][ek] if x in rec[k][run] else 0.
            bound = max(CRIT['controls']['limit_field_gap_absolute_relative_to_u0'],
                        CRIT['controls']['limit_field_gap_fraction_of_case_error'] * scale)
            worst[pair] = max(worst.get(pair, 0.), gap)
            if gap > bound:
                fails.append(dict(case=k, pair=name, gap=gap, bound=bound))
    return dict(worst_gap=worst, failures=fails, checked=sum(len(d) for d in ident.values()),
                passed=bool(ident) and not fails)


def ns_reproduction(rec, cases):
    if not HEADMECH.exists():
        return dict(passed=False, reason='published source missing')
    p = json.loads(HEADMECH.read_text())
    pub = {}
    for c in p['cases']:
        for r in c['runs']:
            if r['rows'] == 584 and r['dt'] == 0.01 and r['gtol'] == 1e-9:
                pub.setdefault(c['index'], {})[r['arm']] = r['evolved_worst']
    rows = []
    for i, v in sorted(pub.items()):
        k = f'202609202/{i}'
        if k not in rec:
            continue
        R = next(iter(rec[k][r] for r in sorted(rec[k])))
        rows.append(dict(case=k, published_head=v['head_common'], published_span=v['span_common'],
                         head=R['head']['evolved_max_error'], span_common=R['span_common']['evolved_max_error']))
    if len(rows) != 16:
        return dict(passed=False, reason=f'{len(rows)} of 16 published cases present')
    pr = float(np.median([r['published_span'] / r['published_head'] for r in rows]))
    mr = float(np.median([r['span_common'] / r['head'] for r in rows]))
    rel = float(max(max(abs(r['head'] / r['published_head'] - 1), abs(r['span_common'] / r['published_span'] - 1)) for r in rows))
    tol = CRIT['controls']['published_reproduction_relative']
    return dict(rows=rows, published_median_ratio=pr, lane_median_ratio=mr, worst_case_relative_difference=rel,
                passed=bool(abs(mr / pr - 1) <= tol and rel <= tol))


def ns_heldout_reproduction(rec):
    pub = CRIT['controls']['published']['ns_heldout_seed2026112301_median_span_head_ratio']
    rows = [next(iter(rec[k][r] for r in sorted(rec[k]))) for k in rec]
    mr = float(np.median([R['span_common']['evolved_max_error'] / R['head']['evolved_max_error'] for R in rows]))
    return dict(published_median_ratio=pub, lane_median_ratio=mr,
                passed=bool(abs(mr / pub - 1) <= CRIT['controls']['published_reproduction_relative']))


def burgers_reproduction(rec):
    pub = CRIT['controls']['published']['burgers_dev6_span_r512_m8192_worst_error']
    worst = max(next(iter(rec[k][r] for r in sorted(rec[k])))['span']['tighter_max_error'] for k in rec)
    return dict(published_worst=pub, lane_worst_tighter=float(worst),
                passed=bool(abs(worst / pub - 1) <= CRIT['controls']['published_reproduction_relative']))


def main():
    out = {'ledger': ledger()}
    for problem in ('ns', 'burgers'):
        for cohort in ('dev', 'heldout'):
            name = f'{problem}_{cohort}'
            rec, cases, ident, complete = collect(problem, f'{problem}-{cohort}-*')
            if not rec:
                continue
            strict = cohort == 'heldout'
            s = summarize(problem, rec, cases, complete, strict)
            s['expected_cases'] = EXPECTED[name]
            s['cohort_complete'] = len(rec) == EXPECTED[name] and s['all_jobs_complete']
            s['identities'] = identity_check(ident, rec, problem)
            s['per_case'] = per_case(problem, rec, list(s['rows']))
            s['case_info'] = {k: {x: c.get(x) for x in ('sigma_hat', 'head_initial_error', 'span_native_initial_error',
                                                       'span_initial_error', 'initial_qualified', 'head_fit', 'reference_ok')}
                              | {'visibility_ratio': float(min(c['initial_span_singular_values']) / max(c['initial_span_singular_values']))}
                              for k, c in cases.items()}
            s['case_gates'] = {k: case_ok(problem, c) for k, c in cases.items()}
            if name == 'ns_dev':
                s['published_reproduction'] = ns_reproduction(rec, cases)
            elif name == 'ns_heldout':
                s['published_reproduction'] = ns_heldout_reproduction(rec)
            elif name == 'burgers_dev':
                s['published_reproduction'] = burgers_reproduction(rec)
            s['controls_passed'] = bool(s['identities']['passed'] and s.get('published_reproduction', {'passed': True})['passed'])
            out[name] = s
    (HERE / 'analysis/aggregates.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    for key, s in out.items():
        if key == 'ledger':
            print('GPU-hours', round(s['allocated_gpu_hours'], 3), 'jobs', len(s['jobs']))
            continue
        print(f"== {key}: better={s['better_variant']} cases={len(s['cases'])}/{s['expected_cases']} complete={s['cohort_complete']} "
              f"identities={s['identities']['passed']} ({s['identities']['checked']}) reproduction={s.get('published_reproduction', {}).get('passed')}")
        for t, r in sorted(s['rows'].items(), key=lambda x: (x[1]['arm']['method'], x[1]['arm'].get('init', ''), x[1]['arm'].get('knob', 0))):
            print(f"  {t:16s} med={r['median_error']:.3e} worst={r['worst_error']:.3e} r_med={r['median_ratio_to_better']:.3f} "
                  f"r_worst={r['worst_ratio_to_better']:.3f} t={r['median_time_ratio_to_better']:.2f} it={r['median_lm_iterations']:.0f} "
                  f"gates={r['gates_pass']}/{r['cases']} S={r['meets_S1_S4']}")


if __name__ == '__main__':
    main()
