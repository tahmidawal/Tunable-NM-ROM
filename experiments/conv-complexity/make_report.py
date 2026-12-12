"""Generate REPORT.md of the convergence / complexity study from checks/fits.json only (no number is typed by hand).

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/make_report.py            # write REPORT.md
    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/make_report.py --check    # exit 1 if REPORT.md is stale
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROD = ['c2oR128', 'c2oR256', 'c2oR384', 'c2oR512', 'c3fW256', 'c3fW512', 'c3fW768', 'c3fW1024']


def ok(x):
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def f(x, d=2):
    return f'{x:.{d}f}' if ok(x) else '—'


def pct(x, d=3):
    return f'{100 * x:.{d}g}%' if ok(x) else '—'


def sci(x, d=2):
    return f'{x:.{d}e}' if ok(x) else '—'


def ci(c, d=3):
    return f'[{f(c[0], d)}, {f(c[1], d)}]' if c and ok(c[0]) and ok(c[1]) else '—'


def ms(x):
    return f'{1e3 * x:.3g}' if ok(x) else '—'


def nm(s):
    """Arm / configuration name for a table cell: components separated by ' · ' (no raw pipes)."""
    return str(s).replace('|', ' · ')


def tab(head, rows):
    esc = lambda c: str(c).replace('|', '\\|')
    out = ['| ' + ' | '.join(esc(c) for c in head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    for r in rows:
        assert len(r) == len(head), (head, r)
        out.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    return '\n'.join(out)


def build(F):
    q1, q2, q3, q4, q5, q6, inv = (F[k] for k in ('q1_fom', 'q2_mesh', 'q3_order', 'q4_floor', 'q5_cost', 'q6_quad', 'inventory'))
    acc = F['accepted']
    final = F['final']
    P = '' if final else f' *(provisional: {len(acc)} of 8 production attempts accepted: {", ".join(acc) or "none"})*'
    L = []
    w = L.append
    w('# Convergence orders and cost exponents of the full-order solver and the reduced model (2D and 3D Burgers)')
    w('')
    w('Empirical space and time convergence orders, cost-versus-size exponents, width floors and quadrature convergence of '
      'the full-order finite-difference solvers and of the span model, as asked at the 2026-12-11 meeting. Every number is '
      'generated from `experiments/conv-complexity/checks/fits.json` (branch `exp/2026-12-11-convergence-complexity`). '
      + ('All eight production attempts are accepted (gate passed, all artifacts bound to the same result); the numbers are '
         'final for this design.' if final else
         f'{len(acc)} of the 8 production attempts are accepted so far; every result built on them is marked provisional.'))
    w('')
    w('## The answer in brief')
    w('')
    e0 = q1['2d|E0-ST'], q1['3d|E0-ST']
    cc, ub = q1['2d|CC'], q1['2d|UB']
    w(f'- **Full-order solvers.** The central-difference + Crank–Nicolson reference solver converges at order '
      f'$p={f(e0[0]["median_of_case_medians"], 3)}$ in 2D (95% CI {ci(e0[0]["ci_median"])}, {e0[0]["cases"]} cases) and '
      f'$p={f(e0[1]["median_of_case_medians"], 3)}$ in 3D ({e0[1]["cases"]} cases) under joint space–time refinement '
      f'($\\Delta t\\propto h$). On the 2D grid-refinement ladder, CC ({cc["scheme"]}) gives space order '
      f'{f(cc["space"]["p_h"])} ({cc["space"]["label"]}) and time order {f(cc["time"]["registered"]["q"])} (registered '
      f'rule; {f(cc["time"]["sensitivity"]["q"])} on $\\Delta t\\le0.0125$, post-data sensitivity); UB ({ub["scheme"]}) '
      f'gives {f(ub["space"]["p_h"])} and {f(ub["time"]["registered"]["q"])}, as expected for a first-order scheme. Cost per '
      f'run grows like $n^{{\\alpha}}$ with $\\alpha={f(cc["alpha_per_run"]["median"])}$ (2D CC) and '
      f'$\\alpha={f(q1["3d|CC|0.01"]["alpha_per_run"])}$ (3D), $n$ = number of grid points.')
    m2 = [v for k, v in q2.items() if ok(v.get('p_h'))]
    ev = [v['t_evolve']['alpha'] for k, v in q5.items() if k.startswith('2d|') and isinstance(v, dict) and 't_evolve' in v]
    a3 = [v['alpha'] for k, v in q5.items() if k.startswith('3d|') and isinstance(v, dict) and 'alpha' in v]
    nflat = sum(v['flat'] for v in m2)
    w(f'- **Reduced model against the mesh.** Over the tested meshes the model error is flat in $h$: fitted slopes lie in '
      f'$[{f(min(v["p_h"] for v in m2), 3)}, {f(max(v["p_h"] for v in m2), 3)}]$ and {nflat} of {len(m2)} configurations '
      f'have a 95% CI inside $\\pm0.1$. The solve stage has $\\alpha\\in[{f(min(ev + a3), 3)}, {f(max(ev + a3), 3)}]$ '
      f'(2D evolve stage; 3D mesh-free query), i.e. no measurable growth with $n$ over the tested range; decoding onto a '
      f'mesh grows with $n$.')
    wr2, wr3 = q4['2d|width_rate'], q4['3d|width_rate']
    for dname, wr in (('2D', wr2), ('3D', wr3)):
        s = (f'- **Width floor ({dname}).** The time-converged error floor falls with the bank width $R\'$ at fitted rate '
             f'$R\'^{{{f(wr["rate"])}}}$ over $R\'\\in\\{{{", ".join(str(int(x)) for x in wr["Rp"])}\\}}$ (95% CI {ci(wr["ci"], 2)})')
        if not wr['monotone_decreasing']:
            s += (f'; the floor is not monotone (minimum at $R\'={int(wr["Rp_min"])}$, medians '
                  f'{", ".join(pct(x) for x in wr["median"])})')
            if ok(wr.get('rate_up_to_min')):
                s += f'; up to the minimum the rate is {f(wr["rate_up_to_min"])} (descriptive)'
        w(s + f'. Conditional on each width\'s test count and quadrature rule.')
    if q3:
        gal = {k: v for k, v in q3.items() if '|GAL|' in k and k.endswith('|tight') and 'median_d' in v}
        if gal:
            w('- **Reduced model in time (Galerkin, tight solves; the only form with a formal order).** Self-convergence orders: '
              + '; '.join(f'{nm(k.split("|", 1)[1].rsplit("|", 1)[0])} $q={f(v["q"])}$ (CI {ci(v["ci"], 2)}; pairwise medians '
                          f'{", ".join(f(x) for x in v["pair_order_median"])})' for k, v in sorted(gal.items()))
              + '. The fitted $q$ is the slope of the median distances; the pairwise medians are per-case orders, which are '
                'robust to a few cases that are pre-asymptotic at the coarsest step'
              + ''.join(f' (e.g. {nm(k.split("|", 1)[1].rsplit("|", 1)[0])}: coarsest-pair order {f(math.log2(v["median_d"][0] / v["median_d"][1]))} '
                        f'from the median distances, {f(v["pair_order_median"][0])} as the median of case orders)'
                        for k, v in sorted(gal.items())[:99] if abs(math.log2(v['median_d'][0] / v['median_d'][1]) - v['pair_order_median'][0]) > .1)
              + '.' + P)
        lsp = {k: v for k, v in q3.items() if 'median_d' in v and (('LSPG|' in k and k.endswith('|tight')) or '|fs|' in k)}
        if lsp:
            w('- **Reduced model in time (LSPG with tight solves, and 3D fixed sweeps: empirical orders).** Fitted orders over qualified pairs: '
              + '; '.join(f'{nm(k.split("|", 1)[1].rsplit("|", 1)[0])} {f(v["q"])}' for k, v in sorted(lsp.items()))
              + '. Pairwise orders per step are in Q3; where the second-order LSPG schemes fall toward one at small '
                '$\\Delta t$, this is an observation, not a tested mechanism.' + P)
    w('')
    w('```mermaid')
    w('flowchart LR')
    w('  A["mesh h, step dt"] --> FOM["full-order FD solver"]')
    w('  W["bank width R\', quadrature m"] --> ROM["span model solve"]')
    w('  ROM --> DEC["decode on output mesh"]')
    w('  FOM --> E["error vs E0 reference"]')
    w('  DEC --> E')
    w('  ROM --> SC["self-convergence in dt"]')
    w('  classDef fom fill:#fde2c8,stroke:#b5651d;')
    w('  classDef rom fill:#d4e8fb,stroke:#1f5f99;')
    w('  classDef meas fill:#e3f3d8,stroke:#3a7d22;')
    w('  class FOM fom; class ROM,DEC rom; class E,SC meas;')
    w('```')
    w('')
    # ---------------------------------------------------------------- Q1
    w('## Q1. Full-order solvers: convergence order and cost exponent')
    w('')
    w('Richardson order of the E0 reference solver (central differences, Crank–Nicolson) from three nested levels (2D '
      '$L=2048/4096/8192$, 3D $L=128/256/512$). ST: $\\Delta t\\propto h$ (joint space–time order). S: backward Euler at '
      'fixed $\\Delta t$ (space order).')
    w('')
    rows = []
    for d in ('2d', '3d'):
        for k in ('ST', 'S'):
            v = q1.get(f'{d}|E0-{k}')
            if v:
                rows.append([d.upper(), k, v['cases'], len(v['excluded']), f(v['median_of_case_medians'], 3), ci(v['ci_median']),
                             f'{f(v["range_case_medians"][0])}–{f(v["range_case_medians"][1])}'])
    w(tab(['dim', 'kind', 'cases', 'excluded', 'median $p$', '95% CI', 'range of case medians'], rows))
    w('')
    w('Manufactured-solution gate G2: ' + '; '.join(
        f'{d.upper()} observed order {f(min(v["p_obs"]), 3)}–{f(max(v["p_obs"]), 3)} against true order '
        f'{f(min(v["p_true"]), 3)}–{f(max(v["p_true"]), 3)}, {"pass" if v["passed"] else "FAIL"}' for d, v in sorted(q1['G2'].items())) + '.')
    w('')
    w('2D grid-refinement ladder (jcp-fom2d, 38 cases, the scoring metric). Registered rules first; sensitivity rows were '
      'chosen after the data were seen (A1.5).')
    w('')
    rows = []
    for fam in ('CC', 'UB'):
        v = q1[f'2d|{fam}']
        s, t = v['space'], v['time']
        rows.append([fam, 'space order (registered)', f(s['p_h']), s['label'], f'$\\Delta t={s["dt"]}$, $L$ = {", ".join(map(str, s["fit_L"]))}'])
        rows.append([fam, 'time order (registered)', f(t['registered']['q']), t['registered']['label'],
                     f'$L={t["L"]}$; error $\\ge$ {sci(t["registered"]["threshold"], 4)} (3 × the $L={t["registered"]["reference_mesh"]}$ smallest-step error)'])
        rows.append([fam, 'time order (sensitivity)', f(t['sensitivity']['q']), t['sensitivity']['label'], '$\\Delta t\\le0.0125$'])
        a_ = v['alpha_per_run']
        rows.append([fam, 'cost per run $\\alpha$', f(a_['median']), f'range {f(a_["range"][0])}–{f(a_["range"][1])}',
                     f'one job ({a_["job"]}, id {a_["job_id"]}); $L$ = {", ".join(map(str, a_["L"]))}'])
        r_, s_ = v['cost_to_accuracy']['registered'], v['cost_to_accuracy']['sensitivity']
        rows.append([fam, 'cost-to-accuracy slope (registered)', f(r_['slope_cost_vs_error']), f'{r_["points"]} front points', r_['front']])
        rows.append([fam, 'cost-to-accuracy slope (sensitivity)', f(s_['slope_cost_vs_error']), f'{s_["points"]} points', s_['front']])
    w(tab(['solver', 'quantity', 'value', 'fit', 'range / rule'], rows))
    w('')
    w(f'CC is {cc["scheme"]}; UB is {ub["scheme"]}. Both use the same initial conditions. A cost-to-accuracy slope $s$ '
      f'means time $\\propto e^{{s}}$.')
    w('')
    w('2D pairwise orders (consecutive meshes / steps), descriptive:')
    w('')
    rows = [[fam, ', '.join(f(x) for x in q1[f'2d|{fam}']['space']['pairwise_p_h']),
             ', '.join(f(x) for x in q1[f'2d|{fam}']['time']['pairwise_q'])] for fam in ('CC', 'UB')]
    w(tab(['solver', 'space, $L$ ascending', 'time, $\\Delta t$ ascending'], rows))
    w('')
    rows = []
    for fam in ('CC|0.01', 'UB|0.01'):
        v = q1[f'3d|{fam}']
        rows.append([fam.split('|')[0], ', '.join(str(x) for x in v['L']), ', '.join(pct(x) for x in v['median']),
                     ', '.join(f(x, 3) for x in v['seconds']), f(v['alpha_per_run']), v['space_registered']['label']])
    w('3D full-order solvers at fixed $\\Delta t=0.01$ (speed3d m1, one H200 job):')
    w('')
    w(tab(['solver', '$L$', 'median error', 'seconds per run', '$\\alpha$ ($L\\ge128$)', 'registered space fit'], rows))
    w('')
    w(f'These 3D ladders use {q1["3d|CC|0.01"]["n_cases"]} cases at one fixed step, so mesh refinement mixes space and '
      'time error; neither ladder admits a registered space fit (pairwise slopes: '
      + '; '.join(f'{fam.split("|")[0]} ' + ', '.join(f(x) for x in q1[f"3d|{fam}"]["pairwise_p_h"]) for fam in ('CC|0.01', 'UB|0.01'))
      + '). The E0 Richardson orders above belong to the reference solver alone.')
    w('')
    # ---------------------------------------------------------------- Q2
    w('## Q2. Reduced model: error against the output mesh')
    w('')
    w('Slope of the median error against $h=1/L$, same trained model at every mesh (no retraining); "flat" iff the 95% '
      'CI lies in $[-0.1,0.1]$. The reduced operators are rebuilt per mesh, so flatness is an empirical result.')
    w('')
    rows = []
    for k, v in sorted(q2.items()):
        d, cfg = k.split('|', 1)
        if 'p_h' not in v:
            rows.append([d.upper(), nm(cfg), ', '.join(map(str, v['L'])), '—', '—', '—', '—', '—', v.get('note', '')])
            continue
        rows.append([d.upper(), nm(cfg), ', '.join(map(str, v['L'])), v['cases'], ', '.join(pct(x) for x in v['median']),
                     ', '.join(f(x, 3) for x in v['pairwise']), f(v['p_h'], 4), ci(v['ci'], 4), 'flat' if v['flat'] else 'not flat'])
    w(tab(['dim', 'configuration', '$L$', 'cases', 'median error', 'pairwise slopes', 'slope $p_h$', '95% CI', 'verdict'], rows))
    w('')
    # ---------------------------------------------------------------- Q3
    w('## Q3. Reduced model: time order by self-convergence' + P)
    w('')
    if not q3:
        w('*Pending: no accepted production attempt yet.*')
    else:
        w('$d(\\Delta t)$ is the largest (over the five output times) relative distance between rollouts at $\\Delta t$ and '
          '$\\Delta t/2$; the pairwise order is $q=\\log_2[d(\\Delta t)/d(\\Delta t/2)]$ (median over cases). A halving pair '
          'is qualified iff its median distance is at least ten times the solver-tolerance contamination at both steps '
          '(A1.3); the order is fitted over qualified pairs only, and the bootstrap repeats the qualification on every '
          'resample (A2.4). Only Galerkin carries a formal expectation (A1.2).')
        w('')
        rows = []
        for k, v in sorted(q3.items()):
            if 'fs_vs_adaptive' in k or 'median_d' not in v:
                continue
            d, rest = k.split('|', 1)
            qual = ''.join('Q' if x else '·' for x in v['qualified'])
            rows.append([d.upper(), nm(rest), f'{v["cases_valid"]}/{v["cases_total"]}', ', '.join(sci(x, 2) for x in v['median_d']),
                         ', '.join(sci(x, 2) if ok(x) else '—' for x in v['contamination']),
                         ', '.join(f'{x:.3g}' if ok(x) else '—' for x in v['ratio_to_threshold']), qual,
                         ', '.join(f(x) + ('' if a_ else '*') for x, a_ in zip(v['pair_order_median'], v['pair_order_all_qualified'])),
                         f(v.get('q')), ci(v.get('ci'), 2), f(v['bootstrap_insufficient_fraction'], 3),
                         sum(v['contamination_missing_cases']), v['label']])
        w(tab(['dim', 'setting · form · scheme · level', 'valid cases', 'median $d$, coarse→fine', 'contamination',
               '$d$ / threshold', 'qualified', 'pairwise order', 'fitted $q$', '95% CI', 'resamples < 2 pairs',
               'missing contamination values', 'fit'], rows))
        w('')
        w('Pairwise orders marked * involve at least one unqualified distance. "$d$ / threshold" is the median distance '
          'divided by ten times the contamination; a pair qualifies iff it is at least 1. The requalifying bootstrap and '
          'the validity populations are post-data amendments (A2.3, A2.4).')
        w('')
        fsa = {k: v for k, v in q3.items() if 'fs_vs_adaptive' in k}
        if fsa:
            w('3D fixed-sweep against adaptive LSPG-tight at the same scheme and step (method difference, not contamination):')
            w('')
            rows = [[nm(k.split('|', 1)[1].replace('|fs_vs_adaptive', '')), ', '.join(sorted(v, key=float)),
                     ', '.join(sci(v[d]['median'], 1) for d in sorted(v, key=float)),
                     ', '.join(sci(v[d]['worst'], 1) for d in sorted(v, key=float))] for k, v in sorted(fsa.items())]
            w(tab(['setting · scheme · K', '$\\Delta t$', 'median distance', 'worst distance'], rows))
            w('')
    # ---------------------------------------------------------------- Q4
    w('## Q4. Width floor and total error against $\\Delta t$')
    w('')
    w('Floor = median E0 error of Galerkin-BDF2 with a tight solve at $\\Delta t_0/16$. Registered time-convergence '
      'criterion: it differs from the $\\Delta t_0/8$ anchor by less than 1% of itself. The residual time error is the '
      'conditional Richardson estimate $d/3$ from the distance $d$ between the two anchors (valid if the anchors are in '
      'the asymptotic second-order range).')
    w('')
    tc = q5.get('test_counts', {})
    Mof = {}
    for a, S in tc.items():
        for n, s in S.items():
            Mof[n] = s['M']
    rows = []
    for k, v in sorted(q4['floors'].items(), key=lambda kv: (kv[0][:2], kv[1]['Rp'])):
        rows.append([k.split('|')[0].upper(), v['Rp'], Mof.get(k.split('|')[1], '—'), v['cases'], pct(v['median']), pct(v['worst']),
                     pct(v['change_vs_coarser_anchor'], 2), 'yes' if v['time_converged_registered'] else 'no',
                     sci(v['anchor_distance_median']), pct(v['residual_time_error_rel_floor'], 2)])
    w(tab(["dim", "$R'$", "$M$", 'cases', 'median floor', 'worst floor', 'change vs $\\Delta t_0/8$', 'time-converged',
           'anchor distance', 'residual estimate / floor'], rows))
    w('')
    rows = []
    for d in ('2d', '3d'):
        v = q4[f'{d}|width_rate']
        rows.append([d.upper(), ', '.join(str(int(x)) for x in v['Rp']), ', '.join(pct(x) for x in v['median']), f(v['rate']),
                     ci(v['ci']), ', '.join(f(x) for x in v['pairwise']), f(v.get('rate_up_to_min')), ci(v.get('ci_up_to_min'))])
    w(tab(["dim", "$R'$", 'median floor', 'rate (all widths)', '95% CI', 'pairwise rates', 'rate up to minimum (descriptive)', '95% CI'], rows))
    w('')
    w(f'Rates are {q4["2d|width_rate"]["label"]}. $M$ is the number of test functions ($M\\ge4R\'$; 3D completes '
      'eigenvalue shells). Archived floors; validity flags are not archived in those score files.')
    w('')
    T = q4['total']
    for d in ('2d', '3d'):
        new = {k: v for k, v in T[d]['new'].items() if '|tighter' not in k and 'rule=' not in k}
        if not new:
            continue
        X = T[d]['new_excluded_invalid']
        w(f'{d.upper()} total E0 error against $\\Delta t$, new runs, driver-valid rollouts only (A2.3, post data). '
          f'The `tighter` arms (solver-contamination controls) and the quadrature-panel runs are omitted from this table; '
          f'{len(X["detail"])} invalid rollout(s) excluded'
          + (': ' + '; '.join(f'{nm(x["attempt"] + "|" + x["arm"])} at $\\Delta t={x["dt"]:g}$, case {x["case"]}' for x in X['detail']) if X['detail'] else '')
          + '.' + P)
        w('')
        rows = [[nm(k), ', '.join(f'{x:g}' for x in v['dt']), ', '.join(pct(x, 4) for x in v['median']),
                 ', '.join(pct(x, 3) for x in v['worst']), ', '.join(map(str, v['n']))] for k, v in sorted(new.items())]
        w(tab(['arm', '$\\Delta t$', 'median error', 'worst error', 'cases'], rows))
        w('')
    rep = q4['reproduction']
    if rep:
        mx = max((v['max_rel_diff'] for v in rep.values() if ok(v['max_rel_diff'])), default=None)
        cov = sum(v['cases_common'] for v in rep.values())
        w(f'Reproduction of archived arms at identical (arm, $\\Delta t$): {len(rep)} cells, {cov} case comparisons, worst '
          f'relative difference {sci(mx)}.' + P)
        w('')
    # ---------------------------------------------------------------- Q5
    w('## Q5. Cost exponents of the reduced model')
    w('')
    w('2D (p1-scaling, H200): stage medians against $n=L^2$. "Sum" is the sum of the stage medians, not a measured '
      'end-to-end latency. "frozen" uses one test-mode list for every mesh; "nominal" uses each mesh\'s own list.')
    w('')
    rows = []
    for k, v in sorted(q5.items()):
        if not k.startswith('2d|') or not isinstance(v, dict) or 't_evolve' not in v:
            continue
        rows.append([nm(k[3:]), ', '.join(map(str, v['L'])), ', '.join(ms(x) for x in v['t_evolve']['seconds']),
                     f(v['t_init']['alpha'], 3), f(v['t_evolve']['alpha'], 3), f(v['t_decode']['alpha'], 2),
                     f(v['sum_of_stage_medians']['alpha'], 3), ', '.join(f(x, 3) for x in v['t_evolve']['pairwise']),
                     ', '.join(f(x, 2) for x in v['t_decode']['pairwise'])])
    w(tab(['configuration', '$L$', 'evolve time (ms)', '$\\alpha$ input', '$\\alpha$ evolve', '$\\alpha$ decode', '$\\alpha$ sum',
           'pairwise $\\alpha$ evolve', 'pairwise $\\alpha$ decode'], rows))
    w('')
    rows = [[nm(k[3:]), ', '.join(map(str, v['L'])), ', '.join(ms(x) for x in v['seconds']), f(v['alpha'], 4),
             ', '.join(f(x, 4) for x in v['pairwise'])]
            for k, v in sorted(q5.items()) if k.startswith('3d|') and isinstance(v, dict) and 'alpha' in v]
    w('3D (speed3d m1, H200), mesh-free query on the scoring lattice. C_old, C_W768, C_W1024 are speed3d\'s deployed '
      'comparators; W_C is speed3d\'s screening winner against comparator C:')
    w('')
    w(tab(['configuration', '$L$', 'query time (ms)', '$\\alpha$', 'pairwise $\\alpha$'], rows))
    w('')
    K = q5['kernels_vs_Rp']
    rows = [[d, name, f(v['point']['p']), ci(v['ci']), f(v['p_flops']), f(v['p_bytes'])]
            for d, KK in (('2D', K['d2']), ('3D', K['d3'])) for name, v in KK.items()]
    w(f"Per-step kernels against the width $R'$ at fixed test count and quadrature: exponent $p$ of the fit $t=a+b\\,R'^{{p}}$ "
      f"(nonlinear least squares, p1-scaling contract; CIs: {K['bootstrap']}):")
    w('')
    w(tab(['dim', 'kernel', 'measured exponent', '95% CI', 'flop-count exponent', 'byte-count exponent'], rows))
    w('')
    if q5.get('cost_vs_dt_3d'):
        rows = [[nm(k), ', '.join(map(str, v['steps'])), ', '.join(ms(x) for x in v['median_seconds']), f(v['exponent_vs_steps'], 3),
                 ', '.join(f(x) for x in v['pairwise'])] for k, v in sorted(q5['cost_vs_dt_3d'].items())]
        w('3D query time against the number of steps (in-job A–B–A panels, valid panels only; end-to-end query incl. '
          'projection, adaptive start and decode; the A subject enters as the median of $(t_{A1}+t_{A2})/2$, A2.5, post data):' + P)
        w('')
        w(tab(['arm', 'steps', 'median time (ms)', 'exponent', 'pairwise'], rows))
        w('')
    # ---------------------------------------------------------------- Q6
    w('## Q6. Quadrature convergence')
    w('')
    if q6:
        new = {k: v for k, v in q6.items() if k != 'archived_p1e'}
        if new:
            rows = [[k[3:], ', '.join(v['rules'][:-1]), v['finest'], f'{v["cases_valid"]}/{v["cases_total"]}',
                     ', '.join(sci(x, 1) for x in v.get('median_to_finest', [])), ', '.join(sci(x, 1) for x in v.get('worst_to_finest', [])),
                     f(v.get('slope_vs_m')), ci(v.get('ci')), ', '.join(f(x) for x in v.get('pairwise', [])) or v.get('note', '')]
                    for k, v in sorted(new.items())]
            w('New panel (2D, LSPG-CN, $\\Delta t_0/4$, tight): distance to the finest rule against the point count $m$.' + P)
            w('')
            w(tab(['setting', 'rules', 'finest', 'valid cases', 'median distance to finest', 'worst distance to finest',
                   'slope in $m$', '95% CI', 'pairwise slopes / note'], rows))
            w('')
            rows = [[k[3:], nm(pr.replace('->', ' → ')), c['cases'], sci(c['median'], 2), sci(c['worst'], 2)]
                    for k, v in sorted(new.items()) for pr, c in sorted(v['consecutive'].items(), key=lambda kv: int(kv[0].split('->')[0][5:]))]
            w('Consecutive rules (same case population):')
            w('')
            w(tab(['setting', 'rules', 'cases', 'median distance', 'worst distance'], rows))
            w('')
        else:
            w('*New panel pending.*')
            w('')
        A = q6['archived_p1e']
        rows = [[nm(k), f'{v["rules"][0]} → {v["rules"][1]}', f'{v["m"][0]} → {v["m"][1]}', v['cases'], sci(v['median'], 1),
                 sci(v['worst'], 1), 'pass' if v['rollout_bar'] else 'FAIL', sci(v['worst_rho'], 1)]
                for k, B_ in sorted(A['pairs'].items()) for pr, v in B_.items()]
        w(f'Archived evidence ({A["label"]}). "Worst nonlinear-term discrepancy" is the largest relative difference of the '
          'nonlinear advection vector between the two rules, evaluated at the coarser rule\'s states (jcp-p1-scaling P1e); '
          'the rollout criterion is that lane\'s registered pass flag (its solver settings and threshold: '
          '`experiments/jcp-p1-scaling/DESIGN.md`, P1e):')
        w('')
        w(tab(['setting', 'rules', '$m$', 'cases', 'median distance', 'worst distance', 'rollout criterion',
               'worst nonlinear-term discrepancy'], rows))
        w('')
    # ---------------------------------------------------------------- gates
    w('## Attempts and gates')
    w('')
    rows = []
    for a in PROD:
        v = inv.get(a, {})
        if v.get('status') == 'missing':
            rows.append([a, 'missing: ' + ', '.join(v['missing']), '—', '—', '—', '—', '—'])
            continue
        g = v.get('gate', {})
        rows.append([a, v.get('status'), v.get('job_id'), v.get('gpu'), f'{g.get("compared")}', sci(g.get('worst')),
                     f'{v.get("invalid_rollouts")}/{v.get("rollouts")}'])
    w(tab(['attempt', 'status', 'job', 'GPU', 'gate comparisons', 'gate worst difference', 'invalid rollouts'], rows))
    w('')
    w('## Glossary')
    w('')
    for t, d in [
        ('error $e$', 'largest, over the five output times, relative $L^2$ distance between a solution and the E0 reference, normalised by the norm of the initial field, on the scoring lattice.'),
        ('E0 reference', 'very fine central-difference + Crank–Nicolson solution (2D up to $8192^2$, 3D up to $512^3$) used as truth.'),
        ('CC, UB', 'the two 2D finite-difference solvers of the ladder: CC = central advection + Crank–Nicolson with Rannacher start (second order); UB = sign-upwind advection + backward Euler (first order). Same initial conditions.'),
        ('span model / reduced model', "the trained ordered bank; the solution is a combination of $R'$ bank functions whose coefficients are solved for."),
        ("width $R'$", 'number of bank functions used; the accuracy knob.'),
        ('$M$', 'number of test functions in the reduced residual.'),
        ('$m$, quadrature rule', 'number of off-mesh quadrature points for the nonlinear term (e.g. gauss96 = $96^2$ points, gl24 = 3D Gauss–Legendre, lat = lattice rule).'),
        ('$h$, $L$, $n$', 'grid spacing $h=1/L$ with $L$ cells per direction; $n=L^d$ grid points.'),
        ('$p$, $p_h$', 'convergence order in space: error $\\propto h^p$.'),
        ('$q$', 'convergence order in time: error or self-distance $\\propto \\Delta t^q$.'),
        ('$\\alpha$', 'cost exponent: time $\\propto n^{\\alpha}$ (or number of steps, where stated).'),
        ('Richardson order', 'order estimated from three nested grids without the exact solution.'),
        ('G2', 'manufactured-solution check of the reference solver: observed order must match the true order.'),
        ('self-convergence / Cauchy order', 'order estimated from distances between rollouts at $\\Delta t$ and $\\Delta t/2$.'),
        ('contamination', 'distance between the same rollout solved at two nonlinear-solver tolerances; distances below ten times it are not used.'),
        ('qualified pair (Q, ·)', 'halving pair whose distance is at least ten times the contamination at both steps (Q) or not (·).'),
        ('resamples < 2 pairs', 'fraction of bootstrap resamples in which fewer than two pairs qualified (no slope).'),
        ('BE, CN, CNR, BDF2', 'backward Euler (order 1), Crank–Nicolson (2), Crank–Nicolson with Rannacher start (2), backward-difference formula (2).'),
        ('GAL, LSPG', 'Galerkin and least-squares Petrov–Galerkin projections of the residual.'),
        ('fs, $K$', 'fixed-sweep solve: adaptive start, then exactly $K$ Gauss–Newton sweeps per step (no stopping tolerance); ad = adaptive solve.'),
        ('prod, tight, tighter', 'production, tight and tighter solver tolerances.'),
        ('floor', 'error left once the time step is fine enough; set by the width, test count and quadrature.'),
        ('anchor distance', 'distance between the two finest-step Galerkin-BDF2 rollouts; one third of it estimates the floor\'s remaining time error if second order holds.'),
        ('registered / sensitivity / descriptive', 'fit rule fixed before the data were seen / chosen after (labelled) / no inferential claim.'),
        ('95% CI', 'case-bootstrap percentile interval, 2000 resamples, seed 20261211, unless a row says otherwise.'),
        ('kernels N, J, JTJ, chol', 'nonlinear term, its Jacobian, the normal matrix $J^{\\mathsf T}J$, and its Cholesky solve (p1-scaling).'),
        ('flop / byte-count exponent', 'exponent in $R\'$ of the kernel\'s operation count / memory traffic.'),
        ('A–B–A panel', 'timing design in which each subject B is timed between two runs of a baseline A on the same GPU.'),
        ('reproduction', 'new runs at an archived (arm, step) must reproduce the archived per-case errors.'),
        ('gate', 'independent re-decoding of every saved coefficient that must reproduce the in-job first-order errors, with negative controls that must break.'),
        ('accepted attempt', 'gate passed and gate, E0 score and self-convergence files bound to the same result hash.'),
        ('provisional', 'based on fewer than all eight production attempts.'),
    ]:
        w(f'- **{t}**: {d}')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'REPORT.md'))
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    txt = build(json.loads((HERE / 'checks' / 'fits.json').read_text()))
    if a.check:
        same = Path(a.out).exists() and Path(a.out).read_text() == txt
        print('REPORT.md up to date' if same else 'REPORT.md is STALE')
        sys.exit(0 if same else 1)
    Path(a.out).write_text(txt)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
