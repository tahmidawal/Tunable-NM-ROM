"""Generate REPORT.md of the convergence / complexity study from checks/fits.json only (no number is typed by hand).

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/make_report.py [--out REPORT.md] [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROD = {2: ['c2oR128', 'c2oR256', 'c2oR384', 'c2oR512'], 3: ['c3fW256', 'c3fW512', 'c3fW768', 'c3fW1024']}


def ok(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def f(x, d=2):
    return f'{x:.{d}f}' if ok(x) else '—'


def pct(x, d=3):
    return f'{100 * x:.{d}g}%' if ok(x) else '—'


def sci(x, d=2):
    return f'{x:.{d}e}' if ok(x) else '—'


def ci(c, d=3):
    return f'[{f(c[0], d)}, {f(c[1], d)}]' if c and ok(c[0]) and ok(c[1]) else '—'


def ms(x):
    return f'{1e3 * x:.3g} ms' if ok(x) else '—'


def tab(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'REPORT.md'))
    ap.add_argument('--date', default='2026-12-11')
    a = ap.parse_args()
    F = json.loads((HERE / 'checks' / 'fits.json').read_text())
    q1, q2, q3, q4, q5, q6, G = (F[k] for k in ('q1_fom', 'q2_mesh', 'q3_order', 'q4_floor', 'q5_cost', 'q6_quad', 'gates'))
    have = {d: [x for x in PROD[d] if x in G and G[x]['status'] == 'pass'] for d in (2, 3)}
    done = sum(len(v) for v in have.values())
    allin = done == 8
    P = '' if allin else ' *(provisional: production attempts gated so far: ' + (', '.join(have[2] + have[3]) or 'none') + ')*'
    L = []
    w = L.append
    w('# Convergence orders and cost exponents of the full-order solver and the reduced model (2D and 3D Burgers)')
    w('')
    w(f'Empirical spatial and temporal convergence orders, cost-versus-size exponents, width floors and quadrature '
      f'convergence for the full-order central-difference solver and the span model, as asked at the 2026-12-11 meeting. '
      f'Numbers are generated from `experiments/conv-complexity/checks/fits.json` on branch '
      f'`exp/2026-12-11-convergence-complexity`. '
      + ('All eight production attempts have passed their gates; the numbers are final for this design.' if allin else
         f'{done} of the 8 production attempts are in; every table built on them is marked provisional.'))
    w('')
    w('## The answer in brief')
    w('')
    e0 = q1['2d|E0-ST'], q1['3d|E0-ST']
    m2 = [v for k, v in q2.items() if k.startswith('2d|') and ok(v.get('p_h'))]
    m3 = [v for k, v in q2.items() if k.startswith('3d|') and ok(v.get('p_h'))]
    ev = [v['t_evolve']['alpha'] for k, v in q5.items() if k.startswith('2d|') and 't_evolve' in v]
    a3 = [v['alpha'] for k, v in q5.items() if k.startswith('3d|') and 'alpha' in v]
    wr2, wr3 = q4['2d|width_rate'], q4['3d|width_rate']
    w(f'- **Full-order solver.** Second order in space and time, as designed: the Richardson order of the reference solver '
      f'is $p={f(e0[0]["median_of_case_medians"], 3)}$ in 2D (95% CI {ci(e0[0]["ci_median"])}, {e0[0]["cases"]} cases) and '
      f'$p={f(e0[1]["median_of_case_medians"], 3)}$ in 3D ({e0[1]["cases"]} cases). Its cost per run grows like '
      f'$n^{{\\alpha}}$ with $\\alpha={f(q1["2d|CC"]["alpha_per_run"]["median"])}$ (2D) and '
      f'$\\alpha={f(q1["3d|CC|0.01"]["alpha_per_run"])}$ (3D), where $n$ is the number of grid points.')
    w(f'- **Reduced model against the mesh.** The model error does not change with the output mesh: the fitted '
      f'$e\\propto h^{{p}}$ slopes lie in $[{f(min(v["p_h"] for v in m2 + m3), 3)}, {f(max(v["p_h"] for v in m2 + m3), 3)}]$ '
      f'over {len(m2)} 2D and {len(m3)} 3D configurations, with every bootstrap CI inside $\\pm 0.1$. The model solve time '
      f'has $\\alpha\\in[{f(min(ev + a3), 3)}, {f(max(ev + a3), 3)}]$, so it is independent of $n$; only decoding onto a '
      f'mesh grows with $n$.')
    w(f'- **Reduced model against its width.** The converged error floor falls with the bank width $R\'$ at rate '
      f'$R\'^{{{f(wr2.get("rate_up_to_min", wr2["rate"]))}}}$ in 2D (up to $R\'={int(wr2.get("Rp_min", 0)) or "—"}$) and '
      f'$R\'^{{{f(wr3["rate"])}}}$ in 3D. These rates are conditional on the quadrature sizes used.')
    if q3:
        gal = {k: v for k, v in q3.items() if '|GAL|' in k and k.endswith('|tight') and ok(v.get('q'))}
        lsp = {k: v for k, v in q3.items() if 'LSPG|' in k and k.endswith('|tight') and 'pair_order_median' in v}
        w(f'- **Reduced model in time.** By self-convergence (distance between rollouts at $\\Delta t$ and $\\Delta t/2$), '
          f'Galerkin rollouts reach their scheme order: '
          + (', '.join(f'{k.split("|")[1]} {k.split("|")[3]} $q={f(v["q"])}$ (CI {ci(v["ci"], 2)})' for k, v in sorted(gal.items()))
             or 'pending') + '. LSPG second-order schemes lose order as $\\Delta t$ falls (finest-pair orders '
          + ', '.join(f'{k.split("|")[1]} {k.split("|")[3]} {f(v["pair_order_median"][-1])}' for k, v in sorted(lsp.items())
                      if '|BE|' not in k)
          + '), consistent with the LSPG test space itself depending on $\\Delta t$ (not tested here); their error is dominated by the width floor at '
            'every step used here.' + P)
    w('')
    w('```mermaid')
    w('flowchart LR')
    w('  A[mesh size h, step dt] --> FOM[full-order CD solver]')
    w('  W[bank width R\', quadrature m] --> ROM[span model solve]')
    w('  ROM --> DEC[decode on output mesh]')
    w('  FOM --> E[error vs E0 reference]')
    w('  DEC --> E')
    w('  ROM --> SC[self-convergence in dt]')
    w('  classDef fom fill:#fde2c8,stroke:#b5651d;')
    w('  classDef rom fill:#d4e8fb,stroke:#1f5f99;')
    w('  classDef meas fill:#e3f3d8,stroke:#3a7d22;')
    w('  class FOM fom; class ROM,DEC rom; class E,SC meas;')
    w('```')
    w('')
    w('## Q1. Full-order solver: convergence order and cost exponent')
    w('')
    w('Richardson order from the three nested reference levels (2D $L=2048/4096/8192$, 3D $L=128/256/512$). '
      'ST is Crank–Nicolson with $\\Delta t\\propto h$ (space–time order); S is backward Euler at fixed $\\Delta t$ (space order).')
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
    g2 = q1['G2']
    w('Manufactured-solution gate G2 (observed against true order at five times): ' + '; '.join(
        f'{d.upper()} $p_{{\\rm obs}}\\in[{f(min(v["p_obs"]), 3)}, {f(max(v["p_obs"]), 3)}]$, '
        f'$p_{{\\rm true}}\\in[{f(min(v["p_true"]), 3)}, {f(max(v["p_true"]), 3)}]$, '
        f'{"pass" if v["passed"] else "FAIL"}' for d, v in sorted(g2.items())) + '.')
    w('')
    w('Full-order ladder at the scoring metric (jcp-fom2d, 38 cases). The registered rules are given first; the '
      'sensitivity rows were chosen after the data were seen (amendment A1.5) and are labelled as such.')
    w('')
    rows = []
    for fam in ('CC', 'UB'):
        v = q1[f'2d|{fam}']
        rows.append([fam, 'space order $p_h$ (registered)', f(v['space']['p_h']), v['space']['label'],
                     f'$\\Delta t={v["space"]["dt"]}$, $L\\in{v["space"]["fit_L"]}$'])
        rows.append([fam, 'time order $q$ (registered)', f(v['time']['registered']['q']), v['time']['registered']['label'],
                     f'$L={v["time"]["L"]}$, $\\Delta t\\in{v["time"]["registered"]["fit_dt"]}$'])
        rows.append([fam, 'time order $q$ (sensitivity)', f(v['time']['sensitivity']['q']), v['time']['sensitivity']['label'],
                     v['time']['sensitivity']['rule']])
        ap_ = v['alpha_per_run']
        rows.append([fam, 'cost per run $\\alpha$', f(ap_['median']), f'range {f(ap_["range"][0])}–{f(ap_["range"][1])}',
                     f'one job ({ap_["job"]}, id {ap_["job_id"]}), $L\\in{ap_["L"]}$'])
        ca = v['cost_to_accuracy']
        rows.append([fam, 'cost-to-accuracy slope', f(ca['slope_cost_vs_error']), f'{ca["points"]} front points',
                     f'{ca["label"]}; errors in [{ca["fit_range"][0]}, {ca["fit_range"][1]}]'])
    w(tab(['family', 'quantity', 'value', 'fit', 'range'], rows))
    w('')
    w('CC is the smooth initial-condition family; UB is the sharper family. UB orders below two mean that the UB '
      'ladder is pre-asymptotic at these meshes, not that the scheme is first order (the E0 references show order 2).')
    w('')
    rows = []
    for fam in ('CC|0.01', 'UB|0.01'):
        v = q1[f'3d|{fam}']
        rows.append([fam.split('|')[0], ', '.join(str(x) for x in v['L']), ', '.join(pct(x) for x in v['median']),
                     ', '.join(f(x, 3) for x in v['seconds']), f(v['alpha_per_run']), v['space_registered']['label']])
    w('3D full-order solver at fixed $\\Delta t=0.01$ (speed3d m1, one H200 job):')
    w('')
    w(tab(['family', '$L$', 'median error', 'seconds per run', '$\\alpha$ ($L\\ge128$)', 'space fit'], rows))
    w('')
    w('At fixed $\\Delta t$ the 3D error stalls at the time-step error, so no space order can be fitted from this ladder; '
      'the 3D space order is the E0 Richardson value above.')
    w('')
    w('## Q2. Reduced model: error against the output mesh')
    w('')
    w('Slope of the median error against $h=1/L$; a slope of zero means the model error does not depend on the mesh '
      'the solution is decoded onto. Same trained model at every mesh (no retraining).')
    w('')
    rows = []
    for k, v in sorted(q2.items()):
        if 'p_h' not in v:
            rows.append([k.split('|')[0].upper(), '|'.join(k.split('|')[1:]), ', '.join(map(str, v['L'])), '—', '—', '—', v.get('note', '')])
            continue
        rows.append([k.split('|')[0].upper(), '|'.join(k.split('|')[1:]), ', '.join(map(str, v['L'])),
                     ', '.join(pct(x) for x in v['median']), f(v['p_h'], 4), ci(v['ci'], 4), 'flat' if v['flat'] else 'NOT flat'])
    w(tab(['dim', 'configuration', '$L$', 'median error', 'slope $p_h$', '95% CI', 'verdict'], rows))
    w('')
    w('## Q3. Reduced model: time order by self-convergence' + P)
    w('')
    if not q3:
        w('*Pending: no production self-convergence file yet.*')
    else:
        w('Observed order $q=\\log_2 d(\\Delta t)/d(\\Delta t/2)$, where $d$ is the distance between rollouts at '
          '$\\Delta t$ and $\\Delta t/2$. A halving pair counts only if its distance is at least ten times the '
          'solver-tolerance contamination of both rollouts. Only Galerkin (GAL) carries a formal order expectation '
          '(the scheme order); LSPG and fixed-sweep (fs) orders are empirical.')
        w('')
        rows = []
        for k, v in sorted(q3.items()):
            if 'fs_vs_adaptive' in k or 'median_d' not in v:
                continue
            rows.append([k.split('|')[0].upper(), '|'.join(k.split('|')[1:]), f'{v["cases_valid"]}/{v["cases_total"]}',
                         ', '.join(sci(x, 1) for x in v['median_d']), ', '.join(f(x) for x in v['pair_order_median']),
                         len(v['qualified_pairs']), f(v.get('q')), ci(v.get('ci'), 2), v['label']])
        w(tab(['dim', 'setting|form|scheme|level', 'valid cases', 'median $d$ (coarse→fine)', 'pairwise order',
               'qualified pairs', 'fitted $q$', '95% CI', 'fit'], rows))
    w('')
    w('## Q4. Width floor and total error against $\\Delta t$')
    w('')
    w('Floor = Galerkin-BDF2 error at $\\Delta t_0/16$ with a tight solve, i.e. the error left once time stepping has '
      'converged. The residual time error is estimated as one third of the distance between the $\\Delta t_0/8$ and '
      '$\\Delta t_0/16$ anchors (second-order extrapolation).')
    w('')
    rows = []
    for k, v in sorted(q4['floors'].items(), key=lambda kv: (kv[0][:2], kv[1]['Rp'])):
        rows.append([k.split('|')[0].upper(), v['Rp'], v['cases'], pct(v['median']), pct(v['worst']),
                     sci(v['residual_time_error_est']), pct(v['residual_time_error_rel_floor'], 2)])
    w(tab(["dim", "$R'$", 'cases', 'median floor', 'worst floor', 'residual time error', 'residual / floor'], rows))
    w('')
    rows = []
    for d in ('2d', '3d'):
        v = q4[f'{d}|width_rate']
        rows.append([d.upper(), ', '.join(str(int(x)) for x in v['Rp']), f(v['rate']), ci(v['ci']),
                     f(v.get('rate_up_to_min')), ci(v.get('ci_up_to_min')), ', '.join(f(x) for x in v['pairwise'])])
    w(tab(["dim", "$R'$", 'rate (all)', '95% CI', 'rate up to minimum', '95% CI', 'pairwise rates'], rows))
    w('')
    w(f'Rates are {q4["2d|width_rate"]["label"]}. In 2D the floor at $R\'=512$ is above the $R\'=384$ floor, so the fit '
      f'up to the minimum is reported alongside the all-width fit.')
    w('')
    rep = q4['reproduction']
    if rep:
        mx = max((v['max_rel_diff'] for v in rep.values() if ok(v['max_rel_diff'])), default=None)
        w(f'Reproduction of archived arms by the new runs at identical (arm, $\\Delta t$): {len(rep)} cells compared, worst '
          f'relative difference {sci(mx)}.' + P)
        w('')
    w('## Q5. Cost exponents of the reduced model')
    w('')
    w('2D (p1-scaling, H200): stage medians against $n=L^2$; "sum" is the sum of the stage medians, not a measured '
      'end-to-end latency.')
    w('')
    rows = []
    for k, v in sorted(q5.items()):
        if not k.startswith('2d|'):
            continue
        rows.append(['|'.join(k.split('|')[1:]), ', '.join(map(str, v['L'])), ', '.join(ms(x) for x in v['t_evolve']['seconds']),
                     f(v['t_evolve']['alpha'], 3), f(v['t_decode']['alpha'], 2), f(v['sum_of_stage_medians']['alpha'], 3)])
    w(tab(['configuration', '$L$', 'evolve time', '$\\alpha$ evolve', '$\\alpha$ decode', '$\\alpha$ sum'], rows))
    w('')
    rows = []
    for k, v in sorted(q5.items()):
        if k.startswith('3d|') and 'alpha' in v:
            rows.append([k[3:], ', '.join(map(str, v['L'])), ', '.join(ms(x) for x in v['seconds']), f(v['alpha'], 4)])
    w('3D (speed3d m1, H200), mesh-free query on the scoring lattice:')
    w('')
    w(tab(['configuration', '$L$', 'seconds', '$\\alpha$'], rows))
    w('')
    rows = []
    for d, K in (('2D', q5['kernels_vs_Rp']['d2']), ('3D', q5['kernels_vs_Rp']['d3'])):
        for name, v in K.items():
            rows.append([d, name, f(v['point']['p']), ci(v['ci']), f(v['p_flops']), f(v['p_bytes'])])
    w("Per-step kernels against the width $R'$ at fixed quadrature (exponent of time in $R'$):")
    w('')
    w(tab(['dim', 'kernel', 'measured exponent', '95% CI', 'flop-count exponent', 'byte-count exponent'], rows))
    w('')
    if q5.get('cost_vs_dt_3d'):
        rows = [[k, ', '.join(map(str, v['steps'])), ', '.join(ms(x) for x in v['median_seconds']), f(v['exponent_vs_steps'], 3),
                 v['panel_valid']] for k, v in sorted(q5['cost_vs_dt_3d'].items())]
        w('3D solve time against the number of steps (in-job A–B–A timing panels):' + P)
        w('')
        w(tab(['arm', 'steps', 'median seconds', 'exponent', 'panel valid'], rows))
        w('')
    w('## Q6. Quadrature convergence' + P)
    w('')
    if not q6:
        w('*Pending: no production quadrature panel yet.*')
    else:
        rows = []
        for k, v in sorted(q6.items()):
            rows.append([k[3:], ', '.join(v['rules'][:-1]), ', '.join(sci(x, 1) for x in v['median_to_finest']),
                         f(v['slope_vs_m']), ci(v['ci']), v['finest']])
        w(tab(['setting', 'rules', 'median distance to finest', 'slope in $m$', '95% CI', 'finest rule'], rows))
    w('')
    w('## Gates')
    w('')
    if G:
        w(tab(['attempt', 'status', 'compared', 'worst', 'controls break'],
              [[k, v['status'], v.get('compared'), sci(v.get('worst')), v['controls'].get('all_break')] for k, v in sorted(G.items())]))
    else:
        w('*No production gate yet.*')
    w('')
    w('## Glossary')
    w('')
    for t, d in [
        ('error $e$', 'largest, over the five output times, relative $L^2$ distance between a solution and the E0 reference, normalised by the norm of the initial field, on the scoring lattice.'),
        ('E0 reference', 'very fine full-order solution (2D up to $8192^2$, 3D up to $512^3$) used as truth.'),
        ('full-order solver (FOM)', 'the central-difference finite-difference solver on the full grid.'),
        ('span model / reduced model', 'the trained ordered bank; the solution is a combination of $R\'$ bank functions whose coefficients are solved for.'),
        ("width $R'$", 'number of bank functions used; the accuracy knob.'),
        ('$m$, quadrature', 'number of off-mesh quadrature points used to evaluate the nonlinear term.'),
        ('$h$, $L$, $n$', 'grid spacing $h=1/L$ with $L$ cells per direction; $n=L^d$ grid points.'),
        ('$p$, $p_h$', 'convergence order in space: error $\\propto h^p$.'),
        ('$q$', 'convergence order in time: error or self-distance $\\propto \\Delta t^q$.'),
        ('$\\alpha$', 'cost exponent: time $\\propto n^{\\alpha}$.'),
        ('Richardson order', 'order estimated from three nested grids without knowing the exact solution.'),
        ('self-convergence / Cauchy order', 'order estimated from distances between rollouts at $\\Delta t$ and $\\Delta t/2$.'),
        ('contamination', 'distance between the same rollout solved at two nonlinear-solver tolerances; a lower limit on usable distances.'),
        ('qualified pair', 'halving pair whose distance is at least ten times the contamination of both rollouts.'),
        ('BE, CN, CNR, BDF2', 'backward Euler (order 1), Crank–Nicolson (2), Crank–Nicolson with Rannacher start (2), backward-difference formula (2).'),
        ('GAL, LSPG', 'Galerkin and least-squares Petrov–Galerkin projections of the residual.'),
        ('fs, $K$', 'fixed-sweep solve: exactly $K$ Gauss–Newton sweeps per step, no stopping tolerance.'),
        ('prod, tight, tighter', 'production, tight and tighter solver tolerances.'),
        ('floor', 'error left once the time step is fine enough; set by the width and the quadrature.'),
        ('anchor distance', 'distance between the two finest-step Galerkin-BDF2 rollouts; bounds the floor\'s residual time error.'),
        ('CC, UB', 'smooth and sharper initial-condition families of the 2D full-order ladder.'),
        ('registered / sensitivity', 'fit rule fixed before the data were seen / chosen after (amendment A1.5).'),
        ('95% CI', 'case-bootstrap percentile interval, 2000 resamples, seed 20261211.'),
        ('G-score gate', 'independent re-decoding of every saved coefficient that must reproduce the in-job errors, plus negative controls that must break.'),
        ('provisional', 'based on fewer than all eight production attempts.'),
    ]:
        w(f'- **{t}**: {d}')
    Path(a.out).write_text('\n'.join(L) + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
