"""Generate reports/2026-12-04-harder-ns-wide-tests.md and its aggregates from the lane's run JSONs.

Lane: worktrees/2026-12-04-unified-hard-wide-tests/experiments/unified-head-span (runs w1-w5, controls c4/c4b).
Writes 2026-12-04-harder-ns-wide-tests-assets/aggregates.json (read by the JCP paper's build_numbers.py)
and copies the protocol. No number is typed by hand.
"""
import json, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / '2026-12-04-harder-ns-wide-tests-assets'
LANE = ROOT.parent / 'worktrees/2026-12-04-unified-hard-wide-tests/experiments/unified-head-span'
RUNS = LANE / 'runs'
OUT = ROOT / '2026-12-04-harder-ns-wide-tests.md'
ASSETS.mkdir(exist_ok=True)
shutil.copy(LANE / 'HARD-WIDE-PROTOCOL.md', ASSETS / 'HARD-WIDE-PROTOCOL.md')


def summary(run):
    d = json.loads((RUNS / run / 'output/summary.json').read_text())
    assert d.get('complete'), run
    log = (RUNS / run / 'job.log').read_text()
    assert 'jax_backend=gpu' in log and 'RUN_EXIT=0' in log, run
    return d


def evolved(arm):
    return np.asarray(arm['errors'])[:, 1:].max(axis=1)        # max over the five evolved output frames


def arm_table(d, ref='head_frozen'):
    h = evolved(d['arms'][ref]); hm = d['timing_ms'][ref]['median']
    out = {}
    for k, a in d['arms'].items():
        e = evolved(a)
        out[k] = dict(median=float(np.median(e)), worst=float(e.max()), paired_median_ratio=float(np.median(e / h)),
                      worst_ratio=float(e.max() / h.max()), time_ratio=float(d['timing_ms'][k]['median'] / hm),
                      ms=float(d['timing_ms'][k]['median']), median_by_frame=np.median(np.asarray(a['errors']), axis=0).tolist(),
                      sweep_gap=a.get('gap_to_more_iterations', {}).get('max'), cfg=a['cfg'])
    return out


def best(arms, prefix):
    return min((k for k in arms if k.startswith(prefix) and '_i3' in k), key=lambda k: arms[k]['median'])


A = dict(ranks={}, mesh96={})
for r, old in ((96, 'c4-hard-dev-r96'), (128, 'c4b-hard-dev-r128')):
    w1, w2, w3, w4 = (summary(f'{p}-r{r}') for p in ('w1-hard-diag', 'w2-hard-wide', 'w3-hard-wide-trunc', 'w4-hard-trace'))
    c4 = json.loads((RUNS / old / 'output/summary.json').read_text())
    e = w1['energy']; band = np.asarray(e['band_energy_least_seen'])
    assert abs(e['old']['min_capture'] - c4['energy']['min_capture_complete']) < 1e-12          # diagnosis reproduces 12-03
    arms2, arms3 = arm_table(w2), arm_table(w3)
    controls = {}
    for mine, theirs in (('old_s20_i3', 'rule_s20_i3'), ('old_s40_i3', 'rule_s40_i3'), ('head_frozen', 'head_frozen'), ('span_frozen', 'span_frozen')):
        a, b = np.asarray(w2['arms'][mine]['errors']), np.asarray(c4['arms'][theirs]['errors'])
        controls[mine] = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    assert max(controls.values()) < 1e-6 and w2['offline']['old']['compressed_rows'] == c4['offline']['compressed_rows']
    fl = np.asarray(w3['projection_floor']['errors']); flev = fl[:, 1:].max(axis=1)
    bw, bo = best(arms2, 'wide'), best(arms2, 'old')
    span_floor = {k: float(np.median(evolved(w3['arms'][k]) / flev)) for k in ('head_frozen', 'old_s20_i3', 'wide1e-08_s20_i3', 'wide1e-08_s40_i3')}
    trace = {k: dict(zip(v['measures'], np.asarray(v['median_by_frame']).T.tolist())) for k, v in w4['arms'].items()}
    rows3 = w3['offline']['wide']['compression']['rows']
    trunc_change = max(abs(arms3[f'wide1e-08_s{s}_i3']['median'] / arms3[f'wide1e-06_s{s}_i3']['median'] - 1) for s in (20, 40))
    A['ranks'][str(r)] = dict(
        cases=w2['cases'],
        energy=dict(old_kmax=e['old']['kmax'], wide_kmax=e['wide']['kmax'], old_complete_tests=e['old']['complete_tests'],
                    wide_complete_tests=e['wide']['complete_tests'], old_min_capture=e['old']['min_capture'],
                    wide_min_capture=e['wide']['min_capture'], M_rule_wide=e['wide']['M_rule'], rule_basis_wide=e['wide']['rule_basis'],
                    M_rule_old=w2['offline']['old']['M'], M_rule_min_capture=e['wide']['min_capture_M_rule'], unseen_least_seen=float(band[e['old']['kmax']:].sum()),
                    unseen_band_min=float(band[e['old']['kmax']:].min()), unseen_band_max=float(band[e['old']['kmax']:].max())),
        rows=dict(old=w2['offline']['old']['compressed_rows'], wide=w2['offline']['wide']['compressed_rows'], wide_by_tol=rows3),
        operator_checks_wide=w2['offline']['wide']['operator_checks'], controls_max_relative=controls,
        arms=arms2, best_wide=bw, best_old=bo, truncation_max_change=trunc_change,
        floor=dict(median=float(np.median(flev)), worst=float(flev.max()), median_by_frame=np.median(fl, axis=0).tolist(),
                   paired_median_ratio=span_floor),
        visibility=w3['visibility'], trace=trace)
d5 = summary('w5-hard-mesh96-r96'); a5 = arm_table(d5); f5 = np.asarray(d5['projection_floor']['errors'])[:, 1:].max(axis=1)
A['mesh96'] = dict(mesh=96, rank=96, cases=d5['cases'], energy=d5['energy']['wide'], arms=a5, best_wide=best(a5, 'wide'),
                   floor=dict(median=float(np.median(f5)), worst=float(f5.max())), visibility=d5['visibility'])
sacct = {}
for p in sorted(RUNS.glob('w*-hard-*')):
    rows = [x.split('|') for x in (p / 'sacct.txt').read_text().splitlines()[1:] if x.split('|')[1].startswith('uhs_')]
    sacct[p.name] = dict(job=rows[0][0], state=rows[0][2], seconds=int(rows[0][4]))
A['jobs'] = sacct; A['gpu_seconds'] = sum(v['seconds'] for v in sacct.values())
assert all(v['state'] == 'COMPLETED' for v in sacct.values())
(ASSETS / 'aggregates.json').write_text(json.dumps(A, indent=1) + '\n')

# ------------------------------------------------------------------ report
P = lambda x, n=3: f'{100 * x:.{n}f}%'
L = []; w = L.append


def table(head, rows):
    w('| ' + ' | '.join(head) + ' |'); w('|' + '---|' * len(head))
    for r_ in rows:
        w('| ' + ' | '.join(str(x) for x in r_) + ' |')
    w('')


R96, R128 = A['ranks']['96'], A['ranks']['128']
NC = R96['cases']
assert R128['cases'] == NC == A['mesh96']['cases']
w('# Harder Navier–Stokes family: tests that see the whole bank do not close the span\'s gap to the head')
w('')
w('Tests whether the energy-rule span (`reports/2026-12-02-unified-span-energy-rule.md`) fails on the harder Navier–Stokes '
  f'family because its tests cannot see part of the bank, and what else could cause the gap. Development cases only ({NC} cases of '
  'cohort `genB_dev`, seed 2026111112 per the protocol); no held-out run. **Numbers are final for these runs; the cause of the gap '
  'remains unknown.** Every number is generated by `reports/2026-12-04-harder-ns-wide-tests.py` from the run JSONs of lane '
  '`exp/2026-12-04-unified-hard-wide-tests`; protocol and amendments, each registered before its run, in the assets '
  '(`HARD-WIDE-PROTOCOL.md`). Reviewed by Codex (gpt-6-astra) together with the paper edit that uses it; its corrections to the '
  'wording are applied here. "Selected setting" below means the three-sweep setting with the lowest median error on these cases.')
w('')
w('## Answer in brief')
w('')
w(f"- **Enlarging the tests does not close the gap.** The benchmark's tests stop at wavevector components {R96['energy']['old_kmax']}; the bank holds "
  f"content up to {R96['energy']['wide_kmax']} (the largest below the Nyquist wavenumber at $64^3$). The pool of tests up to {R96['energy']['wide_kmax']} sees "
  f"{P(R96['energy']['wide_min_capture'], 2)} of every bank function (the old pool: {P(R96['energy']['old_min_capture'], 2)} / "
  f"{P(R128['energy']['old_min_capture'], 2)} at widths 96 / 128), and the 98% rule is met by a prefix of it that sees at least "
  f"{P(min(R96['energy']['M_rule_min_capture'], R128['energy']['M_rule_min_capture']), 2)}. The span's paired median error ratio to the head, at the "
  f"selected setting, does not improve: {R96['arms'][R96['best_wide']]['paired_median_ratio']:.2f} against {R96['arms'][R96['best_old']]['paired_median_ratio']:.2f} "
  f"with the old tests (width 96), {R128['arms'][R128['best_wide']]['paired_median_ratio']:.2f} against {R128['arms'][R128['best_old']]['paired_median_ratio']:.2f} (width 128).")
w(f"- **Other candidates that did not explain it, as far as measured:** tightening the compression tolerance from $10^{{-6}}$ to $10^{{-8}}$ changes the median "
  f"error by at most {100 * max(R96['truncation_max_change'], R128['truncation_max_change']):.2f}%; at the output times the bank contains approximations "
  f"{R96['floor']['paired_median_ratio']['old_s20_i3']:.1f} / {R128['floor']['paired_median_ratio']['old_s20_i3']:.1f} times more accurate than the span solution "
  f"(paired median, old tests, 20 steps; representation between output times is untested); and at width 96 on $96^3$, with the relative-capture fallback, "
  f"the ratio stays at {A['mesh96']['arms'][A['mesh96']['best_wide']]['paired_median_ratio']:.2f}.")
w('- **What is known (old tests, framewise medians):** the excess error is present at the first evolved output and more time steps do not reduce it '
  'there, although later errors decrease; global centroid alignment changes the error little and most of it is coefficient drift. These diagnostics '
  'do not separate local displacement of features from deformation.')
w('- **For the paper:** the head stays the model for this family; the earlier suspected cause (unseen bank content) is replaced by this measured negative.')
w('')
w('## 1. Where the unseen part of the bank lies (runs w1)')
w('')
table(['width', 'tests up to $|k_i|\\le 21$ (count)', 'least-seen function, seen', 'tests up to $|k_i|\\le 31$ (count)', 'least-seen function, seen',
       'rule count $M$', 'unseen part, per band 22–31'],
      [[r_, A['ranks'][r_]['energy']['old_complete_tests'], P(A['ranks'][r_]['energy']['old_min_capture'], 2), A['ranks'][r_]['energy']['wide_complete_tests'],
        P(A['ranks'][r_]['energy']['wide_min_capture'], 2), A['ranks'][r_]['energy']['M_rule_wide'],
        f"{P(A['ranks'][r_]['energy']['unseen_band_min'], 1)}–{P(A['ranks'][r_]['energy']['unseen_band_max'], 1)}"] for r_ in ('96', '128')])
w('## 2. The rule span on the wide tests (runs w2)')
w('')
w('Errors are the largest over the five evolved output frames, relative to $\\|u_0\\|$; ratios are paired medians over cases against the frozen head; '
  'times are warm full calls in the same job. "Sweep gap" is the largest field change when the solver sweeps are doubled.')
w('')
for r_ in ('96', '128'):
    R = A['ranks'][r_]
    w(f'**Width {r_}** (control errors reproduce the 2026-12-03 runs to {max(R["controls_max_relative"].values()):.0e} relative; rows {R["rows"]["old"]} old, {R["rows"]["wide"]} wide)')
    w('')
    table(['arm', 'tests $M$', 'median error', 'largest error', 'median ratio to head', 'largest-error ratio', 'time ratio', 'sweep gap'],
          [[k, a['cfg'].get('M', '—'), P(a['median']), P(a['worst']), f"{a['paired_median_ratio']:.2f}", f"{a['worst_ratio']:.2f}", f"{a['time_ratio']:.2f}",
            f"{a['sweep_gap']:.1e}" if a['sweep_gap'] is not None else '—'] for k, a in R['arms'].items()])
w('## 3. Compression, best fit and visibility (runs w3)')
w('')
table(['width', 'rows at $10^{-6}$ / $10^{-8}$ / $10^{-10}$', 'largest change of median error', 'best-fit median / largest', 'span ÷ best fit', 'head ÷ best fit',
       '$\\sigma_{\\min}/\\sigma_{\\max}$ old tests', 'same, wide tests'],
      [[r_, ' / '.join(str(v) for v in A['ranks'][r_]['rows']['wide_by_tol'].values()), P(A['ranks'][r_]['truncation_max_change'], 1),
        f"{P(A['ranks'][r_]['floor']['median'])} / {P(A['ranks'][r_]['floor']['worst'])}", f"{A['ranks'][r_]['floor']['paired_median_ratio']['old_s20_i3']:.2f}",
        f"{A['ranks'][r_]['floor']['paired_median_ratio']['head_frozen']:.2f}", f"{A['ranks'][r_]['visibility']['old']['median_ratio']:.2f}",
        f"{A['ranks'][r_]['visibility']['wide1e-08']['median_ratio']:.2f}"] for r_ in ('96', '128')])
w('## 4. When and how the span leaves its best fit (runs w4, old tests)')
w('')
w('Median over cases at each output time ($t=0,0.04,\\dots,0.2$), in % of $\\|u_0\\|$. "Aligned" is the error after translating the prediction so its '
  'energy centroid matches the reference; "in-bank drift" is the distance between the bank coefficients of prediction and reference, each centred on its own centroid.')
w('')
for r_ in ('96', '128'):
    T_ = A['ranks'][r_]['trace']
    w(f'**Width {r_}**'); w('')
    table(['arm', 'error', 'aligned error', 'in-bank drift', 'centroid displacement (domain lengths)'],
          [[k, ' '.join(f'{100 * x:.3f}' for x in v['error']), ' '.join(f'{100 * x:.3f}' for x in v['aligned_error']),
            ' '.join(f'{100 * x:.3f}' for x in v['in_bank_drift']), f"{max(v['displacement']):.1e} (max over times)"] for k, v in T_.items()])
w('## 5. A finer mesh (run w5, width 96 on $96^3$)')
w('')
m5 = A['mesh96']
table(['arm', 'median error', 'largest error', 'median ratio to head', 'time ratio'],
      [[k, P(a['median']), P(a['worst']), f"{a['paired_median_ratio']:.2f}", f"{a['time_ratio']:.2f}"] for k, a in m5['arms'].items()])
w(f"Best fit at $96^3$: median {P(m5['floor']['median'])}. Tests up to wavenumber 31 see at least {P(m5['energy']['min_capture'], 1)} of every function here (registered fallback).")
w('')
w('## What was wrong or retracted')
w('')
w('- The registered hypothesis (unseen bank content at wavenumbers 22–31 causes the gap) is not supported: the enlarged tests do not reduce the gap (sections 1–2). It was also the paper\'s stated suspected cause.')
w('- A second explanation, that the $64^3$ mesh under-resolves this family, was offered to the user before its test and is not supported by section 5 (one width, relative-capture fallback).')
w('- The first local smoke test used a non-divergence-free test bank; corrected before any cluster run.')
w('')
w('## Limits and open questions')
w('')
w('- Development cases only, one trained bank and head per width, horizon 0.2. Timings are warm full calls in one job, not a cost study.')
w('- Untested idea: the bank is a POD of snapshots at the six output times only, so states inside the first interval may be poorly represented. Testing it needs references with dense output in that interval.')
w(f"- Jobs: {', '.join(f'{k} {v['job']}' for k, v in A['jobs'].items())}; {A['gpu_seconds']} allocated GPU-seconds, all COMPLETED with `jax_backend=gpu`.")
w('')
w('## Glossary')
w('')
table(['term', 'meaning'], [
    ['bank', 'a fixed set of spatial functions; here the POD basis of the harder family on one mesh, of width 96 or 128.'],
    ['span', 'all weighted sums of the bank functions; the solver finds every weight.'],
    ['head', 'a small trained network mapping 8 numbers to the bank weights; the solver finds the 8 numbers.'],
    ['tests, $M$', 'smooth divergence-free Fourier waves against which the equations are checked; $M$ is how many.'],
    ['old / wide tests', 'Fourier waves with every wavenumber component at most 21 (the benchmark) / at most 31 (the mesh limit at $64^3$).'],
    ['seen fraction', 'share of a bank function\'s squared norm captured by the tests.'],
    ['rule, rule count', 'the smallest $M$ for which every bank function is seen to 98%; "registered fallback" means 98% of what all tests see.'],
    ['compression, rows', 'replacing the many tested equations by an orthonormal basis of the space they span, computed offline; rows is its size.'],
    ['best fit, projection floor', 'the closest field the bank can produce to the reference at each time; no solver can do better.'],
    ['in-bank drift', 'distance between the solver\'s bank weights and the best-fit weights.'],
    ['visibility $\\sigma_{\\min}/\\sigma_{\\max}$', 'ratio of the smallest to largest singular value of the tested Jacobian on the span at the initial state; small means some directions are barely checked.'],
    ['paired median ratio', 'median over cases of (span error ÷ head error) on the same case.'],
    ['largest-error ratio', 'largest span error over the cases ÷ largest head error over the cases.'],
    ['sweep gap', 'how much the fields change when the fixed number of solver sweeps per step is doubled; small means converged.'],
    ['development cases', 'cases used to make every choice; no held-out cases were run here.'],
])
OUT.write_text('\n'.join(L) + '\n')
print('wrote', OUT)
