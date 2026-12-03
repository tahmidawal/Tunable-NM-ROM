"""Generate reports/2026-12-03-unified-model-confirmation.md from the confirmation lane's JSON.

`--refresh` copies analysis/c_aggregates.json, the protocol and the reviews from
worktrees/2026-12-03-unified-confirm/experiments/unified-head-span/ into the assets folder. No number is typed by hand.
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / '2026-12-03-unified-model-confirmation-assets'
LANE = ROOT.parent / 'worktrees/2026-12-03-unified-confirm/experiments/unified-head-span'
OUT = ROOT / '2026-12-03-unified-model-confirmation.md'
if '--refresh' in sys.argv:
    ASSETS.mkdir(exist_ok=True)
    for f in ('analysis/c_aggregates.json', 'CONFIRM-PROTOCOL.md', 'FROZEN-R2.md'):
        shutil.copy(LANE / f, ASSETS / Path(f).name)
    for f in sorted((LANE / 'reviews').glob('codex-c*.md')):
        shutil.copy(f, ASSETS / f.name)
A = json.loads((ASSETS / 'c_aggregates.json').read_text())
r3 = lambda x: f'{x:.3f}'
pct = lambda x: f'{100 * x:.3f}%'
L = []; w = L.append


def table(head, rows):
    w('| ' + ' | '.join(head) + ' |'); w('|' + '---|' * len(head))
    for r in rows:
        w('| ' + ' | '.join(str(x) for x in r) + ' |')


i1, i3, i5, i6, i7 = A['item1'], A['item3'], A['item5'], A['item6'], A['item7']
u3 = i3['unified']
w('# Confirmation experiments for the unified span model (energy-rule test space)')
w('')
w('Follow-up to `reports/2026-12-02-unified-span-energy-rule.md`: the seven checks proposed for it, run with the model '
  'frozen (no change after 2026-12-02). Development cases for every choice; fresh, never-used seeds for held-out runs; '
  'protocol committed before each run except item 5, whose configs but not protocol text preceded it (`CONFIRM-PROTOCOL.md` in the assets). **Numbers are final**; every table is generated '
  'by `reports/2026-12-03-unified-model-confirmation.py`. Lane `exp/2026-12-03-unified-confirm`.')
w('')
w('## Summary')
w('')
b3 = i3['bar']
w(f"1. **The head is the better Navier–Stokes variant on the fresh cohort too.** The paper's 584-test span is "
  f"{r3(i1['paper_span']['median_ratio'])}× the head in median there; the comparator of the held-out verdict stands.")
th = A['item2_ns']
w(f"2. **The 98% threshold is not knife-edge.** Navier–Stokes from 95% to 99.5% (M {min(v['M'] for v in th.values())}–"
  f"{max(v['M'] for v in th.values())}): median ratio {min(v['median_ratio'] for v in th.values()):.3f}–"
  f"{max(v['median_ratio'] for v in th.values()):.3f}, worst {min(v['worst_ratio'] for v in th.values()):.3f}–"
  f"{max(v['worst_ratio'] for v in th.values()):.3f}. Burgers: median and worst-case ratios to the paper's span are 1.000 at every "
  f"threshold (they are set by t=0), while individual cases improve (down to {min(v['min_case_ratio'] for v in A['item2_burgers'].values()):.3f}×; "
  f"evolved-error median ratio {min(v['evolved_median_ratio'] for v in A['item2_burgers'].values()):.3f}–{max(v['evolved_median_ratio'] for v in A['item2_burgers'].values()):.3f}).")
w(f"3. **Second fresh Navier–Stokes cohort (64 cases): the registered bar passes again** — median {r3(u3['median_ratio'])}, "
  f"worst-case ratio {r3(u3['worst_ratio'])}, time {u3['time_ratio']:.2f}×, gates {u3['gates']}/{u3['cases']}. Per-case ratios: "
  f"90th percentile {r3(u3['p90_ratio'])}, largest {r3(u3['max_case_ratio'])}.")
h4 = A['item4'].get('r96')
if h4:
    a = h4['arms']; best = min((k for k in a if k.startswith('rule')), key=lambda k: a[k]['median'])
    w(f"4. **Harder Navier–Stokes family: the rule cuts the span's error by an order of magnitude but does not reach the head.** "
      f"Width 96: span {pct(a['span_frozen']['median'])} → {pct(a[best]['median'])} median ({pct(a['span_frozen']['worst'])} → "
      f"{pct(a[best]['worst'])} worst) against the head's {pct(a['head_frozen']['median'])} / {pct(a['head_frozen']['worst'])}; paired median "
      f"ratio to the head {a[best]['paired_median_ratio_to_head']:.2f}. The complete dealiased test space sees only "
      f"{pct(h4['energy']['min_capture_complete'])} of the least visible bank function, so the 98% rule cannot be met and the registered "
      "fallback was used; that this invisible content causes the remaining gap is an interpretation, not tested by a control. "
      "No held-out run (development misses the bar).")
    h8 = A['item4'].get('r128')
    if h8 and not h8.get('incomplete'):
        a8 = h8['arms']; b8 = min((k for k in a8 if k.startswith('rule')), key=lambda k: a8[k]['median'])
        w(f"   Width 128: span {pct(a8['span_frozen']['median'])} → {pct(a8[b8]['median'])} median ({pct(a8['span_frozen']['worst'])} → "
          f"{pct(a8[b8]['worst'])} worst) against the head's {pct(a8['head_frozen']['median'])} / {pct(a8['head_frozen']['worst'])}; "
          f"paired median ratio {a8[b8]['paired_median_ratio_to_head']:.2f}; least visible function {pct(h8['energy']['min_capture_complete'])} in the complete test space.")
w(f"5. **Reduced solve size, iterations and accuracy are mesh-insensitive over 64³–128³** (runtime constancy is not shown: the 128³ run used a different GPU). The rule picks M = {i5['64']['M']} / {i5['96']['M']} / {i5['128']['M']} and "
  f"{i5['64']['rows']} / {i5['96']['rows']} / {i5['128']['rows']} compressed rows at 64³ / 96³ / 128³; iterations "
  f"{i5['64']['arms']['span_trunc1e-06']['iterations']:.0f} / {i5['96']['arms']['span_trunc1e-06']['iterations']:.0f} / "
  f"{i5['128']['arms']['span_trunc1e-06']['iterations']:.0f}; error {i5['64']['arms']['span_trunc1e-06']['median_error']:.3e} / "
  f"{i5['96']['arms']['span_trunc1e-06']['median_error']:.3e} / {i5['128']['arms']['span_trunc1e-06']['median_error']:.3e}.")
t6 = i6['targets']
w(f"6. **Complete-query cost (the paper's §7 harness):** the unified span takes {t6['span_rule_c']['median_ms']:.1f} ms against the head's "
  f"{t6['learned_head']['median_ms']:.1f} ms, at {pct(t6['span_rule_c']['median_error'])} against {pct(t6['learned_head']['median_error'])} median error; "
  f"like the head it beats the same-mesh solver ({t6['span_rule_c']['comparisons']['same_mesh_classical']['comparator_over_target']:.2f}×) and loses to the "
  f"best coarse-mesh solver ({t6['span_rule_c']['comparisons']['any_mesh_classical']['comparator_over_target']:.2f}×).")
d7, h7 = i7['dev'], i7['heldout']
txt = (f"7. **Burgers 3D:** the rule asks for {i7['energy']['M_rule']} tests instead of {i7['energy']['M_paper']}; on development the worst error "
       f"falls to {r3(d7['worst_ratio'])}× the paper's span (median {r3(d7['median_ratio'])}×)")
if h7:
    txt += f"; on {h7['cases']} fresh held-out cases {r3(h7['worst_ratio'])}× worst, {r3(h7['median_ratio'])}× median"
w(txt + '. The cylinder benchmark already uses the span by Galerkin projection with no tests, so the rule does not apply there.')
w('')
w('## 1. Navier–Stokes comparator on the first fresh cohort')
w('')
table(['arm', 'cases', 'median error', 'median ratio to head', 'worst-case ratio', 'time ratio', 'gates'],
      [[n, v['cases'], pct(v['median_error']), r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}", f"{v['gates']}/{v['cases']}"]
       for n, v in (("paper's span, 584 tests", i1['paper_span']), ('unified span (frozen)', i1['unified']))])
w('')
w('## 2. Threshold sensitivity (development)')
w('')
table(['threshold', 'tests M', 'rows', 'median ratio to head', 'worst-case ratio', 'time ratio', 'gates'],
      [[k, v['M'], v['rows'], r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}", f"{v['gates']}/{v['cases']}"]
       for k, v in sorted(th.items())])
w('')
table(['Burgers threshold', 'tests M', 'median ratio to paper span', 'worst-case ratio', 'time ratio', 'gates'],
      [[k, v['M'], r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}", f"{v['gates']}/{v['cases']}"]
       for k, v in sorted(A['item2_burgers'].items())])
w('')
w('## 3. Second fresh Navier–Stokes cohort (seed 2026120301, 64 cases, run once)')
w('')
table(['arm', 'median error', 'median ratio', '90th percentile ratio', 'largest case ratio', 'worst-case ratio', 'time ratio', 'gates'],
      [[n, pct(v['median_error']), r3(v['median_ratio']), r3(v['p90_ratio']), r3(v['max_case_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}", f"{v['gates']}/{v['cases']}"]
       for n, v in (("paper's span, 584 tests", i3['paper_span']), ('unified span', u3))])
w('')
w(f"Registered bar: S1 {b3['S1']}, S2 {b3['S2']}, S3 {b3['S3']}, S4 {b3['S4']}. S2 is the ratio of the cohort's worst errors; "
  "individual cases reach the largest ratio shown.")
w('')
w('## 4. Harder Navier–Stokes family (development, 64³)')
w('')
for k, v in A['item4'].items():
    if v.get('incomplete'):
        w(f'Width {k[1:]}: run incomplete.'); continue
    e = v['energy']
    w(f"**Width {k[1:]}** ({v['cases']} cases). Test space: complete {e['complete_tests']} tests see at least {pct(e['min_capture_complete'])} "
      f"(median {pct(e['median_capture_complete'])}) of each bank function; the paper's 2336 see {pct(e['min_capture_2336'])}. Rule basis: "
      f"{e['rule_basis']}, M = {e['M_rule']}, compressed to {v['offline']['rows']} rows offline.")
    w('')
    table(['arm', 'steps × sweeps', 'worst error', 'median error', 'warm full call (ms)', 'gap to more sweeps'],
          [[n, f"{x['cfg'].get('steps')} × {x['cfg'].get('iters')}", pct(x['worst']), pct(x['median']), f"{x['ms']:.1f}",
            f"{x['gap']['max']:.1e}" if x.get('gap') else '—'] for n, x in x_sorted] if (x_sorted := sorted(v['arms'].items())) else [])
    w('')
w('## 5. Mesh dependence (8 development cases)')
w('')
table(['mesh', 'GPU', 'tests M', 'rows', 'span error', 'span ms', 'span iterations', 'head error', 'head ms', 'span ÷ head time (same job)', 'gates'],
      [[f'{m}³', v['gpu'].split(',')[0], v['M'], v['rows'], f"{v['arms']['span_trunc1e-06']['median_error']:.3e}", f"{v['arms']['span_trunc1e-06']['ms']:.1f}",
        f"{v['arms']['span_trunc1e-06']['iterations']:.0f}", f"{v['arms']['head_584']['median_error']:.3e}", f"{v['arms']['head_584']['ms']:.1f}",
        f"{v['span_over_head_time']:.2f}", f"{v['arms']['span_trunc1e-06']['gates']}/{v['cases']}"] for m, v in i5.items()])
w('')
w('Times on different GPU types are not comparable across rows; iterations, rows and the same-job ratio are. '
  + A['item5_invalid_first_128'] + '.')
w('')
w('## 6. Complete-query cost (paper §7 harness, development, L40S)')
w('')
rows = []
for t, v in t6.items():
    c = v['comparisons']
    rows.append([t, f"{v['median_ms']:.1f}", pct(v['median_error']), pct(v['worst_error'])]
                + [f"{c[g]['comparator']} ({c[g]['comparator_over_target']:.2f}×)" for g in ('pod', 'same_mesh_classical', 'any_mesh_classical')])
table(['target', 'median complete query (ms)', 'median error', 'worst error', 'matched POD (ratio)', 'matched same-mesh solver (ratio)', 'matched any-mesh solver (ratio)'], rows)
w('')
w('Ratios above one favour the target. The energy-rule operators and compression are offline setup (' +
  '; '.join(f"{s['phase']}: {s['wall_seconds']:.0f} s" for s in i6['offline']) + '; the first phase is nested inside the '
  'second timer, so these are not additive).')
w('')
w('## 7. Cylinder and Burgers 3D')
w('')
w('Cylinder: ' + i7['cylinder'] + '.')
w('')
rows = [['development', d7['cases'], pct(d7['paper']['worst']), pct(d7['rule']['worst']), r3(d7['worst_ratio']), r3(d7['median_ratio']), r3(d7['evolved_median_ratio']), f"{d7['time_ratio']:.2f}", d7['all_stationary']]]
if h7:
    rows.append(['held-out (seed 2026120302)', h7['cases'], pct(h7['paper']['worst']), pct(h7['rule']['worst']), r3(h7['worst_ratio']), r3(h7['median_ratio']), r3(h7['evolved_median_ratio']), f"{h7['time_ratio']:.2f}", h7['all_stationary']])
table(['Burgers 3D (65³, R′=512)', 'cases', "paper's span worst", 'rule span worst', 'worst ratio', 'median ratio', 'evolved median ratio', 'time ratio', 'all steps stationary'], rows)
w('')
w(f"Tests: paper {i7['energy']['M_paper']} (least visible function {pct(i7['energy']['min_capture_paper'])}), rule {i7['energy']['M_rule']} "
  f"({pct(i7['energy']['min_capture_rule'])}). Both arms evaluate advection at every node (an accuracy instrument, not the paper's fast rule), "
  'so the time ratio compares like with like but is not a production cost.')
w('')
w('## What failed or was corrected')
w('')
w('- The first 128³ mesh run reused the 64³ head without rescaling its output to the mesh-dependent bank scaling; its head arm is '
  'invalid and was rerun with the correction (span arms unaffected).')
w('- The harder-family width-128 run ran out of GPU memory on an A100 and was rerun on an H200.')
w('- Harder family: the 98% rule is unreachable because the dealiased test space cannot see the bank\'s high-wavenumber content; '
  'the registered fallback was used and the result still misses the bar.')
w('- Independent Codex review (`codex-confirm-review.md` in the assets) confirmed that every number reproduces and the scaling '
  'fix is correct, and found wording corrected here: Burgers "identical", "mesh-independent", the harder-family cause and ratio, '
  'and overlapping offline timers. It also notes, disclosed here: the timing repetitions of items 4 and 7 were not kept (their '
  'times are descriptive; Burgers 3D timed the arms in fixed order); item 5\'s protocol text was written after its run (its '
  'configs were committed before); the successful harder-family logs contain allocator out-of-memory warnings; and the '
  'harder-family run loads its bank, heads and references from cluster paths without recording their hashes.')
w('')
w('## What this means for the paper')
w('')
w('- On the original Navier–Stokes family and on Burgers (2D and 3D) the unified span is supported by three fresh cohorts, a '
  'threshold sweep, a mesh sweep and the complete-query cost study.')
w('- On the harder Navier–Stokes family it is not: the head is 2.0–2.8× more accurate in median. A paper that presents the span as '
  'the single model must state this limit and its likely cause (bank content beyond the dealiased test space, not isolated by a '
  'control). The head remains the better choice there.')
w('')
w('## Budget')
w('')
w(f"All three rounds: {A['ledger']['jobs_all_rounds']} jobs, {A['ledger']['gpu_hours_all_rounds']:.2f} GPU-hours of 300.")
w('')
w('## Glossary')
w('')
w('| term | meaning |'); w('|---|---|')
for a, b in [('head', 'small trained network mapping 8 latent numbers to bank weights (Navier–Stokes).'),
             ('span', 'all weighted sums of the bank functions; one unknown per function.'),
             ('unified span / energy-rule span', 'the span tested against enough smooth tests to see ≥98% of every bank function, residual compressed offline.'),
             ('tests M, rows', 'number of smooth test functions; rows = size of the compressed residual actually solved.'),
             ('energy seen / capture', 'fraction of a bank function\'s squared norm captured by the tests.'),
             ('registered fallback', 'when 98% is unreachable, use 98% of the energy the complete test space can capture.'),
             ('median / worst-case ratio', 'median of per-case error ratios / ratio of the cohort\'s worst errors.'),
             ('90th percentile, largest case ratio', 'distribution of per-case error ratios.'),
             ('gates', 'stationarity at both tolerances, refinement agreement, finite-difference Jacobian check, compiled = host solve, reference refinement, initial fit.'),
             ('S1–S4', 'registered bar: median ≤ 1.10, worst ≤ 1.10, time ≤ 1.5, all gates.'),
             ('complete query', 'input transfer, frame, projection or initial fit, solve, six output fields, output transfer.'),
             ('harder family', 'the paper\'s narrower-vortex, lower-viscosity Navier–Stokes benchmark with per-mesh POD banks.'),
             ('development / held-out', 'cases used for choices / fresh cases run once after settings were fixed.')]:
    w(f'| {a} | {b} |')
OUT.write_text('\n'.join(L) + '\n'); print('wrote', OUT)
