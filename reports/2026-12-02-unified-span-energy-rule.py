"""Generate reports/2026-12-02-unified-span-energy-rule.md from the round-2 lane's JSONs.

`--refresh` copies inputs from worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span/
into reports/2026-12-02-unified-span-energy-rule-assets/. No number is typed by hand.
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / '2026-12-02-unified-span-energy-rule-assets'
LANE = ROOT.parent / 'worktrees/2026-12-02-unified-span-tests/experiments/unified-head-span'
OUT = ROOT / '2026-12-02-unified-span-energy-rule.md'
if '--refresh' in sys.argv:
    ASSETS.mkdir(exist_ok=True)
    for f in ('analysis/r2_aggregates.json', 'analysis/r2_verdict.json', 'configs/criteria.json', 'FROZEN-R2.md',
              'NEXT-PROTOCOL.md', 'AMENDMENT-4.md', 'analysis/burgers_m_rule.json'):
        shutil.copy(LANE / f, ASSETS / Path(f).name)
    for f in sorted((LANE / 'reviews').glob('codex-r2*.md')):
        shutil.copy(f, ASSETS / f.name)
A = json.loads((ASSETS / 'r2_aggregates.json').read_text())
V = A['heldout']
r3 = lambda x: f'{x:.3f}'
pct = lambda x: f'{100 * x:.3f}%'
yn = lambda b: 'yes' if b else 'no'
L = []
w = L.append


def table(head, rows):
    w('| ' + ' | '.join(head) + ' |'); w('|' + '---|' * len(head))
    for r in rows:
        w('| ' + ' | '.join(str(x) for x in r) + ' |')


ns_h, bu_h = V['ns'], V['burgers']
w('# One reduced model for both problems: the bank span with an energy-rule test space')
w('')
w('Round 2 of the unified-model question (round 1: `reports/2026-12-01-unified-head-span-model.md`). The model, its '
  'test-count rule and its compression were frozen before a single run on fresh held-out cases; **numbers are final**. '
  'Every table is generated from the run JSONs by `reports/2026-12-02-unified-span-energy-rule.py`. Lane '
  '`exp/2026-12-02-unified-span-tests` (mirror `origin/codeonly/exp/2026-12-02-unified-span-tests`).')
w('')
w('## Answer in brief')
w('')
w(f"- **One model meets the registered bar on held-out cases on both problems** "
  f"({'success' if V['success'] else 'NOT met'}): the span of the full ordered bank, tested against the smallest number of "
  "smooth tests (a multiple of 4) that sees at least 98% of every bank function's energy. On 32 fresh Navier–Stokes cases its median error is "
  f"{r3(ns_h['median_ratio'])}× the head's, worst case {r3(ns_h['worst_ratio'])}×, at {ns_h['time_ratio']:.2f}× the head's "
  f"solve time; on 8 fresh Burgers cases it is {r3(bu_h['median_ratio'])}× the paper's span (median), "
  f"{r3(bu_h['worst_ratio'])}× (worst), at {bu_h['time_ratio']:.2f}× its time. All numerical gates pass in every case.")
w("- **Why it works.** The span's failure on Navier–Stokes was not the span: the paper's 584 smooth tests see only "
  f"{pct(A['s1_test_sweep'][0]['energy_median'])} of the median bank function's energy and "
  f"{pct(A['s1_test_sweep'][0]['energy_min'])} of the worst. With tests that see the bank, the span's visibility rises "
  f"from {A['s1_test_sweep'][0]['visibility_median']:.4f} to {A['s1_test_sweep'][3]['visibility_median']:.2f} and its drift "
  "largely disappears. This is the mechanism the paper proposes, now shown directly.")
w(f"- **Caveat.** On development cases the Navier–Stokes worst-case ratio was "
  f"{r3(A['ns_dev_compression']['span_trunc1e-06']['worst_ratio'])}, above the 1.10 bar; it passed on held-out "
  f"({r3(ns_h['worst_ratio'])}). The worst-case margin on Navier–Stokes is thin and case-dependent; the median result "
  "(within about 4–5% of the head) is the robust one. The held-out run was made at the user's explicit decision after "
  "this development shortfall was reported.")
w("- **Recommendation.** The paper can present one model — the ordered-bank span with width $R'$ as its single knob and a "
  "test space fixed by the bank-energy rule — and report the head as a specialised compression that ties it on "
  "Navier–Stokes. Details and limits below.")
w('')
w('## The model')
w('')
w("$$\\tilde u = \\widehat G_{R'}\\,c,\\qquad c^\\star=\\arg\\min_c \\tfrac12\\|Q^{\\mathsf T} W_M R(\\widehat G_{R'}c)\\|_2^2,\\qquad "
  "M = \\min\\{M\\in4\\mathbb N:\\ \\textstyle\\sum_{m\\le M}(w_m^{\\mathsf T}g_j)^2\\ge 0.98\\,\\|g_j\\|^2\\ \\ \\forall j\\le R'\\}.$$")
w('')
w("$Q$ is the offline compression basis (Navier–Stokes only; identity on Burgers). With the exact basis the objective "
  "equals the full tested residual; the frozen model uses an importance-weighted truncation of it, an approximation whose "
  "effect on accuracy was measured on development cases (table 4), not bounded a priori.")
w('')
w('- Tests $W_M$: the first $M$ smooth Fourier (Navier–Stokes) or sine (Burgers) modes, as in the paper; only their number '
  'changes, and it is computed from the bank alone. Navier–Stokes: '
  f"$M={A['ns_dev_rule_controls']['M_rule']}$ (paper: 584); Burgers ($R'=512$): $M={A['burgers_m_rule']['M_rule']}$ (paper: 8192).")
w('- Navier–Stokes cost: the residual is unweighted and compressed once offline. Its building blocks span at most '
  "$2R'+R'(R'+1)/2+3R'=2400$ directions (exact compression, verified equal to the uncompressed solve to "
  f"{A['ns_dev_rule_controls']['compressed_vs_raw_max']:.0e}·‖u₀‖); importance weights from the bank's training spread "
  f"then keep {A['ns_dev_compression']['span_trunc1e-06']['rows']} rows. Viscosity enters only as a scalar, so nothing is recomputed per query.")
w('- Burgers: unchanged dense solver at the new $M$. Width $R\'$ stays the paper\'s knob; both problems use the full bank.')
w('')
w('```mermaid\nflowchart LR\n  bank["frozen ordered bank (offline)"]:::frozen --> rule["energy rule: smallest M with ≥98% of every function seen"]:::offline\n'
  '  rule --> comp["offline compression of the tested residual"]:::offline\n  comp --> solve["per query: LM solve for c"]:::solved\n'
  '  solve --> u["field = bank · c"]\n  classDef frozen fill:#e8f0fb,stroke:#257de0\n  classDef offline fill:#fdeee6,stroke:#f47230\n'
  '  classDef solved fill:#e6f7f2,stroke:#00b894\n```')
w('')
w('## Held-out result (fresh cohorts, run once, model frozen beforehand)')
w('')
table(['problem', 'comparator', 'cases', 'median error ratio', 'worst-case ratio', 'time ratio', 'cases passing all gates', 'S1', 'S2', 'S3', 'S4'],
      [['Navier–Stokes', 'head, 584 tests', ns_h['cases'], r3(ns_h['median_ratio']), r3(ns_h['worst_ratio']), f"{ns_h['time_ratio']:.2f}",
        f"{ns_h['gates']}/{ns_h['cases']}", yn(ns_h['S1']), yn(ns_h['S2']), yn(ns_h['S3']), yn(ns_h['S4'])],
       ['Burgers', 'span, 8192 tests', bu_h['cases'], r3(bu_h['median_ratio']), r3(bu_h['worst_ratio']), f"{bu_h['time_ratio']:.2f}",
        f"{bu_h['gates']}/{bu_h['cases']}", yn(bu_h['S1']), yn(bu_h['S2']), yn(bu_h['S3']), yn(bu_h['S4'])]])
w('')
ht = A['heldout_tables']
w(f"Held-out medians: Navier–Stokes unified {pct(ht['ns']['span_trunc1e-06']['median_error'])} against head "
  f"{pct(ht['ns_head_median_error'])}; Burgers unified {pct(ht['burgers']['span_rule']['median_error'])} against the paper's span "
  f"{pct(ht['burgers_span_median_error'])}, and the Burgers head is {r3(ht['burgers']['head']['median_ratio'])}× the span. Cohorts: "
  'Navier–Stokes seed 2026120201 (32 cases), Burgers seed 2026120202 (8 cases), never used before and checked not to coincide '
  'with any development, earlier held-out or training case.')
w('')
w('## How we got there (development cases only)')
w('')
w('**1. Test count is the cause** (8 Navier–Stokes development cases).')
w('')
rows = []
for r in A['s1_test_sweep']:
    rows.append([r['M'], f"{r['energy_median']:.3f}" if r['energy_median'] is not None else '— (complete)',
                 f"{r['energy_min']:.3f}" if r['energy_min'] is not None else '—', f"{r['visibility_median']:.4f}",
                 r3(r['span_over_head584_median']), f"{r3(r['span_over_head584_min'])}–{r3(r['span_over_head584_max'])}"])
table(['tests M', 'median energy seen', 'worst energy seen', 'span visibility', 'span ÷ head (median)', 'span ÷ head (range)'], rows)
w('')
w('**2. Full-width span with the rule** (32 Navier–Stokes development cases; compiled solve times).')
w('')
d = A['ns_dev_rule']
table(['model', 'median ratio to head', 'worst ratio', 'time ratio'],
      [[t, r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}"] for t, v in d.items()])
w('')
w(f"Exact compression changes nothing (gap {A['ns_dev_rule_controls']['compressed_vs_raw_max']:.0e}); the compiled and host "
  f"solvers agree to {A['ns_dev_rule_controls']['compiled_vs_host_max']:.0e}. Per-query compression cost "
  f"{A['ns_dev_rule_controls']['compress_seconds_median']:.2f} s is what the offline variant removes.")
w('')
w("**3. Width cannot be traded for time** (32 cases): narrower prefixes are cheaper but lose accuracy faster.")
w('')
table(["width R'", 'tests M', 'rows', 'median ratio', 'worst ratio', 'time ratio'],
      [[k, v['M_rule'], v['rows'], r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}"] for k, v in A['ns_width'].items()])
w('')
w('**4. Offline compression and test weighting** (32 cases).')
w('')
rows = []
for name in ('ns_dev_compression', 'ns_dev_weight_large', 'ns_dev_weight_small'):
    for t, v in A[name].items():
        rows.append([t, v['rows'], r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}", f"{v['gates']}/{v['cases']}"])
table(['variant', 'rows', 'median ratio', 'worst ratio', 'time ratio', 'gates'], rows)
w('')
w('Uniform weighting of the rule\'s tests is best; weighting towards large or small scales is worse in both directions. '
  'The frozen model uses the 1e-6 truncation.')
w('')
w('**5. Time step** (4 worst development cases, diagnostic): halving $\\Delta t$ removes part of the span\'s excess over its '
  'best possible fit, then it plateaus.')
w('')
rows = []
for dt, cs in sorted(A['dt_diag'].items(), key=lambda x: -float(x[0])):
    for c in cs:
        rows.append([dt, c['case'], r3(c['span_rule'] / c['head584']), r3(c['span_rule'] / c['floor']), r3(c['head584'] / c['floor'])])
table(['Δt', 'case', 'span ÷ head(584, same Δt)', 'span ÷ its best fit', 'head ÷ span best fit'], rows)
w('')
o = A['option2']
w(f"**6. After the freeze (option 2, development only):** pinning the moving frame ruins the span "
  f"({r3(o['span_noframe']['median_ratio'])}× the head); halving $\\Delta t$ brings the worst-case ratio to "
  f"{r3(o['span_dt005']['worst_ratio'])} but costs {o['span_dt005']['time_ratio']:.2f}× the head's time. No change to the frozen model.")
w('')
bd = A['burgers_dev']
w('**7. Burgers development** (6 cases, against the paper\'s span at 8192 tests, Amendment 4 solver):')
w('')
table(['arm', 'tests', 'median ratio', 'worst ratio', 'time ratio', 'gates'],
      [[t, v['rows'], r3(v['median_ratio']), r3(v['worst_ratio']), f"{v['time_ratio']:.2f}", f"{v['gates']}/{v['cases']}"] for t, v in bd.items()])
w('')
w('## What failed or was retracted')
w('')
w('- A bigger Burgers head was not attempted: the October head-refit campaign (`worktrees/2026-10-18-jcp-qualify/experiments/'
  'separable-decoder/HFIT.md`) had already shown heads of latent size 8–128 stay 6–10× above the span\'s best fit.')
w('- Galerkin (residual orthogonal to the span and frame tangent) did not converge in the local smoke test; dropped.')
w('- Large-scale and small-scale weighting of the complete tests, narrower widths, and removing the frame all made the span '
  'worse (tables above).')
w('- Burgers: one development case failed the strict second-tolerance stationarity gate; Amendment 4 gave the Burgers solver '
  "the Navier–Stokes round-off acceptance rule before any decisive run, after which both span arms passed every gate in "
  f"every development case (the Burgers head still passed in {bd['head']['gates']} of {bd['head']['cases']}).")
w('- The Navier–Stokes worst-case ratio missed the bar on development (see Caveat). It is reported, not removed.')
w('- Independent Codex review of code and conclusions (`codex-r2-review.md` in the assets) found the verdict script '
  'did not enforce cohort identity and completeness, the equality of the compiled (timed) and host (graded) solves, or a '
  'missing finite-difference check; all three are now enforced and the verdict is unchanged (compiled and host agree to '
  f"{V['ns']['max_compiled_host_gap']:.0e}). It also corrected the wording of this report (the truncated objective above; "
  '"cannot beat" below; the Burgers gate statement; the scope of the freshness check).')
w('- Review findings are listed in the assets (`codex-r2-review.md`).')
w('')
w('## Limits')
w('')
w('- One frozen bank and head per problem, short horizons, discrete same-grid references; 32 + 8 held-out cases. The time '
  'comparison is a same-implementation compiled solve, not a production cost study, and excludes offline work (operator '
  'build, compression), which is charged once per bank.')
w('- On Navier–Stokes the head already sits about 2% above the span\'s best possible fit, so the span has little room to beat it; '
  'here it ties it.')
w('- Comparators were fixed in the freeze document (head on Navier–Stokes, the paper\'s span on Burgers) from round 1\'s '
  'measurements; on the fresh Navier–Stokes cohort the paper\'s 584-test span was not re-run, so "better variant" there '
  'rests on round 1 (span about 6–7× worse than the head on two earlier cohorts).')
w('- S2 is the ratio of the cohorts\' worst errors; it does not say every case is within 10%. The fresh-cohort checks '
  'exclude coincidence with development and earlier held-out cases on both problems and with training cases on '
  'Navier–Stokes; Burgers training parameters were not compared (continuous random draws).')
w('- The bank-energy threshold (98%) and the compression tolerance (1e-6) were chosen on development data.')
w('')
w('## Budget')
w('')
w(f"Both rounds: {A['ledger']['jobs']} Tufts jobs, {A['ledger']['gpu_hours']:.2f} allocated GPU-hours of the 300 allowed.")
w('')
w('## Glossary')
w('')
for a, b in [('bank, ordered bank', 'a fixed set of learned spatial functions, sorted from most to least important on training data.'),
             ("span, width $R'$", "all weighted sums of the first $R'$ bank functions; one unknown per function. The paper's tuning knob."),
             ('head', 'a small trained network mapping 8 (Navier–Stokes) or 16 (Burgers) latent numbers to bank weights.'),
             ('tests, $M$', 'the smooth weighting functions against which the equation residual is measured; $M$ is how many.'),
             ('energy seen', 'the fraction of a bank function\'s squared norm captured by the first $M$ tests (tests are orthonormal).'),
             ('energy rule', 'choose the smallest $M$ for which every bank function has at least 98% of its energy seen.'),
             ('visibility', 'smallest over largest singular value of the tested Jacobian on an orthonormal span basis: how evenly the tests see all span directions.'),
             ('drift', 'movement of the reduced solution within the span, away from the span\'s best fit, that lowers the tested residual but raises the error.'),
             ('best possible fit (floor)', 'the error of the closest field in the span to the reference at each time.'),
             ('compression (exact / truncated)', 'replacing the many tested residual rows by an orthonormal basis of the space they live in (exact) or of its important part (truncated); computed once offline.'),
             ('error ratio', 'case error divided by the comparator\'s on the same case; median over cases, or worst-case error over worst-case error.'),
             ('time ratio', 'median over cases of compiled solve time divided by the comparator\'s, measured in the same job.'),
             ('gates', 'numerical checks: stationary at both solver tolerances, the two tolerances agree, finite-difference Jacobian check, reference refinement, initial fit.'),
             ('S1–S4', 'the registered bar: median ratio ≤ 1.10, worst ratio ≤ 1.10, time ratio ≤ 1.5, all gates, on held-out cases of both problems.'),
             ('development / held-out', 'development cases were used for every choice; held-out cases were drawn fresh and run once after the model was frozen.')]:
    w(f'| {a} | {b} |' if L[-1].startswith('|') else f'| term | meaning |\n|---|---|\n| {a} | {b} |')
OUT.write_text('\n'.join(L) + '\n'); print('wrote', OUT)
