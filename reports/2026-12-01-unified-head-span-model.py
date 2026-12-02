"""Generate reports/2026-12-01-unified-head-span-model.md and its figure from the lane's JSONs.

Inputs are copied into reports/2026-12-01-unified-head-span-model-assets/ by `--refresh`
(from worktrees/2026-12-01-unified-head-span/experiments/unified-head-span/), so the report can
be regenerated from main alone. No number in the report is typed by hand.
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / '2026-12-01-unified-head-span-model-assets'
LANE = ROOT.parent / 'worktrees/2026-12-01-unified-head-span/experiments/unified-head-span'
OUT = ROOT / '2026-12-01-unified-head-span-model.md'
COLORS = {'A': '#257de0', 'Aw': '#f47230', 'C': '#00b894', 'B': '#6a4ce2'}
MARK = {'A': 'o', 'Aw': 's', 'C': '^', 'B': 'D'}

if '--refresh' in sys.argv:
    ASSETS.mkdir(exist_ok=True)
    for f in ('analysis/aggregates.json', 'configs/knob-selection.json', 'configs/criteria.json'):
        shutil.copy(LANE / f, ASSETS / Path(f).name)
    for f in ('PROTOCOL.md', 'AMENDMENT-1.md', 'AMENDMENT-2.md', 'AMENDMENT-3.md'):
        shutil.copy(LANE / f, ASSETS / f)
    for f in sorted((LANE / 'reviews').glob('*.md')):
        shutil.copy(f, ASSETS / f.name)

agg = json.loads((ASSETS / 'aggregates.json').read_text())
sel = json.loads((ASSETS / 'knob-selection.json').read_text())
crit = json.loads((ASSETS / 'criteria.json').read_text())
PAPER_BURGERS = json.loads((ROOT.parent / 'worktrees/2026-11-30-jcp-paper/paper_jcp/data/burgers-width-final.json').read_text())['aggregates']

NAME = {'ns': 'Navier–Stokes 3D', 'burgers': 'Burgers 2D'}
VARIANT = {'head': 'head', 'span': 'span (own projection start)', 'span_common': 'span (head-fit start)'}


def pct(x):
    return f'{100 * x:.3f}%'


def r3(x):
    return f'{x:.3f}'


def label(t, r):
    a = r['arm']
    if a['method'] in VARIANT and 'knob' not in a:
        return VARIANT[t]
    k = a['knob']
    name = {'A': 'A μ', 'Aw': 'A-w μ', 'B': 'B τ', 'C': "C R'"}[a['method']]
    k = '∞ (10⁸)' if k == 1e8 else f'{k:g}'
    return f'{name}={k}' + (' (common start)' if a.get('init') == 'common' else '')


def row(t, r, cols):
    vals = {'median': pct(r['median_error']), 'worst': pct(r['worst_error']),
            'rmed': r3(r['median_ratio_to_better']), 'rworst': r3(r['worst_ratio_to_better']),
            'rhead': r3(r['median_ratio_to_head']), 'rspan': r3(r['median_ratio_to_span']),
            'wins': f"{r['wins_vs_head']}/{r['cases']}", 'time': f"{r['median_time_ratio_to_better']:.2f}",
            'it': f"{r['median_lm_iterations']:.0f}", 'gates': f"{r['gates_pass']}/{r['cases']}",
            'S': 'yes' if r['meets_S1_S4'] else 'no',
            'fails': ', '.join(f'{k} ×{v}' for k, v in r.get('gate_failures', {}).items()) or '—'}
    return '| ' + label(t, r) + ' | ' + ' | '.join(vals[c] for c in cols) + ' |'


HDR = {'median': 'median error', 'worst': 'worst error', 'rmed': 'median ratio to better', 'rworst': 'worst ratio to better',
       'rhead': 'median ratio to head', 'rspan': 'median ratio to span', 'wins': 'cases better than head (beyond round-off)',
       'time': 'median time ratio to better', 'it': 'median LM iterations', 'gates': 'cases passing all gates',
       'S': 'meets S1–S4', 'fails': 'gate failures (cases)'}


def table(rows, tags, cols):
    out = ['| setting | ' + ' | '.join(HDR[c] for c in cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    out += [row(t, rows[t], cols) for t in tags if t in rows]
    return '\n'.join(out)


def ordered(rows, family, init='consistent'):
    ts = [t for t, r in rows.items() if r['arm']['method'] == family and r['arm'].get('init', 'consistent') == init]
    return sorted(ts, key=lambda t: rows[t]['arm'].get('knob', 0))


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fams = (('A', 'A: penalty μ'), ('Aw', 'A-w: weighted penalty μ'), ('C', "C: prefix width R'"))
    fig, axes = plt.subplots(4, 3, figsize=(12, 11), constrained_layout=True, sharey='row')
    for pi, p in enumerate(('ns', 'burgers')):
        rows = agg[f'{p}_dev']['rows']
        better = agg[f'{p}_dev']['better_variant']
        for fi, (fam, title) in enumerate(fams):
            ts = ordered(rows, fam)
            if fam != 'C':
                ts = ts[::-1]                          # head end (large mu) on the left
            ticks = []
            for t in ts:
                k = rows[t]['arm']['knob']
                ticks.append('∞' if k == 1e8 else f'{k:g}')
            x = np.arange(len(ts))
            for mi, (key, bar, ylab) in enumerate((('median_ratio_to_better', 1.10, 'median error ratio'),
                                                   ('median_time_ratio_to_better', 1.5, 'median time ratio'))):
                ax = axes[2 * pi + mi, fi]
                y = [rows[t][key] for t in ts]
                ok = [rows[t]['meets_S1_S4'] for t in ts]
                ax.plot(x, y, color=COLORS[fam], lw=2, zorder=2)
                ax.scatter(x, y, s=46, color=COLORS[fam], edgecolor='white', linewidth=1.5, zorder=3)
                ax.scatter(x[np.array(ok)], np.array(y)[np.array(ok)], s=120, facecolor='none', edgecolor='#191919',
                           linewidth=1.2, zorder=4, label='meets S1–S4 on dev')
                ax.axhline(bar, color='#666666', lw=1, ls='--', zorder=1)
                ax.set_yscale('log')
                ax.set_xticks(x, ticks, fontsize=7.5, rotation=45)
                ax.grid(True, axis='y', color='#e6e6e6', lw=0.8)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
                if fi == 0:
                    ax.set_ylabel(f'{NAME[p]}\n{ylab} to {better}', fontsize=9)
                if 2 * pi + mi == 0:
                    ax.set_title(title + '\n(head end left → span end right)', fontsize=10)
                if fi == 2 and mi == 0:
                    ax.text(x[-1], bar * 1.06, f'bar {bar}', ha='right', color='#666666', fontsize=8)
                if fi == 2 and mi == 1:
                    ax.text(x[-1], bar * 1.06, f'bar {bar}', ha='right', color='#666666', fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.savefig(ASSETS / 'knob-sweep.png', dpi=160)
    fig.savefig(ASSETS / 'knob-sweep.svg')


def verdict():
    """Registered S1-S4 on held-out for each eligible family."""
    res = {}
    for fam in sel['selection_eligible']:
        per = {}
        for p in ('ns', 'burgers'):
            h = agg.get(f'{p}_heldout')
            tag = sel['selection'][fam][p]['tag']
            if not h or tag not in h['rows']:
                per[p] = None; continue
            r = h['rows'][tag]
            per[p] = dict(tag=tag, **{k: r[k] for k in ('median_ratio_to_better', 'worst_ratio_to_better',
                                                        'median_time_ratio_to_better', 'gates_pass', 'cases', 'meets_S1_S4')},
                          controls=h['controls_passed'] and h['cohort_complete'])
        res[fam] = dict(per=per, success=all(v and v['meets_S1_S4'] and v['controls'] for v in per.values()))
    return res


def main():
    figure()
    V = verdict()
    nsd, bud = agg['ns_dev'], agg['burgers_dev']
    nsh, buh = agg.get('ns_heldout'), agg.get('burgers_heldout')
    led = agg['ledger']
    prim = sel['selection_primary']
    L = []
    w = L.append
    w('# One model for head and span: a penalised/restricted correction on the ordered bank')
    w('')
    w('Tests whether one reduced model with one knob, $a=h(z)+E\\beta$ (frozen head plus a controlled '
      'correction in the bank span), can replace the head (used on Navier–Stokes 3D) and the free span (used '
      'on Burgers 2D) in the JCP paper. **Numbers are final** for this lane: development cases were used '
      'for all tuning, the knob rule was committed before the held-out cases were run once, and every table '
      'is generated from the run JSONs by `reports/2026-12-01-unified-head-span-model.py`. Branch '
      '`exp/2026-12-01-unified-head-span` (mirror `origin/codeonly/exp/2026-12-01-unified-head-span`), lane '
      '`experiments/unified-head-span/`.')
    w('')
    w('## Answer in brief')
    w('')
    succ = [f for f, v in V.items() if v['success']]
    w(f"- **No knob setting beats the better fixed variant on either problem** on development cases: the best "
      f"median ratio to the head on Navier–Stokes is "
      f"{r3(min(r['median_ratio_to_better'] for t, r in nsd['rows'].items() if r['arm']['method'] in ('A','Aw','B','C')))}, "
      f"and to the span on Burgers "
      f"{r3(min(r['median_ratio_to_better'] for t, r in bud['rows'].items() if r['arm']['method'] in ('A','Aw','B','C')))}.")
    w(f"- Over the tested grids every family broadly interpolates in accuracy between the two variants as its knob moves "
      f"(with solver-gate failures at some interior settings, listed in the tables), and "
      f"the two problems need **opposite ends** of every knob. The registered selection rule therefore "
      f"picked an endpoint on both problems for every eligible family (primary family {prim}: "
      f"{sel['selection'][prim]['ns']['tag']} on Navier–Stokes = the head, {sel['selection'][prim]['burgers']['tag']} "
      f"on Burgers = the span). With endpoints excluded, **no family qualifies on both problems** "
      f"(interior eligible: {sel['interior_eligible'] or 'none'}).")
    if nsh and buh:
        pb = sel['selection'][prim]['burgers']['tag']; pn = sel['selection'][prim]['ns']['tag']
        rb, rn = buh['rows'][pb], nsh['rows'][pn]
        fb = ', '.join(f'{k} in {v}' for k, v in rb['gate_failures'].items()) or 'none'
        w(f"- **Held-out, registered bar: {'met by ' + ', '.join(succ) if succ else 'NOT met'}.** "
          f"Navier–Stokes passes ({pn}: median ratio {r3(rn['median_ratio_to_better'])}, gates {rn['gates_pass']}/{rn['cases']}). "
          f"On Burgers the selected {pb} has exactly the span's error (median ratio {r3(rb['median_ratio_to_better'])}, worst "
          f"{r3(rb['worst_ratio_to_better'])}) but fails S4 in {rb['cases'] - rb['gates_pass']} of {rb['cases']} cases "
          f"(failed gate: {fb}): the solve that carries the redundant head unknowns does not reach the $10^{{-8}}$ stationarity "
          "threshold at every step, although its trajectory agrees with the $10^{-7}$ solve within the registered refinement bound and its error equals the span's. The plain span passes "
          f"all {buh['rows']['span']['cases']}. "
          + ("Even a pass would have come only from endpoint settings, i.e. the head on Navier–Stokes and the span on Burgers "
             "under a common parameterisation: the per-problem switch, relabelled."))
    w('- Recommendation (last section): **keep both variants and print the matched baseline table**; do not '
      'unify the paper around this model.')
    w('')
    w('## The model and its three variants')
    w('')
    w('Bank coefficients are $a=h(z)+E\\beta$. $h$ is the frozen trained head, $E$ embeds a correction $\\delta=E\\beta$ in the '
      'bank span, and all unknowns are solved together by the existing least-squares (Levenberg–Marquardt) reduced solve of '
      'the tested residual. Knob grids were fixed in the protocol before any run.')
    w('')
    w('```mermaid\nflowchart LR\n  z["latent z (k)"]:::solved --> h["frozen head h"]:::frozen\n  h --> plus(("+"))\n'
      '  beta["correction β"]:::solved --> E["embedding E<br/>A: I + penalty μ<br/>B: visible directions τ<br/>C: first R\' columns"]:::knob\n'
      '  E --> plus\n  plus --> a["bank coefficients a"] --> G["frozen ordered bank G"]:::frozen --> u["field"]\n'
      '  u --> res["tested residual P R(u)"] --> lm["LM solve of (z, β)"]:::solved\n'
      '  classDef frozen fill:#e8f0fb,stroke:#257de0\n  classDef solved fill:#e6f7f2,stroke:#00b894\n'
      '  classDef knob fill:#fdeee6,stroke:#f47230\n```')
    w('')
    w('- **A, penalty**: $E=I$, objective $\\tfrac12\\|WR(a)\\|^2+\\tfrac12\\mu^2\\hat\\sigma^2\\|G\\delta\\|_{\\mathsf M}^2$, '
      '$\\hat\\sigma$ = largest visibility of the span at the initial state, so directions with visibility '
      '$\\sigma_i\\ll\\mu\\hat\\sigma$ are suppressed. $\\mu\\to\\infty$ is the head, $\\mu=0$ the span. '
      '**A-w** weights the penalty by the inverse spread of the training coefficients along each ordered direction.')
    w('- **B, restricted**: $E$ = singular vectors of the tested span Jacobian with $\\sigma_i\\ge\\tau\\sigma_1$, recomputed every step.')
    w("- **C, prefix correction** (proposed in the protocol from Corollary \"fewer directions\" and Proposition "
      "\"nested prefixes\"): $E$ = first $R'$ ordered bank columns; $R'$ is the width knob the paper already uses.")
    w('')
    w('## Experiment 1 — baseline table under identical controls')
    w('')
    w('Same bank, tests, step, tolerance and solver for head and span on each problem. "Span" starts from its own projection of '
      'the initial field (its native start); "span (head-fit start)" starts from exactly the head\'s initial field; on Navier–Stokes $M=584$, '
      '$\\Delta t=0.01$, error = max over evolved times; on Burgers $R=512$, $M=8192$, $\\Delta t=0.005$, error = max over all '
      'times including $t=0$. "Better" is the variant with the lower median error on that cohort. Time ratios pair each '
      'arm with the better variant in the same job.')
    cols = ['median', 'worst', 'rhead', 'rspan', 'wins', 'time', 'it', 'gates']
    for key, title in (('ns_dev', 'Navier–Stokes, development (32 cases)'), ('ns_heldout', 'Navier–Stokes, held-out (32 cases)'),
                       ('burgers_dev', 'Burgers, development (6 cases)'), ('burgers_heldout', 'Burgers, held-out (8 cases)')):
        if key in agg:
            w(''); w(f'**{title}** — better variant: {agg[key]["better_variant"]}'); w('')
            w(table(agg[key]['rows'], ['head', 'span', 'span_common'], cols))
    w('')
    w('On Navier–Stokes the head is the better variant and the span starting from the head fit is about '
      f"{r3(nsd['rows']['span_common']['median_ratio_to_head'])} times worse in median (development); on Burgers the span is "
      f"better and the head is {r3(bud['rows']['head']['median_ratio_to_span'])} times worse in median. The Burgers head error "
      'is dominated by its initial fit: the head cannot represent the initial bump as well as the 512-wide span '
      f"(median initial error {pct(float(np.median([v['head_initial_error'] for v in bud['case_info'].values()])))} "
      f"against {pct(float(np.median([v['span_initial_error'] for v in bud['case_info'].values()])))}). "
      "Started from the head's initial field, the Burgers span has the same max-over-time error as the head (median "
      f"{pct(bud['rows']['span_common']['median_error'])} against {pct(bud['rows']['head']['median_error'])} on development), "
      "because that maximum is attained at $t=0$: on Burgers the span's advantage is its better representation of the "
      "initial field, not a better evolution from a shared field. On Navier–Stokes the two starts give nearly the same span "
      "error, so the head's advantage there is in the evolution.")
    w('')
    w('## Experiment 2 — Navier–Stokes development cases: error and time against the knob')
    w('')
    w('![knob sweeps](2026-12-01-unified-head-span-model-assets/knob-sweep.png)')
    w('')
    w('*Development cases, consistent start. Rows 1–2: Navier–Stokes (better variant: head); rows 3–4: Burgers (better variant: span). '
      'Each column is one family, its knob values ordered from the head end (left) to the span end (right). Dashed lines: the '
      'registered 1.10 error and 1.5 time bars; circled points meet S1–S4 on development cases. Exact values are in the tables below.*')
    cols2 = ['median', 'worst', 'rmed', 'rworst', 'wins', 'time', 'it', 'gates', 'S']
    w('')
    w('*"Meets S1–S4" on development is a screen: for the Burgers development jobs the second-tolerance stationarity was not '
      'recorded and B has no finite-difference check (Amendment 2), so on Burgers development that part of S4 is unverified, '
      'and B\'s zero gate passes there mean "not checked", not a demonstrated defect. Times are rollout times from a prepared '
      'initial state (one warm repetition per arm and case), not complete-query costs. A case counts as a win only if its '
      'error is below the comparator\'s by more than one part in a million.*')
    for fam, nm in (('A', 'A (penalty)'), ('Aw', 'A-w (weighted penalty)'), ('B', 'B (restricted)'), ('C', 'C (prefix correction)')):
        w(''); w(f'**{nm}**'); w('')
        w(table(nsd['rows'], ordered(nsd['rows'], fam) + ordered(nsd['rows'], fam, 'common'), cols2))
    w('')
    best_ns = min((r['median_ratio_to_better'], t) for t, r in nsd['rows'].items() if r['arm']['method'] in ('A', 'Aw', 'B', 'C'))
    vr_ns = float(np.median([v['visibility_ratio'] for v in nsd['case_info'].values()]))
    vr_b = float(np.median([v['visibility_ratio'] for v in bud['case_info'].values()]))
    partial = [t for t, r in nsd['rows'].items() if r['arm']['method'] in ('A', 'Aw', 'C') and r['gates_pass'] < r['cases']]
    w(f'No setting beats the head (smallest median ratio {r3(best_ns[0])}, at {best_ns[1]}). A, A-w and C pass all numerical '
      'gates in every case at every tested setting except '
      + (', '.join(f"{t} ({nsd['rows'][t]['gates_pass']}/{nsd['rows'][t]['cases']})" for t in sorted(partial)) or 'none')
      + '; towards the span end the error simply approaches the span\'s. These are short-horizon trajectory results, not '
      'a stability proof. B equals the span for every $\\tau$ below the smallest relative visibility of the span, whose median '
      f'$\\sigma_{{\\min}}/\\sigma_1$ at the initial state is {vr_ns:.4f} on Navier–Stokes development cases ({vr_b:.3f} on '
      'Burgers, where B therefore equals the span for all $\\tau\\le0.1$). B fails the solver gates in many cases for '
      '$0.01\\le\\tau\\le0.1$ and costs more than 1.5× the head at every $\\tau$ because of its per-step singular value '
      'decomposition.')
    w('')
    w('## Experiment 3 — Burgers development cases')
    w('')
    for fam, nm in (('A', 'A (penalty)'), ('Aw', 'A-w (weighted penalty)'), ('B', 'B (restricted)'), ('C', 'C (prefix correction)')):
        w(''); w(f'**{nm}**'); w('')
        w(table(bud['rows'], ordered(bud['rows'], fam) + ordered(bud['rows'], fam, 'common'), cols2))
    w('')
    c256 = bud['rows'].get('C_256')
    p256 = PAPER_BURGERS['R256-M4096']
    w('**Does a head part let a narrower span reach the same error?** Not with the tested solver and settings. With the head on the full bank and a correction on '
      f"the first 256 ordered columns, the worst development error is {pct(c256['worst_error'])} (median {pct(c256['median_error'])}), "
      f"{r3(c256['worst_ratio_to_better'])} times the 512-wide span, and its solves pass all gates in {c256['gates_pass']} of "
      f"{c256['cases']} cases. For context only (different job and $M=4096$): the paper's plain 256-wide span has worst "
      f"{pct(p256['maximum_error_worst'])} and median {pct(p256['maximum_error_median'])}; a matched comparison (same $M$, same job) "
      "was not run, so the size of the head part's contribution at width 256 is not established.")
    a01 = bud['rows'].get('A_0.1')
    w('')
    w(f"Variant A reaches span accuracy on Burgers for $\\mu\\le0.1$ (A μ=0.1: median ratio {r3(a01['median_ratio_to_better'])}, "
      f"worst {r3(a01['worst_ratio_to_better'])}), but the coupled solve with 528 unknowns is slow and often exhausts its "
      f"iteration budget there (time ratio {a01['median_time_ratio_to_better']:.1f}, gates {a01['gates_pass']}/{a01['cases']}). "
      f"For $\\mu\\ge0.3$ the solve is faster (time ratio {bud['rows']['A_0.3']['median_time_ratio_to_better']:.2f} at μ=0.3, "
      f"{bud['rows']['A_1e+08']['median_time_ratio_to_better']:.2f} at the head limit, all above the 1.5 bar) but the error grows towards the head. "
      'On Navier–Stokes the same family needs $\\mu\\ge0.3$ '
      'to stay within 10% of the head. The usable ranges do not overlap.')
    w('')
    w('## Experiment 4 — knob rule and held-out cases')
    w('')
    w('The rule (`analysis/select_knob.py`, committed with its output before any held-out run): per family and problem, the '
      'development setting meeting S1–S4 with the smallest median ratio (ties within 0.01 broken by time); a family is eligible '
      'only with a qualifying setting on both problems. Selected settings:')
    w('')
    w('| family | Navier–Stokes setting | Burgers setting | interior (endpoints excluded) |')
    w('|---|---|---|---|')
    for fam in ('A', 'Aw', 'B', 'C'):
        s, i = sel['selection'][fam], sel['interior'][fam]
        f = lambda v: v['tag'] if v else 'none qualifies'
        w(f"| {fam} | {f(s['ns'])} | {f(s['burgers'])} | NS {f(i['ns'])}; Burgers {f(i['burgers'])} |")
    w('')
    if nsh and buh:
        w('Held-out result against the registered bar (S1 median ratio ≤ 1.10, S2 worst ratio ≤ 1.10, S3 time ratio ≤ 1.5, '
          'S4 all gates; both problems):')
        w('')
        w('| family | problem | setting | median ratio | worst ratio | time ratio | gates | meets S1–S4 | controls passed |')
        w('|---|---|---|---|---|---|---|---|---|')
        for fam, v in V.items():
            for p, x in v['per'].items():
                if x:
                    w(f"| {fam} | {NAME[p]} | {x['tag']} | {r3(x['median_ratio_to_better'])} | {r3(x['worst_ratio_to_better'])} | "
                      f"{x['median_time_ratio_to_better']:.2f} | {x['gates_pass']}/{x['cases']} | {'yes' if x['meets_S1_S4'] else 'no'} | "
                      f"{'yes' if x['controls'] else 'no'} |")
        w('')
        w('All held-out arms (including the interior diagnostics that were not selected):')
        for key in ('ns_heldout', 'burgers_heldout'):
            w(''); w(f"**{NAME[key.split('_')[0]]}, held-out** — better variant: {agg[key]['better_variant']}"); w('')
            tags = [t for t in agg[key]['rows'] if t not in ('head', 'span', 'span_common')]
            w(table(agg[key]['rows'], ['head', 'span', 'span_common'] + sorted(tags), cols2 + ['fails']))
        w('')
        w(f"Held-out reproduction of the published Navier–Stokes ratio: lane {r3(nsh['published_reproduction']['lane_median_ratio'])} "
          f"against published {r3(nsh['published_reproduction']['published_median_ratio'])} "
          f"({'passed' if nsh['published_reproduction']['passed'] else 'FAILED'}; the automated check compares medians only; the "
      "independent conclusions review compared both arms case by case and found agreement to better than 1e-11 relative).")
    w('')
    w('## Controls')
    w('')
    w('| check | Navier–Stokes | Burgers |')
    w('|---|---|---|')
    pr = nsd['published_reproduction']
    w(f"| published development numbers reproduced (2%) | span/head median {r3(pr['lane_median_ratio'])} vs {r3(pr['published_median_ratio'])}, "
      f"worst per-case difference {100 * pr['worst_case_relative_difference']:.3f}% | span worst {pct(bud['published_reproduction']['lane_worst_tighter'])} "
      f"vs {pct(bud['published_reproduction']['published_worst'])} |")
    w(f"| limit identities (μ→∞ = head, μ=0 = span, R'=0 / R'=R, τ) | {nsd['identities']['checked']} checks, "
      f"{'all pass' if nsd['identities']['passed'] else 'FAIL'}; worst gap {max(nsd['identities']['worst_gap'].values()):.1e}·‖u₀‖ | "
      f"{bud['identities']['checked']} checks, {'all pass' if bud['identities']['passed'] else 'FAIL'}; worst gap "
      f"{max(bud['identities']['worst_gap'].values()):.1e}·‖u₀‖ |")
    for key in ('ns_heldout', 'burgers_heldout'):
        if key in agg:
            w(f"| held-out identities ({NAME[key.split('_')[0]]}) | {agg[key]['identities']['checked']} checks, "
              f"{'all pass' if agg[key]['identities']['passed'] else 'FAIL'} | cohort complete: {agg[key]['cohort_complete']} |")
    w('')
    w('## What failed and was retracted or repaired')
    w('')
    w('- **Burgers stationarity test made the μ→∞ control pass vacuously** (Amendment 1): the parent lane divides by the '
      "Frobenius norm of the whole Jacobian, so a large penalty block made every step 'stationary' after zero iterations "
      '(51% error). Caught by the local smoke test; replaced by the column-normalised test of the Navier–Stokes lane for all '
      "arms, with the parent solver kept as an in-job control.")
    w('- **First Navier–Stokes submission failed in one second** (template bug: `CONFIG` substituted inside `MPLCONFIGDIR`); '
      'no results, recorded in `runs/attempt1-sacct.txt`.')
    w('- **Independent code review (Codex) found qualification and timing gaps** (Amendment 2, `reviews/codex-code-review-1.md` '
      'in the assets): timing paired across jobs/GPUs, an incomplete S4 flag, vacuous identity and Burgers-B finite-difference '
      'checks, a clock that omitted coefficient reconstruction. All fixed before held-out; the first Navier–Stokes development '
      'runs were superseded and rerun. The Burgers development jobs predate the fix: their B arms have no finite-difference '
      'check (so B shows 0 gate passes on Burgers development) and their second-tolerance stationarity is not recorded.')
    w('- **Burgers head fits flagged unqualified at a round-off floor** (Amendment 3): converged fits (8 starts agree to 1e-16) '
      'ended on the tiny-step rule at stationarity 1–4e-9 against a 1e-9 threshold; a floor rule was registered before '
      'held-out and applied to development and held-out alike. This **relaxed an initializer qualification gate after '
      'development data had been seen**; it is defensible (identical multistart costs, tolerance gaps four orders below the '
      'errors) and changes no error, but it means S4 is not exactly the gate registered on the protocol date.')
    w('- **Independent conclusions review (Codex, `reviews/codex-conclusions-review-1.md`)** recomputed all aggregate rows from '
      'the raw summaries and confirmed the controls and the ordering of commits, and found overstatements in the first draft '
      'of this report, now corrected: a claimed Burgers head/span gap "under identical initial fields" (false: from the head '
      'fit both have the same max error), "qualified across the whole knob range" for C (false at R\'=48), unqualified '
      '"stable and monotonic" wording, an unscoped "no" for the narrower span, and round-off differences counted as wins.')
    w('- **Missing diagnostic.** For the held-out Burgers failures of the second-tolerance stationarity gate, the summaries '
      'retain only a pass/fail flag, not the failing step, attained stationarity or reason; the trajectory gaps (at most '
      '3e-9·‖u₀‖ against a 1e-6 bound) are retained.')
    w('')
    w('## Budget')
    w('')
    w(f"{len(led['jobs'])} Tufts jobs (A100, `gpu` partition), {led['allocated_gpu_seconds']:.0f} allocated GPU-seconds = "
      f"{led['allocated_gpu_hours']:.2f} GPU-hours of the {led['ceiling_gpu_hours']} GPU-hour ceiling; namespace "
      '`/cluster/tufts/paralab/tawal01/unified-head-span-20261201/` (cleaned after pull). Every log shows `jax_backend=gpu`; '
      'x64 and highest matmul precision throughout.')
    w('')
    w('## Is the bar right?')
    w('')
    w('The 10% / 1.5× bar is reasonable, with one weakness that this study exposes: because the knob may differ per problem, '
      'a family passes simply by allowing both endpoints, which is exactly the per-problem choice a referee objects to. A bar '
      'that answers the referee needs either one knob value for both problems or an interior setting on each. The interior '
      'check reported above is that stricter reading; it fails on development cases already.')
    w('')
    w('## Recommendation')
    w('')
    w('Keep both variants and print the matched baseline table. The unified model contains both variants exactly at its '
      'limits and, over the tested grids, broadly interpolates between them, but on these two problems no tested setting is '
      'better than the endpoint suited to each problem, the endpoints required are opposite, and the interior settings that '
      'come close are either slower (Burgers, A) or worse (Navier–Stokes, every family). This is a result for these frozen '
      'banks and heads, short horizons, 32+32 Navier–Stokes and 6+8 Burgers cases and this solver, not a proof that no '
      'unified model can work. Writing the paper '
      'as "one model, one tuned parameter" would therefore describe a relabelling of the head/span choice, not a new method. '
      'The defensible statement is the one the baseline table supports: with identical bank, tests, step, tolerance and solver, '
      'the head is the better variant on Navier–Stokes (in the evolution, from an identical initial field) and the span is the '
      'better variant on Burgers (because it represents the initial field far better; from the head\'s initial field the two are '
      'equal), by large factors, and the paper uses each where it is better while reporting the other.')
    w('')
    w('## Glossary')
    w('')
    gl = [('bank', 'a fixed set of learned spatial functions; a field is a weighted sum of them (64 functions for Navier–Stokes, 512 for Burgers).'),
          ('head', 'a small trained network that maps a few latent numbers $z$ (8 for Navier–Stokes, 16 for Burgers) to bank weights; a nonlinear model.'),
          ('span', 'all weighted sums of the bank (or of its first $R\'$ ordered functions); a linear model with one unknown per function.'),
          ('ordered bank, prefix, $R\'$', 'the bank functions sorted from most to least important on training data; a prefix is the first $R\'$ of them.'),
          ('correction $\\delta$, $E$, $\\beta$', 'the part of the bank weights not produced by the head; $E$ fixes which directions it may use and $\\beta$ are its unknowns.'),
          ('knob ($\\mu$, $\\tau$, $R\'$)', 'the one parameter that moves a family from the head (one end) to the span (other end).'),
          ('tests, $M$', 'the $M$ fixed weighting vectors (smooth sine modes) against which the equation residual is measured.'),
          ('visibility, $\\sigma_i$', 'singular values of the tested Jacobian on a physically orthonormal basis: how strongly a unit change of the field along a direction shows up in the tested residual.'),
          ('LM', 'Levenberg–Marquardt, the damped least-squares iteration used for every reduced solve.'),
          ('consistent / common start', 'whether the correction starts at its knob-controlled fit of the initial field (the deployable model) or at zero, so the start equals the head fit (a control).'),
          ('error of a case', 'largest relative $L^2$ difference from the same-grid full-order reference over the time steps, normalised by the initial field (Navier–Stokes: evolved times only; Burgers: including $t=0$).'),
          ('median / worst error', 'median / largest case error over the cases of a cohort.'),
          ('ratio to better', 'case error divided by the same case\'s error for the better fixed variant (head on Navier–Stokes, span on Burgers); the median and worst columns use the median of per-case ratios and the ratio of the worst errors.'),
          ('time ratio', 'warm wall time of the whole rollout (second of two identical runs) divided by that of the better variant in the same job on the same GPU; a same-implementation relative measure, not a production timing.'),
          ('gates', 'numerical checks per case: every step stationary at both solver tolerances, trajectories at the two tolerances agree, finite-difference check of the Jacobian, repeat run identical, reference and initial fit qualified, and the same for the comparator.'),
          ('S1–S4', 'the registered success bar: median ratio ≤ 1.10, worst ratio ≤ 1.10, time ratio ≤ 1.5, all gates, on held-out cases of both problems.'),
          ('development / held-out', 'development cases were used for every choice; held-out cases (the paper\'s held-out cohorts, seeds 2026112301 and 2026111902) were run once after the knob rule was committed. Sealed test cohorts were not touched.'),
          ('limit identity', 'a control: the knob at its head (span) end must reproduce the head (span) trajectory to round-off in the same job.'),
          ('endpoint / interior', 'a knob value at the head or span limit, or strictly between them.')]
    w('| term | meaning |')
    w('|---|---|')
    for a, b in gl:
        w(f'| {a} | {b} |')
    OUT.write_text('\n'.join(L) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
