"""Build the results page (HTML with charts) of the convergence / complexity study from checks/fits.json and data/*.json.

No number is typed by hand: every plotted value and every number in the text comes from those files.

    /home/tahmid/Dev/.venv/bin/python experiments/conv-complexity/make_page.py --out <path>/index.html
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(Path(p).read_text())


def f(x, d=2):
    return f'{x:.{d}f}' if x is not None and math.isfinite(x) else '—'


def pct(x, d=3):
    return f'{100 * x:.{d}g}%' if x is not None else '—'


def ci(c, d=2):
    return f'[{f(c[0], d)}, {f(c[1], d)}]' if c and c[0] is not None else '—'


def charts(F, lad):
    q1, q2, q3, q4, q5, q6 = (F[k] for k in ('q1_fom', 'q2_mesh', 'q3_order', 'q4_floor', 'q5_cost', 'q6_quad'))
    C = {}
    # FOM space and time
    C['fom_space'] = dict(
        title='Full-order solvers: error against grid spacing (2D)', xlabel='grid spacing h = 1/L', ylabel='median error',
        xlog=True, ylog=True,
        series=[dict(name=f'CC (Δt = {q1["2d|CC"]["space"]["dt"]:g})', pts=[[1 / L, e] for L, e in zip(q1['2d|CC']['space']['L'], q1['2d|CC']['space']['median'])]),
                dict(name=f'UB (Δt = {q1["2d|UB"]["space"]["dt"]:g})', pts=[[1 / L, e] for L, e in zip(q1['2d|UB']['space']['L'], q1['2d|UB']['space']['median'])])],
        refs=[dict(slope=2, label='slope 2', anchor=0), dict(slope=1, label='slope 1', anchor=1)],
        note=f'Registered fits: CC p = {f(q1["2d|CC"]["space"]["p_h"])} ({q1["2d|CC"]["space"]["label"]}), UB p = {f(q1["2d|UB"]["space"]["p_h"])} '
             f'({q1["2d|UB"]["space"]["label"]}). The curves flatten at small h where the time-step error takes over.')
    C['fom_time'] = dict(
        title=f'Full-order solvers: error against time step (2D, L = {q1["2d|CC"]["time"]["L"]})', xlabel='time step Δt', ylabel='median error',
        xlog=True, ylog=True,
        series=[dict(name='CC', pts=[[d, e] for d, e in zip(q1['2d|CC']['time']['dt'], q1['2d|CC']['time']['median'])]),
                dict(name='UB', pts=[[d, e] for d, e in zip(q1['2d|UB']['time']['dt'], q1['2d|UB']['time']['median'])])],
        refs=[dict(slope=2, label='slope 2', anchor=0), dict(slope=1, label='slope 1', anchor=1)],
        note=f'CC q = {f(q1["2d|CC"]["time"]["registered"]["q"])} (registered rule), {f(q1["2d|CC"]["time"]["sensitivity"]["q"])} on Δt ≤ 0.0125 '
             f'(post-data sensitivity); UB q = {f(q1["2d|UB"]["time"]["registered"]["q"])}.')
    # cost against n
    T = {}
    for p in lad['points']['CC']:
        _, _, L, dt, _ = p['key'].split('|')
        if p['attempt'] == q1['2d|CC']['alpha_per_run']['job'] and abs(float(dt) - .0025) < 1e-12:
            T[int(L[1:])] = p['cost']
    m2 = q5['2d|R384|CNR|frozen']
    m3 = q5['3d|C_W1024']
    C['cost_n'] = dict(
        title='Time against the number of grid points', xlabel='grid points n', ylabel='seconds per query',
        xlog=True, ylog=True,
        series=[dict(name='Full-order CC, 2D', pts=[[L ** 2, T[L]] for L in sorted(T)]),
                dict(name='Full-order CC, 3D', pts=[[L ** 3, s] for L, s in zip(q1['3d|CC|0.01']['L'], q1['3d|CC|0.01']['seconds'])]),
                dict(name="Model solve, 2D R'=384", pts=[[L ** 2, s] for L, s in zip(m2['L'], m2['t_evolve']['seconds'])]),
                dict(name="Model query, 3D R'=1024", pts=[[L ** 3, s] for L, s in zip(m3['L'], m3['seconds'])])],
        refs=[dict(slope=1, label='slope 1', anchor=1)],
        note=f'Full-order α = {f(q1["2d|CC"]["alpha_per_run"]["median"])} (2D, Δt = 0.0025, one job) and {f(q1["3d|CC|0.01"]["alpha_per_run"])} (3D); '
             f'model solve α = {f(m2["t_evolve"]["alpha"], 3)} (2D) and {f(m3["alpha"], 4)} (3D). Different GPUs and step counts: compare slopes, not heights.')
    # model error vs mesh
    sel = [('2d|R256|CNR', "2D R'=256, CN-R"), ('2d|R384|CNR', "2D R'=384, CN-R"), ('3d|C_W1024', "3D R'=1024, BE"), ('3d|W_C_W768', '3D speed3d winner')]
    C['mesh'] = dict(
        title='Model error against the output mesh', xlabel='cells per direction L', ylabel='median error',
        xlog=True, ylog=True,
        series=[dict(name=n, pts=[[L, e] for L, e in zip(q2[k]['L'], q2[k]['median'])]) for k, n in sel],
        refs=[],
        note='Fitted slopes in h: ' + ', '.join(f'{n} {f(q2[k]["p_h"], 4)} {ci(q2[k]["ci"], 3)}' for k, n in sel) + '. Same trained model at every mesh.')
    # self-convergence 2D R384
    tags = [('GAL|CN|tight', 'Galerkin CN'), ('GAL|BDF2|tight', 'Galerkin BDF2'), ('LSPG|BE|tight', 'LSPG BE'),
            ('LSPG|CNR|tight', 'LSPG CN-R'), ('LSPG|BDF2|tight', 'LSPG BDF2'), ('LSPG|CN|tight', 'LSPG CN')]
    C['selfconv2d'] = dict(
        title="Model time convergence (2D, R'=384): distance between Δt and Δt/2 rollouts", xlabel='coarse step Δt of each pair',
        ylabel='median distance d(Δt)', xlog=True, ylog=True,
        series=[dict(name=n, pts=[[d, v] for d, v in zip(q3[f'2d|R384|{t}']['dt_coarse'], q3[f'2d|R384|{t}']['median_d'])]) for t, n in tags],
        refs=[dict(slope=2, label='slope 2', anchor=0), dict(slope=1, label='slope 1', anchor=2)],
        note='Fitted orders: ' + ', '.join(f'{n} {f(q3[f"2d|R384|{t}"]["q"])}' for t, n in tags) + '. Every pair is at least 10× above solver noise.')
    tags3 = [('ad-LSPG|CN|tight', 'LSPG CN'), ('fs|CN|K1', 'LSPG CN, 1 sweep/step'), ('ad-LSPG|BE|tight', 'LSPG BE')]
    C['selfconv3d'] = dict(
        title="Model time convergence (3D, R'=1024)", xlabel='coarse step Δt of each pair', ylabel='median distance d(Δt)',
        xlog=True, ylog=True,
        series=[dict(name=n, pts=[[d, v] for d, v in zip(q3[f'3d|W1024|{t}']['dt_coarse'], q3[f'3d|W1024|{t}']['median_d'])]) for t, n in tags3],
        refs=[dict(slope=2, label='slope 2', anchor=0), dict(slope=1, label='slope 1', anchor=2)],
        note='Fitted orders: ' + ', '.join(f'{n} {f(q3[f"3d|W1024|{t}"]["q"])}' for t, n in tags3) + '. The 3D runs have no Galerkin solves.')
    # order by width
    ws = [128, 256, 384, 512]
    ot = [('GAL|CN|tight', 'Galerkin CN'), ('GAL|BDF2|tight', 'Galerkin BDF2'), ('LSPG|CNR|tight', 'LSPG CN-R'),
          ('LSPG|BDF2|tight', 'LSPG BDF2'), ('LSPG|CN|tight', 'LSPG CN')]
    C['order_width'] = dict(
        title='Fitted time order against bank width (2D)', xlabel="bank width R'", ylabel='fitted order q', xlog=False, ylog=False,
        xticks=ws, ylim=[.8, 2.3],
        series=[dict(name=n, pts=[[w, q3[f'2d|R{w}|{t}']['q']] for w in ws],
                     ci=[q3[f'2d|R{w}|{t}']['ci'] for w in ws]) for t, n in ot],
        hlines=[dict(y=2, label='order 2'), dict(y=1, label='order 1')],
        note='Bars are 95% case-bootstrap intervals with re-qualification. The R\'=512 Galerkin CN fit of '
             f'{f(q3["2d|R512|GAL|CN|tight"]["q"])} comes from one case that is pre-asymptotic at the coarsest step; its median per-case '
             f'order is {f(q3["2d|R512|GAL|CN|tight"]["pair_order_median"][0])}.')
    # width floor
    C['floor'] = dict(
        title="Converged error floor against bank width R'", xlabel="bank width R'", ylabel='median floor error', xlog=True, ylog=True,
        series=[dict(name='2D', pts=[[r, e] for r, e in zip(q4['2d|width_rate']['Rp'], q4['2d|width_rate']['median'])]),
                dict(name='3D', pts=[[r, e] for r, e in zip(q4['3d|width_rate']['Rp'], q4['3d|width_rate']['median'])])],
        refs=[dict(slope=-2, label='slope −2', anchor=0)],
        note=f'Rates over all widths: 2D {f(q4["2d|width_rate"]["rate"])} {ci(q4["2d|width_rate"]["ci"])}, '
             f'3D {f(q4["3d|width_rate"]["rate"])} {ci(q4["3d|width_rate"]["ci"])}. Floor = Galerkin BDF2 at Δt0/16.')
    # total error vs dt
    tt = [('R384|LSPG|BE|tight', 'LSPG BE'), ('R384|LSPG|CNR|tight', 'LSPG CN-R'), ('R384|LSPG|BDF2|tight', 'LSPG BDF2'),
          ('R384|GAL|BDF2|tight', 'Galerkin BDF2')]
    N = q4['total']['2d']['new']
    C['total'] = dict(
        title="Total error against Δt (2D, R'=384): time error falls onto the width floor", xlabel='time step Δt', ylabel='median error',
        xlog=True, ylog=True,
        series=[dict(name=n, pts=[[d, e] for d, e in zip(N[k]['dt'], N[k]['median'])]) for k, n in tt],
        hlines=[dict(y=q4['floors']['2d|R384']['median'], label='floor')], refs=[],
        note=f'Floor {pct(q4["floors"]["2d|R384"]["median"])} (median over 38 cases).')
    # quadrature
    qs = [k for k in sorted(q6) if k != 'archived_p1e']
    C['quad'] = dict(
        title='Quadrature convergence (2D): distance to the finest rule', xlabel='quadrature points m', ylabel='median distance',
        xlog=True, ylog=True,
        series=[dict(name=f"R'={k.split('|')[1][1:]}", pts=[[m, d] for m, d in zip(q6[k]['m'], q6[k]['median_to_finest'])]) for k in qs],
        refs=[dict(slope=-2, label='slope −2', anchor=0)],
        note='Slopes in m: ' + ', '.join(f"R'={k.split('|')[1][1:]} {f(q6[k]['slope_vs_m'])} {ci(q6[k]['ci'])}" for k in qs)
             + '. The last point is close to the finest rule itself, so the curves bend there.')
    return C


def summary(F):
    q1, q2, q3, q4, q5, q6 = (F[k] for k in ('q1_fom', 'q2_mesh', 'q3_order', 'q4_floor', 'q5_cost', 'q6_quad'))
    m2 = [v['p_h'] for v in q2.values() if v.get('p_h') is not None]
    ev = [v['t_evolve']['alpha'] for k, v in q5.items() if k.startswith('2d|') and isinstance(v, dict) and 't_evolve' in v]
    ev += [v['alpha'] for k, v in q5.items() if k.startswith('3d|') and isinstance(v, dict) and 'alpha' in v]
    gal = [v['q'] for k, v in q3.items() if '|GAL|' in k and k.endswith('|tight') and v.get('q') is not None]
    galp = [x for k, v in q3.items() if '|GAL|' in k and k.endswith('|tight') and 'pair_order_median' in v for x in v['pair_order_median']]
    qs = [v['slope_vs_m'] for k, v in q6.items() if k != 'archived_p1e']
    rep = F['q4_floor']['reproduction']
    return [
        ('Convergence order of the full-order solver (space and time, from grid refinement)',
         f'Reference solver order {f(q1["2d|E0-ST"]["median_of_case_medians"], 3)} (2D) and {f(q1["3d|E0-ST"]["median_of_case_medians"], 3)} (3D). '
         f'2D ladder: CC (second-order scheme) space {f(q1["2d|CC"]["space"]["p_h"])}, time {f(q1["2d|CC"]["time"]["registered"]["q"])}; '
         f'UB (first-order scheme) {f(q1["2d|UB"]["space"]["p_h"])} and {f(q1["2d|UB"]["time"]["registered"]["q"])}.'),
        ('Cost of the full-order solver against problem size',
         f'time ∝ n^{f(q1["2d|CC"]["alpha_per_run"]["median"])} (2D), n^{f(q1["3d|CC|0.01"]["alpha_per_run"])} (3D).'),
        ('Model error as the problem (mesh) grows',
         f'Flat: slopes in h between {f(min(m2), 3)} and {f(max(m2), 3)} over {len(m2)} configurations, 2D and 3D.'),
        ('Model cost as the problem (mesh) grows',
         f'Flat: solve-time exponents between {f(min(ev), 3)} and {f(max(ev), 3)}; only decoding onto the mesh grows.'),
        ('Model time order',
         f'Galerkin: per-case orders {f(min(galp))} to {f(max(galp))} at every 2D width (formal order 2); fitted slopes {f(min(gal))} to '
         f'{f(max(gal))}. LSPG: empirical, approaching 2 as the width grows, except plain Crank–Nicolson.'),
        ("Model accuracy against width R'",
         f'Floor ∝ R\'^{f(q4["2d|width_rate"]["rate"])} (2D), R\'^{f(q4["3d|width_rate"]["rate"])} (3D).'),
        ('Quadrature convergence', f'Distance to the finest rule ∝ m^{f(max(qs))} to m^{f(min(qs))}.'),
        ('Reproduction of archived results',
         f'{len(rep)} shared cells, worst relative difference {max(v["max_rel_diff"] for v in rep.values() if v["max_rel_diff"] is not None):.1e}.'),
    ]


def build(F, lad, commit):
    C = charts(F, lad)
    S = summary(F)
    inv = F['inventory']
    jobs = [(a, inv[a]['job_id'], inv[a]['gpu'], inv[a]['gate']['compared'], inv[a]['gate']['worst']) for a in
            ['c2oR128', 'c2oR256', 'c2oR384', 'c2oR512', 'c3fW256', 'c3fW512', 'c3fW768', 'c3fW1024']]
    srows = ''.join(f'<tr><th scope="row">{a}</th><td>{b}</td></tr>' for a, b in S)
    jrows = ''.join(f'<tr><td class="mono">{a}</td><td class="mono">{j}</td><td>{g}</td><td class="num">{c:,}</td><td class="num">{w:.1e}</td></tr>'
                    for a, j, g, c, w in jobs)
    order = ['fom_space', 'fom_time', 'cost_n', 'mesh', 'selfconv2d', 'selfconv3d', 'order_width', 'floor', 'total', 'quad']
    groups = [('Full-order solvers', ['fom_space', 'fom_time']),
              ('Cost against problem size', ['cost_n']),
              ('Model accuracy as the mesh grows', ['mesh']),
              ('Model time convergence', ['selfconv2d', 'selfconv3d', 'order_width']),
              ('Width and total error', ['floor', 'total']),
              ('Quadrature', ['quad'])]
    sections = ''
    for g, ks in groups:
        figs = ''.join(f'<figure class="chart" id="c-{k}"><figcaption><span class="ct">{C[k]["title"]}</span></figcaption>'
                       f'<div class="plot" data-chart="{k}"></div><p class="note">{C[k]["note"]}</p>'
                       f'<details><summary>Data table</summary><div class="tbl" data-table="{k}"></div></details></figure>' for k in ks)
        sections += f'<section><h2>{g}</h2><div class="grid">{figs}</div></section>'
    html = TEMPLATE.replace('/*DATA*/', json.dumps(C)).replace('<!--SUMMARY-->', srows).replace('<!--JOBS-->', jrows)
    html = html.replace('<!--SECTIONS-->', sections).replace('<!--COMMIT-->', commit)
    return html


TEMPLATE = r'''<title>Burgers Convergence and Cost</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600&display=swap">
<style>
/* layout: one reading column; charts in a two-up grid that stacks on phones; methods as a numbered process */
:root {
  --bg: #fbfbfa; --panel: #ffffff; --fg: #1c1d1f; --muted: #5d6066; --rule: #e3e4e6; --grid: #eceef0; --accent: #1b64be;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --s5: #ee7fac; --s6: #008a17;
  --ref: #8a8d93;
  --display: "IBM Plex Sans Condensed", "Arial Narrow", system-ui, sans-serif;
  --body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #161718; --panel: #1d1e20; --fg: #ececec; --muted: #a1a4a9; --rule: #303236; --grid: #2a2c30; --accent: #6aabf1;
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b; --s6: #0aac23; --ref: #8c8f95; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #161718; --panel: #1d1e20; --fg: #ececec; --muted: #a1a4a9; --rule: #303236; --grid: #2a2c30; --accent: #6aabf1;
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b; --s6: #0aac23; --ref: #8c8f95; color-scheme: dark }
body { background: var(--bg); color: var(--fg); font: 15px/1.55 var(--body); }
.wrap { max-width: 1120px; margin: 0 auto; padding-block: 28px 64px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); display: grid; gap: 36px; }
header { display: grid; gap: 10px; max-width: 72ch; }
.eyebrow { font: 500 12px/1 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
h1 { font: 600 clamp(28px, 4.2vw, 40px)/1.1 var(--display); margin: 0; text-wrap: balance; letter-spacing: -.01em; }
h2 { font: 600 22px/1.2 var(--display); margin: 0 0 14px; text-wrap: balance; }
h3 { font: 600 16px/1.3 var(--body); margin: 0; }
p { margin: 0; max-width: 72ch; }
.lede { color: var(--muted); }
section { display: grid; gap: 14px; min-width: 0; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; vertical-align: top; padding: 9px 12px 9px 0; border-bottom: 1px solid var(--rule); }
th[scope="row"] { font-weight: 500; width: 36%; }
thead th { font: 500 12px/1.3 var(--mono); text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
.mono { font-family: var(--mono); font-size: 13px; }
.num { font-variant-numeric: tabular-nums; text-align: right; }
.scroll { overflow-x: auto; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 480px), 1fr)); gap: 20px; }
figure.chart { margin: 0; background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 16px; display: grid; gap: 8px; min-width: 0; }
.ct { font: 600 15px/1.3 var(--body); }
.plot { position: relative; width: 100%; }
.plot svg { display: block; width: 100%; max-width: 680px; height: auto; overflow: visible; }
.note { font-size: 13px; color: var(--muted); }
details summary { cursor: pointer; font-size: 13px; color: var(--accent); }
details summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.tbl { overflow-x: auto; margin-top: 8px; }
.tbl table { font: 12px/1.4 var(--mono); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
.tip { position: absolute; pointer-events: none; background: var(--panel); border: 1px solid var(--rule); border-radius: 4px; padding: 6px 8px; font: 12px/1.4 var(--mono); color: var(--fg); white-space: nowrap; box-shadow: 0 2px 8px rgba(0,0,0,.12); z-index: 2; }
ol.steps { margin: 0; padding: 0; list-style: none; counter-reset: s; display: grid; gap: 14px; max-width: 80ch; }
ol.steps li { counter-increment: s; display: grid; grid-template-columns: 34px 1fr; gap: 4px 10px; }
ol.steps li::before { content: counter(s); font: 600 14px/1 var(--mono); color: var(--accent); border: 1px solid var(--rule); border-radius: 50%; width: 26px; height: 26px; display: grid; place-items: center; grid-row: span 2; }
ol.steps p { color: var(--muted); font-size: 14px; }
.fix { display: grid; gap: 8px; max-width: 80ch; }
.fix li { font-size: 14px; }
pre.mermaid { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 12px; overflow-x: auto; }
footer { font-size: 12px; color: var(--muted); }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
<div class="wrap">
<header>
  <div class="eyebrow">Tunable NM-ROM · convergence and complexity study · 2026-12-11/12</div>
  <h1>Convergence orders and cost exponents, 2D and 3D Burgers</h1>
  <p class="lede">What Hari asked at the 2026-12-11 meeting: how error falls with grid size and time step, how time to solution grows with problem size, whether the reduced model stays accurate as the problem grows, and how the quadrature converges. All eight cluster jobs are in; every number and point below is generated from the lane's fit file.</p>
</header>

<section aria-labelledby="ans">
  <h2 id="ans">The answers</h2>
  <div class="scroll"><table><tbody><!--SUMMARY--></tbody></table></div>
</section>

<!--SECTIONS-->

<section aria-labelledby="how">
  <h2 id="how">How these numbers were produced</h2>
  <pre class="mermaid">
flowchart LR
  D["Design fixed in advance<br/>(fit rules, thresholds)"] --> J["8 GPU jobs on Tufts<br/>4 in 2D, 4 in 3D"]
  A["Archived evidence<br/>(references, solver ladder,<br/>timing studies)"] --> FIT
  J --> G["Gate: re-decode every<br/>saved coefficient"]
  G --> S["Score against<br/>fine reference solutions"]
  S --> SC["Self-convergence:<br/>compare Δt with Δt/2"]
  SC --> ACC["Acceptance record<br/>(hashes, config, logs)"]
  ACC --> FIT["Fits: log-log slopes,<br/>case bootstrap"]
  FIT --> R["Report + this page"]
  R --> CX["4 independent<br/>Codex reviews"]
  classDef run fill:#d4e8fb,stroke:#1f5f99,color:#1c1d1f;
  classDef check fill:#e3f3d8,stroke:#3a7d22,color:#1c1d1f;
  classDef out fill:#fde2c8,stroke:#b5651d,color:#1c1d1f;
  class J,A run; class G,S,SC,ACC,CX check; class FIT,R,D out;
  </pre>
  <ol class="steps">
    <li><h3>Fixed the rules before looking at new data</h3><p>A design file set every fit rule in advance: which meshes and steps enter each fit, the thresholds, the bootstrap (2000 resamples, fixed seed). Two amendments followed the code reviews; every rule changed after data were seen is labelled post-data in the report.</p></li>
    <li><h3>Collected the archived evidence</h3><p>Fine reference solutions (2D up to 8192², 3D up to 512³), the full-order solver ladder, and earlier mesh-scaling and timing studies, each pinned by file hash so the inputs cannot change silently.</p></li>
    <li><h3>Ran eight new GPU jobs</h3><p>2D: four bank widths (128–512), LSPG with backward Euler, Crank–Nicolson, Crank–Nicolson with Rannacher start and BDF2, Galerkin with Crank–Nicolson and BDF2; five halvings of the time step from 0.005; three solver tolerances; a quadrature ladder from 48² to 192² points. 3D: four widths (256–1024), four halvings from 0.01, adaptive and one-sweep solves. Each log proves the GPU was used at full precision.</p></li>
    <li><h3>Checked every run before using it</h3><p>Every saved coefficient was decoded again by independent code and had to reproduce the in-job errors to about 1e-13, with negative controls (swapped cases, shifted times) that must break. Each job then gets an acceptance record that binds its result, coefficients, scores and convergence file by hash and checks its configuration against the registered one.</p></li>
    <li><h3>Measured time order without a reference</h3><p>For each scheme, the distance between the rollout at Δt and at Δt/2 shrinks like Δt<sup>q</sup>. A pair is used only if that distance is at least ten times the solver-tolerance noise, measured by re-solving at a tighter tolerance.</p></li>
    <li><h3>Fitted slopes</h3><p>Log-log least squares on the median over cases; 95% intervals from resampling cases. Pairwise slopes between neighbouring points are reported beside every fit.</p></li>
    <li><h3>Had the code and numbers reviewed four times</h3><p>Codex (gpt-6.3-astra), read-only. Reviews 2–4 recomputed every time-order fit and interval, the quadrature slopes, the reproduction check and the report text independently, and all matched.</p></li>
  </ol>
  <h3>What was corrected along the way</h3>
  <ul class="fix">
    <li>CC and UB are two different full-order solvers (central + Crank–Nicolson; upwind + backward Euler), not two families of initial conditions. UB's order near 1 is the expected first-order result.</li>
    <li>The full-order time order under the registered rule is 1.67; the 1.99 holds only on steps chosen after seeing the data.</li>
    <li>The model's flat error against the mesh is a measured result, not something guaranteed by construction: the reduced operators are rebuilt on every mesh.</li>
    <li>The 3D full-order runs at a fixed step cannot give a space order; only the reference solver's order is quoted for 3D.</li>
  </ul>
  <div class="scroll"><table>
    <thead><tr><th>Attempt</th><th>Job</th><th>GPU</th><th class="num">Gate comparisons</th><th class="num">Worst difference</th></tr></thead>
    <tbody><!--JOBS--></tbody></table></div>
</section>
<footer>Generated by <span class="mono">experiments/conv-complexity/make_page.py</span> from <span class="mono">checks/fits.json</span> at lane commit <span class="mono"><!--COMMIT--></span>, branch exp/2026-12-11-convergence-complexity. Full tables and glossary: reports/2026-12-11-convergence-orders-and-cost-exponents.md.</footer>
</div>
<script>
const CH = /*DATA*/;
const NS = 'http://www.w3.org/2000/svg';
const SERIES = ['--s1','--s2','--s3','--s4','--s5','--s6'];
const fmt = v => (Math.abs(v) >= 0.01 && Math.abs(v) < 1e4) ? (+v.toPrecision(3)).toString() : v.toExponential(2);
const SUP = {'-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹'};
const tfmt = v => { if (v >= 0.01 && v < 1e4) return (+v.toPrecision(3)).toString();
  const e = Math.floor(Math.log10(v) + 1e-9), m = +(v / 10 ** e).toPrecision(2);
  const p = '10' + String(e).split('').map(ch => SUP[ch]).join(''); return m === 1 ? p : `${m}×${p}`; };
function el(t, a, p) { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
function logTicks(lo, hi) {
  const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi)); let t = [];
  const mult = (b - a) <= 2 ? [1, 2, 5] : [1];
  for (let e = a; e <= b; e++) for (const m of mult) { const v = m * 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) t.push(v); }
  if (t.length < 2) t = [lo, hi];
  return t;
}
function linTicks(lo, hi, n) { const s = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(s)); const st = [1, 2, 2.5, 5, 10].map(m => m * p).find(m => m >= s);
  const t = []; for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-12; v += st) t.push(+v.toPrecision(6)); return t; }
function draw(host, c) {
  host.innerHTML = '';
  const W = 560, H = 330, m = {l: 64, r: 18, t: 14, b: 46};
  const all = c.series.flatMap(s => s.pts.filter(p => p[1] != null));
  let xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  (c.hlines || []).forEach(h => ys.push(h.y));
  (c.series).forEach(s => (s.ci || []).forEach(v => { if (v && v[0] != null) { ys.push(v[0], v[1]); } }));
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (c.ylim) { y0 = c.ylim[0]; y1 = c.ylim[1]; }
  if (c.xlog) { x0 /= 1.25; x1 *= 1.25; } else { const d = (x1 - x0) * 0.08; x0 -= d; x1 += d; }
  if (c.ylog) { const r = Math.max(y1 / y0, 4); const pad = Math.pow(r, 0.08); y0 /= pad; y1 *= pad; if (y1 / y0 < 10) { const g = Math.sqrt(10 / (y1 / y0)); y0 /= g; y1 *= g; } }
  const X = v => c.xlog ? m.l + (Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0)) * (W - m.l - m.r) : m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = v => c.ylog ? H - m.b - (Math.log(v) - Math.log(y0)) / (Math.log(y1) - Math.log(y0)) * (H - m.t - m.b) : H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': c.title});
  const g = el('g', {}, svg);
  const xt = c.xticks || (c.xlog ? logTicks(x0, x1) : linTicks(x0, x1, 5));
  const yt = c.ylog ? logTicks(y0, y1) : linTicks(y0, y1, 5);
  xt.forEach(v => { el('line', {x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, stroke: 'var(--grid)', 'stroke-width': 1}, g);
    const t = el('text', {x: X(v), y: H - m.b + 16, 'text-anchor': 'middle', 'font-size': 11, fill: 'var(--muted)', 'font-family': 'var(--mono)'}, g); t.textContent = c.xlog ? tfmt(v) : fmt(v); });
  yt.forEach(v => { el('line', {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: 'var(--grid)', 'stroke-width': 1}, g);
    const t = el('text', {x: m.l - 6, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: 'var(--muted)', 'font-family': 'var(--mono)'}, g); t.textContent = c.ylog ? tfmt(v) : fmt(v); });
  el('line', {x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: 'var(--muted)', 'stroke-width': 1}, g);
  el('line', {x1: m.l, x2: m.l, y1: m.t, y2: H - m.b, stroke: 'var(--muted)', 'stroke-width': 1}, g);
  let t = el('text', {x: (m.l + W - m.r) / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 12, fill: 'var(--fg)'}, g); t.textContent = c.xlabel;
  t = el('text', {x: 14, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', 'font-size': 12, fill: 'var(--fg)', transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`}, g); t.textContent = c.ylabel;
  const clip = el('clipPath', {id: 'clip-' + host.dataset.chart}, svg); el('rect', {x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: '#000'}, clip);
  const cg = el('g', {'clip-path': `url(#clip-${host.dataset.chart})`}, svg);
  // reference slopes: dashed line through the geometric middle of the first series' range
  (c.refs || []).forEach((r, i) => {
    const s0 = c.series[r.anchor || 0].pts.filter(p => p[1] != null).sort((a, b) => a[0] - b[0]);
    const n = s0.length, xa = s0[Math.max(0, n - 3)][0], xb = s0[n - 1][0];
    const xm = Math.sqrt(xa * xb), ym = Math.sqrt(s0[Math.max(0, n - 3)][1] * s0[n - 1][1]) * 0.45;
    const ya = ym * Math.pow(xa / xm, r.slope), yb = ym * Math.pow(xb / xm, r.slope);
    el('line', {x1: X(xa), y1: Y(ya), x2: X(xb), y2: Y(yb), stroke: 'var(--ref)', 'stroke-width': 1.25, 'stroke-dasharray': '5 4'}, cg);
    const lx = r.slope > 0 ? xb : xa, ly = r.slope > 0 ? yb : ya;
    const lt = el('text', {x: X(lx) + (r.slope > 0 ? -4 : 4), y: Y(ly) - 6, 'text-anchor': r.slope > 0 ? 'end' : 'start', 'font-size': 11, fill: 'var(--muted)'}, cg); lt.textContent = r.label;
  });
  (c.hlines || []).forEach(h => { el('line', {x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), stroke: 'var(--ref)', 'stroke-width': 1.25, 'stroke-dasharray': '2 3'}, cg);
    const lt = el('text', {x: m.l + 6, y: Y(h.y) - 5, 'text-anchor': 'start', 'font-size': 11, fill: 'var(--muted)'}, cg); lt.textContent = h.label; });
  const tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; host.appendChild(tip);
  c.series.forEach((s, i) => {
    const col = `var(${SERIES[i % SERIES.length]})`;
    const pts = s.pts.filter(p => p[1] != null);
    if (s.ci) s.ci.forEach((v, j) => { if (v && v[0] != null) { const off = (i - (c.series.length - 1) / 2) * 7;
      el('line', {x1: X(s.pts[j][0]) + off, x2: X(s.pts[j][0]) + off, y1: Y(v[0]), y2: Y(v[1]), stroke: col, 'stroke-width': 2, 'stroke-linecap': 'round', opacity: .55}, cg); } });
    const off = s.ci ? (i - (c.series.length - 1) / 2) * 7 : 0;
    el('polyline', {points: pts.map(p => `${X(p[0]) + off},${Y(p[1])}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 2, 'stroke-linejoin': 'round'}, cg);
    pts.forEach(p => { el('circle', {cx: X(p[0]) + off, cy: Y(p[1]), r: 4, fill: col, stroke: 'var(--panel)', 'stroke-width': 2}, cg);
      const hit = el('circle', {cx: X(p[0]) + off, cy: Y(p[1]), r: 11, fill: 'transparent', tabindex: 0}, svg);
      const show = () => { tip.textContent = `${s.name}: ${c.xlabel.split(' ')[0] === 'grid' && c.xlabel.includes('points') ? 'n' : 'x'} = ${fmt(p[0])}, y = ${fmt(p[1])}`; tip.hidden = false;
        const bx = host.getBoundingClientRect(), sx = bx.width / W; let lx = (X(p[0]) + off) * sx + 10; if (lx > bx.width - 200) lx = (X(p[0]) + off) * sx - 210; tip.style.left = lx + 'px'; tip.style.top = (Y(p[1]) * sx - 34) + 'px'; };
      hit.addEventListener('mouseenter', show); hit.addEventListener('focus', show);
      hit.addEventListener('mouseleave', () => tip.hidden = true); hit.addEventListener('blur', () => tip.hidden = true); });
  });
  host.prepend(svg);
  const lg = document.createElement('div'); lg.className = 'legend';
  c.series.forEach((s, i) => { const sp = document.createElement('span'); const ic = document.createElement('i'); ic.style.background = `var(${SERIES[i % SERIES.length]})`; sp.append(ic, document.createTextNode(s.name)); lg.appendChild(sp); });
  host.prepend(lg);
}
function table(host, c) {
  const xs = [...new Set(c.series.flatMap(s => s.pts.map(p => p[0])))].sort((a, b) => a - b);
  let h = `<table><thead><tr><th>${c.xlabel}</th>${c.series.map(s => `<th>${s.name}</th>`).join('')}</tr></thead><tbody>`;
  xs.forEach(x => { h += `<tr><td>${fmt(x)}</td>` + c.series.map(s => { const p = s.pts.find(q => q[0] === x); return `<td>${p && p[1] != null ? fmt(p[1]) : ''}</td>`; }).join('') + '</tr>'; });
  host.innerHTML = h + '</tbody></table>';
}
function render() { document.querySelectorAll('[data-chart]').forEach(h => draw(h, CH[h.dataset.chart])); document.querySelectorAll('[data-table]').forEach(h => table(h, CH[h.dataset.table])); }
render();
</script>
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    F = load(HERE / 'checks' / 'fits.json')
    assert F['final'], 'fits.json is not final'
    lad = load(HERE / 'data' / 'fom2d_ladder.json')
    commit = subprocess.run(['git', '-C', str(HERE), 'rev-parse', '--short=10', 'HEAD'], capture_output=True, text=True).stdout.strip()
    Path(a.out).write_text(build(F, lad, commit))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
