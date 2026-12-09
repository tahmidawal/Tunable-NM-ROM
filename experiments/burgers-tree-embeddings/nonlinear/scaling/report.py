"""Tables, fits and figures of the scaling study from saved JSON. Writes nonlinear/scaling/TABLES.md and figures/*.png.

  python nonlinear/scaling/report.py   (inputs: data/sc2d1_scaling.json = results/sc2d1/output/scaling.json; data/sc3d1/*.json = results/sc3d1/output)
"""
import os, json, argparse, glob
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); LANE = os.path.dirname(os.path.dirname(HERE))
PARTS = ['stepping', 'setup', 'adapt', 'decode', 'total']
COL = dict(stepping='#257de0', setup='#f47230', adapt='#00b894', decode='#f2a600', total='#3d3d3d')
MK = dict(decoder='o', poly3='s')
NAME = dict(decoder='trained-leaf tree', poly3='polynomial tree (degree 3)')

# Tunable NM-ROM, frozen-checkpoint mesh transfer, 2D Burgers (reports/2026-09-19-paper-results.md, Table 14; NVIDIA A100-PCIE-40GB)
NMROM = dict(intervals=[64, 128, 256, 512, 1024], cached=[44.2, 44.7, 44.7, 45.1, 43.6], device=[48.5, 46.5, 48.2, 47.4, 50.1], query=[50.4, 48.1, 50.6, 53.7, 76.8],
             err=[10.8570, 6.5431, 4.5546, 3.7168, 3.8847])
# Tunable NM-ROM, 3D Burgers off-mesh quadrature (reports/2026-10-01-burgers3d-offmesh-quadrature.md section 5), R' = 256, selected rule lat4096
NMROM3 = dict(mesh=[64, 128, 256], jac=[0.173, 0.141, 0.139], query=[11.1, 12.1, 33.0])


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = (x > 0) & (y > 0)
    if ok.sum() < 2: return float('nan')
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


def cost(r, part, M='1024'):
    if part == 'decode': return r['grids'][M]['decode_warm']
    if part == 'total': return r['warm']['wall']+r['grids'][M]['decode_warm']
    return r['warm'][part]


def deepest(r):
    lv = {**{int(k): v for k, v in r['mean_by_level']['poly'].items()}}
    for k, v in r['mean_by_level']['dec'].items(): lv[int(k)] = lv.get(int(k), 0)+v
    lv = {k: v for k, v in lv.items() if v > 1e-9}; L = max(lv); return L, lv[L], lv


def fmt(v, d=3):
    return '-' if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f'{v:.{d}f}' if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--r2d', default=f'{HERE}/data/sc2d1_scaling.json'); ap.add_argument('--r3d', default=f'{HERE}/data/sc3d1'); a = ap.parse_args()
    J = json.load(open(a.r2d)); rows = [r for r in J['rows'] if r['status'] == 'ok']; bad = [r for r in J['rows'] if r['status'] != 'ok']
    os.makedirs(f'{HERE}/figures', exist_ok=True); out = []; P = out.append; fits = {}
    cases = sorted({r['case'] for r in rows})
    P(f"GPU of every 2D table: {J['meta']['gpu']} (one job, both methods, same process sequence). Warm = median of solves 2 and 3 in a fresh solver; cold = solve 1 (includes compilation). "
      f"Decode = rendering the six saved states on a 1024^2 grid (warm). Error = relative L2, worst of the five evolved outputs, on the 1024^2 grid against the spectral reference.\n")
    if bad: P('Rows that did not finish: '+'; '.join(f"{r['case']} {r['method']} lmax {r['lmax']} tol {r['tol']}: {r['status']} {r.get('error', '')[:120]}" for r in bad)+'\n')
    for part, title, xkey in (('a', 'Sweep (a): fixed tolerance, deeper allowed level', 'lmax'), ('b', 'Sweep (b): fixed deepest level, tighter tolerance', 'tol')):
        P(f'\n### {title}\n')
        P('| case | method | lmax | tolerance | error | unknowns | leaves | deepest level: leaves there | decoder leaves | smallest leaf | steps | stepping s | setup s | adapt s | decode s | warm total s | cold s |')
        P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for r in sorted([r for r in rows if r['part'] == part], key=lambda r: (r['case'], r['method'], r['lmax'], -float(r['tol']))):
            L, nL, _ = deepest(r)
            P(f"| {r['case']} | {NAME[r['method']]} | {r['lmax']} | {r['tol'] if r['method'] == 'poly3' else r['cfg'].split(',')[0][7:]+' / '+r['cfg'].split(',')[1][10:]} | {100*r['worst_evolved']:.2f}% | {r['mean_unknowns']:,.0f} | {r['mean_leaves']:.0f} | {L}: {nL:.0f} | {r['mean_decoder_leaves']:.0f} | 1/{round(1/r['smallest_leaf'])} | {r['steps']} | "
              f"{r['warm']['stepping']:.3f} | {r['warm']['setup']:.3f} | {r['warm']['adapt']:.3f} | {r['grids']['1024']['decode_warm']:.3f} | {cost(r, 'total'):.3f} | {r['cold']['wall']:.1f} |")
    # ---------------------------------------------------------------- slopes, sweep a
    P('\n### Fitted slopes, sweep (a): cost ~ (2^lmax)^alpha\n')
    P('Least-squares line through log cost against log 2^lmax (per-axis allowed resolution; a uniform grid at that resolution has 4^lmax cells). Points listed as lmax: value.\n')
    P('| case | method | lmax range | quantity | alpha | points |'); P('|---|---|---|---|---|---|')
    for c in cases:
        for m, rngs in (('decoder', [(4, 6), (6, 9)]), ('poly3', [(4, 9), (6, 9)])):
            for lo, hi in rngs:
                rr = sorted([r for r in rows if r['part'] == 'a' and r['case'] == c and r['method'] == m and lo <= r['lmax'] <= hi], key=lambda r: r['lmax'])
                if len(rr) < 2: continue
                x = [2.**r['lmax'] for r in rr]
                q = {p: [cost(r, p) for r in rr] for p in PARTS}; q['cold'] = [r['cold']['wall'] for r in rr]; q['leaves'] = [r['mean_leaves'] for r in rr]; q['unknowns'] = [r['mean_unknowns'] for r in rr]
                q['deepest-level leaves'] = [deepest(r)[1] for r in rr]; q['steps'] = [r['steps'] for r in rr]; q['error'] = [r['worst_evolved'] for r in rr]
                for k, v in q.items():
                    s = slope(x, v); fits[(c, m, f'{lo}-{hi}', k)] = s
                    P(f"| {c} | {NAME[m]} | {lo}-{hi} | {k} | {s:+.2f} | {', '.join(f'{r['lmax']}: {fmt(float(y), 3 if k not in ('leaves', 'unknowns', 'deepest-level leaves', 'steps') else 0)}' for r, y in zip(rr, v))} |")
    # ---------------------------------------------------------------- steps against smallest leaf (all rows)
    P('\n### Explicit time step: steps against the smallest leaf (all 2D rows of both sweeps)\n')
    P('| method | case | alpha of steps against 1/(smallest leaf) | points (1/h: steps) |'); P('|---|---|---|---|')
    for m in ('decoder', 'poly3'):
        for c in cases:
            rr = [r for r in rows if r['method'] == m and r['case'] == c]; x = [1/r['smallest_leaf'] for r in rr]; y = [r['steps'] for r in rr]; s = slope(x, y); fits[(c, m, 'steps-h')] = s
            P(f"| {NAME[m]} | {c} | {s:+.2f} | {', '.join(f'{round(a_)}: {b_}' for a_, b_ in sorted(zip(x, y)))} |")
    # ---------------------------------------------------------------- slopes, sweep b
    P('\n### Fitted slopes, sweep (b): cost ~ (1/error)^beta and ~ (1/smallest leaf)^alpha\n')
    P('| case | method | quantity | beta (against 1/error) | alpha (against 1/smallest leaf) | points (error %: value) |'); P('|---|---|---|---|---|---|')
    for c in cases:
        for m in ('decoder', 'poly3'):
            rr = sorted([r for r in rows if r['part'] == 'b' and r['case'] == c and r['method'] == m], key=lambda r: -r['worst_evolved'])
            if len(rr) < 2: continue
            xe = [1/r['worst_evolved'] for r in rr]; xh = [1/r['smallest_leaf'] for r in rr]
            for k in ('stepping', 'setup', 'adapt', 'decode', 'total', 'leaves', 'steps'):
                v = [r['mean_leaves'] for r in rr] if k == 'leaves' else [r['steps'] for r in rr] if k == 'steps' else [cost(r, k) for r in rr]
                fits[(c, m, 'b', k)] = (slope(xe, v), slope(xh, v))
                P(f"| {c} | {NAME[m]} | {k} | {slope(xe, v):+.2f} | {slope(xh, v):+.2f} | {', '.join(f'{100*r['worst_evolved']:.2f}: {fmt(float(y), 3 if k not in ('leaves', 'steps') else 0)}' for r, y in zip(rr, v))} |")
    # ---------------------------------------------------------------- counterfactual: frozen representation, finer output/scoring grid
    P('\n### Counterfactual: representation frozen at the coarsest adequate lmax, only the output/scoring grid refined\n')
    P('Coarsest adequate lmax = smallest lmax of sweep (a) whose 1024^2 error is within 10% of the best error of that method and case. The solve is not rerun: its cost is the same at every output grid by construction. Reference evaluated on the same grid.\n')
    P('| case | method | lmax | solve warm s (fixed) | output grid M | error | decode s (6 outputs) | decode share of the whole query |'); P('|---|---|---|---|---|---|---|---|')
    cf = {}
    for c in cases:
        for m in ('decoder', 'poly3'):
            rr = sorted([r for r in rows if r['part'] == 'a' and r['case'] == c and r['method'] == m], key=lambda r: r['lmax'])
            if not rr: continue
            best = min(r['worst_evolved'] for r in rr); r = next(r for r in rr if r['worst_evolved'] <= 1.1*best); Ms = sorted(int(k) for k in r['grids'])
            for M in Ms:
                g = r['grids'][str(M)]; P(f"| {c} | {NAME[m]} | {r['lmax']} | {r['warm']['wall']:.3f} | {M} | {100*g['worst_evolved']:.3f}% | {g['decode_warm']:.3f} | {g['decode_warm']/(g['decode_warm']+r['warm']['wall']):.0%} |")
            cf[(c, m)] = (r, Ms); s = slope(Ms, [r['grids'][str(M)]['decode_warm'] for M in Ms]); fits[(c, m, 'decode-M')] = s
            s_hi = slope(Ms[-3:], [r['grids'][str(M)]['decode_warm'] for M in Ms[-3:]]); fits[(c, m, 'decode-M-hi')] = s_hi
            P(f"| {c} | {NAME[m]} | slope of decode against M | | all grids: {s:+.2f}; three finest: {s_hi:+.2f} | | | |")
    # ---------------------------------------------------------------- NM-ROM
    P('\n### Tunable NM-ROM, as reported (not rerun; different GPU, so only slopes are compared)\n')
    x = NMROM['intervals']
    for k, lab in (('cached', 'reduced solve, dense input/output excluded ("cached ms")'), ('device', 'device ms'), ('query', 'complete query (projection of u0 + solve + decoding)')):
        s = slope(x, NMROM[k]); fits[('nmrom', k)] = s; P(f"- 2D Burgers, Table 14 of reports/2026-09-19-paper-results.md (A100-PCIE-40GB), {lab}: alpha = {s:+.2f} over intervals {x} ({NMROM[k]} ms); over the two finest meshes {slope(x[-2:], NMROM[k][-2:]):+.2f}.")
    io = [q-c for q, c in zip(NMROM['query'], NMROM['cached'])]; s = slope(x[2:], io[2:]); fits[('nmrom', 'io')] = s
    P(f"- Same table, query minus cached (dense input/output): {[round(v, 1) for v in io]} ms; alpha over 256..1024 = {s:+.2f} (a dense field costs alpha = 2 per axis in 2D in the limit).")
    x3 = NMROM3['mesh']; P(f"- 3D Burgers, reports/2026-10-01-burgers3d-offmesh-quadrature.md section 5 (R' = 256, lat4096): advection Jacobian ms {NMROM3['jac']} alpha = {slope(x3, NMROM3['jac']):+.2f}; complete query ms {NMROM3['query']} alpha = {slope(x3, NMROM3['query']):+.2f} (64..256), {slope(x3[1:], NMROM3['query'][1:]):+.2f} (128..256).")
    # ---------------------------------------------------------------- 3D
    f3 = sorted(glob.glob(f'{a.r3d}/*.json'))
    if f3:
        P('\n### 3D Burgers (dev3B pulse, nu = 0.002): cost against the deepest allowed level\n')
        rows3 = [x_ for f in f3 for x_ in json.load(open(f))['rows']]; gpu3 = {json.load(open(f))['meta'].get('gpu') for f in f3}
        P(f'GPU: {", ".join(map(str, gpu3))}; one job, run with the unchanged nonlinear/d3/run3.py. Error on the 256^3 grid. Warm = last of 3 solves.\n')
        P('| method | setting | error | unknowns | leaves | smallest leaf | steps | warm s | of which time loop s | setup s | cold s |'); P('|---|---|---|---|---|---|---|---|---|---|---|')
        for r in rows3:
            if not r.get('ok'): P(f"| {r['method']} | {r['setting']} | failed: {r.get('error', '')[:100]} |||||||||"); continue
            inf = r.get('info', {})
            P(f"| {r['method']} | {r['setting']} | {100*r['worst']:.2f}% | {r['unknowns']:,.0f} | {r['leaves']:.0f} | 1/{round(1/r['smallest_leaf'])} | {r['steps']} | {r['warm_seconds']:.2f} | {fmt(inf.get('loop_seconds'), 2)} | {fmt(inf.get('init_seconds'), 2)} | {r['cold_seconds']:.1f} |")
        def lm(r):
            s = r['setting']; return int(s.split('deepest ')[1]) if 'deepest' in s else int(s.split('lmax=')[1].split(',')[0])
        P('')
        for lab, sel in (('polynomial octree', lambda r: r['method'].startswith('polynomial tree')), ('trained octree, decoder levels 3 only (dhi=3)', lambda r: r['method'] == 'decoder tree' and 'dhi=3' in r['setting']),
                         ('trained octree, decoder levels 3..lmax-1', lambda r: r['method'] == 'decoder tree' and ('dhi=3,lmax=4' in r['setting'] or 'dhi=3' not in r['setting']))):
            rr = sorted([r for r in rows3 if r.get('ok') and sel(r)], key=lm)
            if len(rr) >= 2:
                x = [2.**lm(r) for r in rr]; s = slope(x, [r['warm_seconds'] for r in rr]); fits[('3d', lab)] = s
                P(f"- {lab}: alpha of warm seconds against 2^lmax = {s:+.2f} over lmax {[lm(r) for r in rr]} (warm s {[round(r['warm_seconds'], 2) for r in rr]}; leaves {[round(r['leaves']) for r in rr]}; steps {[r['steps'] for r in rr]}; error {[round(100*r['worst'], 2) for r in rr]}%).")
    # ---------------------------------------------------------------- summary slope table, inserted into REPORT.md
    S = ['| method | case | sweep | x (resolution) | stepping | setup | adapt | decode (1024^2) | total warm | leaves | steps | error at the ends | points (x: total s) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in cases:
        for m in ('decoder', 'poly3'):
            for lo, hi in ((4, 9),):
                rr = sorted([r for r in rows if r['part'] == 'a' and r['case'] == c and r['method'] == m and lo <= r['lmax'] <= hi], key=lambda r: r['lmax']); x = [2.**r['lmax'] for r in rr]
                f = lambda v: f'{slope(x, v):+.2f}'
                S.append(f"| {NAME[m]} | {c} | (a) tol fixed, lmax {lo}-{hi} | 2^lmax | {f([cost(r, 'stepping') for r in rr])} | {f([cost(r, 'setup') for r in rr])} | {f([cost(r, 'adapt') for r in rr])} | {f([cost(r, 'decode') for r in rr])} | {f([cost(r, 'total') for r in rr])} | {f([r['mean_leaves'] for r in rr])} | {f([r['steps'] for r in rr])} | {100*rr[0]['worst_evolved']:.2f}% -> {100*rr[-1]['worst_evolved']:.2f}% | {', '.join(f"{r['lmax']}: {cost(r, 'total'):.2f}" for r in rr)} |")
            rb = sorted([r for r in rows if r['part'] == 'b' and r['case'] == c and r['method'] == m], key=lambda r: -r['worst_evolved']); x = [1/r['smallest_leaf'] for r in rb]
            f = lambda v: f'{slope(x, v):+.2f}'
            S.append(f"| {NAME[m]} | {c} | (b) lmax fixed ({rb[0]['lmax']}), tol tightened | 1/smallest leaf | {f([cost(r, 'stepping') for r in rb])} | {f([cost(r, 'setup') for r in rb])} | {f([cost(r, 'adapt') for r in rb])} | {f([cost(r, 'decode') for r in rb])} | {f([cost(r, 'total') for r in rb])} | {f([r['mean_leaves'] for r in rb])} | {f([r['steps'] for r in rb])} | {100*rb[0]['worst_evolved']:.2f}% -> {100*rb[-1]['worst_evolved']:.2f}% | {', '.join(f"{round(1/r['smallest_leaf'])}: {cost(r, 'total'):.2f}" for r in rb)} |")
            S.append(f"| {NAME[m]} | {c} | (b) same rows | 1/error | | | | | {slope([1/r['worst_evolved'] for r in rb], [cost(r, 'total') for r in rb]):+.2f} | | | | |")
            if (c, m) in cf:
                r, Ms = cf[(c, m)]; S.append(f"| {NAME[m]} | {c} | frozen tree (lmax {r['lmax']}), output grid refined | M (output grid), 2048-4096 | 0 (not rerun) | 0 | 0 | {slope(Ms[-2:], [r['grids'][str(M)]['decode_warm'] for M in Ms[-2:]]):+.2f} | | | | {100*r['grids'][str(Ms[0])]['worst_evolved']:.3f}% -> {100*r['grids'][str(Ms[-1])]['worst_evolved']:.3f}% | {', '.join(f"{M}: {r['warm']['wall']+r['grids'][str(M)]['decode_warm']:.2f}" for M in Ms)} |")
    x = NMROM['intervals']; io = [q-c_ for q, c_ in zip(NMROM['query'], NMROM['cached'])]
    S.append(f"| Tunable NM-ROM (reported, A100-40GB) | 2D Burgers, Table 14 | mesh ladder, frozen weights | mesh intervals 64-1024 | {slope(x, NMROM['cached']):+.2f} (cached solve) | | | {slope(x[2:], io[2:]):+.2f} (input+output, 256-1024) | {slope(x, NMROM['query']):+.2f} ({slope(x[-2:], NMROM['query'][-2:]):+.2f} over 512-1024) | | | {NMROM['err'][0]:.2f}% -> {NMROM['err'][-1]:.2f}% | {', '.join(f'{a_}: {b_/1e3:.3f}' for a_, b_ in zip(x, NMROM['query']))} |")
    tpl = open(f'{HERE}/REPORT.template.md').read() if os.path.exists(f'{HERE}/REPORT.template.md') else None
    if tpl: open(f'{HERE}/REPORT.md', 'w').write(tpl.replace('{{SLOPES}}', '\n'.join(S)))
    open(f'{HERE}/TABLES.md', 'w').write('# Scaling study: generated tables\n\nGenerated by `nonlinear/scaling/report.py` from saved JSON. Do not edit by hand.\n\n'+'\n'.join(out)+'\n')
    json.dump({' | '.join(map(str, k)): v for k, v in fits.items()}, open(f'{HERE}/fits.json', 'w'), indent=1)
    # ---------------------------------------------------------------- figures
    fig, AX = plt.subplots(2, len(cases)+1, figsize=(5.4*(len(cases)+1), 9.0), constrained_layout=True)
    for j, c in enumerate(cases):
        for m, ls in (('decoder', '-'), ('poly3', '--')):
            rr = sorted([r for r in rows if r['part'] == 'a' and r['case'] == c and r['method'] == m], key=lambda r: r['lmax'])
            for p in PARTS:
                AX[0, j].plot([2**r['lmax'] for r in rr], [cost(r, p) for r in rr], ls=ls, marker=MK[m], ms=6, lw=2, color=COL[p], label=f'{NAME[m]}: {p}')
            rb = sorted([r for r in rows if r['part'] == 'b' and r['case'] == c and r['method'] == m], key=lambda r: -r['worst_evolved'])
            for p in PARTS:
                AX[1, j].plot([1/r['smallest_leaf'] for r in rb], [cost(r, p) for r in rb], ls=ls, marker=MK[m], ms=6, lw=2, color=COL[p])
            for r in rb:
                AX[1, j].annotate(f"{100*r['worst_evolved']:.2f}%", (1/r['smallest_leaf'], cost(r, 'total')), textcoords='offset points', xytext=(4, 4 if m == 'decoder' else -10), fontsize=7, color='#555')
        AX[0, j].axvspan(2**6*1.03, 2**9*1.15, color='#9c9c9c', alpha=.12, lw=0); AX[0, j].text(.62, .03, 'decoder range ends at level 6', transform=AX[0, j].transAxes, fontsize=8, color='#555')
        AX[0, j].set_xlabel('allowed per-axis resolution 2^lmax'); AX[0, j].set_title(f'(a) {c}: fixed tolerance, deeper lmax', fontsize=10)
        AX[1, j].set_xlabel('used per-axis resolution 1 / smallest leaf'); AX[1, j].set_title(f'(b) {c}: tighter tolerance (labels: error)', fontsize=10)
        for ax in AX[:, j]: ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_ylabel('seconds (warm, A100 80GB)'); ax.grid(alpha=.25, lw=.5)
    ax = AX[0, -1]; x = NMROM['intervals']; io = [q-c for q, c in zip(NMROM['query'], NMROM['cached'])]
    ax.plot(x, [v/1e3 for v in NMROM['cached']], '-^', color=COL['stepping'], lw=2, label='NM-ROM: reduced solve (cached)')
    ax.plot(x, [v/1e3 for v in io], '-^', color=COL['decode'], lw=2, label='NM-ROM: dense input + output')
    ax.plot(x, [v/1e3 for v in NMROM['query']], '-^', color=COL['total'], lw=2, label='NM-ROM: complete query')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('mesh intervals per axis'); ax.set_ylabel('seconds'); ax.set_title('Tunable NM-ROM 2D Burgers, as reported\n(other GPU: compare slopes only)', fontsize=10); ax.grid(alpha=.25, lw=.5); ax.legend(fontsize=8)
    AX[1, -1].axis('off'); h, l = AX[0, 0].get_legend_handles_labels(); AX[1, -1].legend(h, l, loc='center', fontsize=9, title='solid = trained leaves, dashed = polynomial', title_fontsize=9)
    fig.savefig(f'{HERE}/figures/cost_vs_resolution.png', dpi=130); plt.close(fig)
    # counts and counterfactual
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True); cc = {cases[0]: '#257de0', cases[-1]: '#f47230'}
    for c in cases:
        for m, ls in (('decoder', '-'), ('poly3', '--')):
            rr = sorted([r for r in rows if r['part'] == 'a' and r['case'] == c and r['method'] == m], key=lambda r: r['lmax']); x = [2**r['lmax'] for r in rr]
            axs[0].plot(x, [r['mean_leaves'] for r in rr], ls=ls, marker=MK[m], color=cc[c], lw=2, label=f'{c}, {NAME[m]}')
            rb = [r for r in rows if r['case'] == c and r['method'] == m]; o = np.argsort([1/r['smallest_leaf'] for r in rb])
            axs[1].plot([1/rb[i]['smallest_leaf'] for i in o], [rb[i]['steps'] for i in o], ls='none', marker=MK[m], ms=7, color=cc[c], label=f'{c}, {NAME[m]}')
            if (c, m) in cf:
                r, Ms = cf[(c, m)]; axs[2].plot(Ms, [r['grids'][str(M)]['decode_warm'] for M in Ms], ls=ls, marker=MK[m], color=cc[c], lw=2, label=f'{c}, {NAME[m]}: decode (lmax {r["lmax"]})')
                axs[2].plot(Ms, [r['warm']['wall']]*len(Ms), ls=ls, color=cc[c], lw=1, alpha=.6)
    x = np.asarray([16, 512.]); axs[0].plot(x, 30*x/16, ':', color='#9c9c9c', label='slope 1 (front)'); axs[0].plot(x, 30*(x/16)**2, '-.', color='#9c9c9c', label='slope 2 (whole grid)')
    axs[1].plot(x, 60*x/16, ':', color='#9c9c9c', label='slope 1'); axs[1].plot(x, 60*(x/16)**2, '-.', color='#9c9c9c', label='slope 2')
    for ax, t, xl, yl in ((axs[0], 'leaves (time-averaged) against allowed resolution', 'allowed per-axis resolution 2^lmax', 'leaves'), (axs[1], 'explicit RK4 steps against the smallest leaf', '1 / smallest leaf width', 'time steps to t = 0.25'),
                          (axs[2], 'frozen representation: decode cost against output grid\n(thin lines: the solve, unchanged)', 'output grid M (M^2 points)', 'seconds (warm)')):
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_title(t, fontsize=10); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.25, lw=.5); ax.legend(fontsize=7)
    fig.savefig(f'{HERE}/figures/counts_and_counterfactual.png', dpi=130); plt.close(fig)
    print('\n'.join(out))


if __name__ == '__main__':
    main()
