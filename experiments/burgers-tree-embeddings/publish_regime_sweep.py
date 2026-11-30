"""Generate the B9 regime-sweep report and plots from retained result JSON (no solves, no hand-typed numbers)."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
COL = ['#257de0', '#f47230', '#00b894', '#6a4ce2']          # one fixed colour per case
SHORT = ['A smooth', 'B pulse', 'C ridge', 'D two pulses']
pc = lambda x, d=3: '—' if x is None else f'{100*x:.{d}f}%'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 150})


def load(paths):
    rows = []; metas = []
    for p in paths:
        d = json.loads(Path(p).read_text()); assert d['status'] == 'complete', (p, d['status'])
        for r in d['rows']: r['_dir'] = str(Path(p).parent)
        rows += d['rows']; metas.append(d)
    return sorted(rows, key=lambda r: (r['case'], -r['nu'])), metas


def need(r, tol='0.01', kind='spectral'):
    return r['required_spectral_N'][tol] if kind == 'spectral' else r['required_fd_L'][kind][tol]


def top_fd(r, scheme):
    done = [f['L'] for f in r['fd'] if f['scheme'] == scheme and f.get('converged')]
    return max(done) if done else None


def seconds_at(r, n):
    s = next((x for x in r['spectral'] if x['N'] == n), None)
    return None if s is None else (s['seconds_warm'] if s['seconds_warm'] is not None else s['seconds_first'])


def plots(rows, assets):
    assets.mkdir(parents=True, exist_ok=True); cases = sorted({r['case'] for r in rows}); nus = sorted({r['nu'] for r in rows}, reverse=True)
    # 1. required resolution against viscosity
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind, title in [(axes[0], 'spectral', 'Spectral (modes per axis)'), (axes[1], 'central', 'Second-order finite difference (intervals per axis)')]:
        for c in cases:
            rr = [r for r in rows if r['case'] == c]; xs = [r['nu'] for r in rr]
            ys = [need(r, '0.01', kind) for r in rr]
            cap = [r['reference_N'] if kind == 'spectral' else (top_fd(r, kind) or 0)*2 for r in rr]
            yy = [y if y else k for y, k in zip(ys, cap)]
            ax.plot(xs, yy, '-', color=COL[c], lw=2, label=SHORT[c])
            for x, y, ok in zip(xs, yy, ys):
                ax.plot(x, y, 'o' if ok else '^', color=COL[c], ms=8, mfc=COL[c] if ok else 'white', mew=2)
        ax.set_xscale('log'); ax.set_yscale('log', base=2); ax.invert_xaxis(); ax.set_title(title, fontsize=11.5, loc='left')
        ax.set_xlabel('viscosity (lower = sharper)'); ax.set_yticks([32, 64, 128, 256, 512, 1024, 2048, 4096]); ax.set_yticklabels(['32', '64', '128', '256', '512', '1024', '2048', '4096'])
    axes[0].set_ylabel('smallest uniform resolution for 1% error'); axes[0].legend(frameon=False, fontsize=10)
    fig.suptitle('Lines that coincide are drawn on top of each other (B pulse lies under D two pulses on the left). Open triangles: not reached.', fontsize=10, x=.99, ha='right', color='#555')
    fig.tight_layout(); fig.savefig(assets/'required_resolution.png'); plt.close(fig)
    # 2. error against resolution, one panel per case
    fig, axes = plt.subplots(1, len(cases), figsize=(3.6*len(cases), 3.9), sharey=True)
    shade = plt.cm.Blues(np.linspace(.35, 1, len(nus)))
    for ax, c in zip(np.atleast_1d(axes), cases):
        for k, nu in enumerate(nus):
            r = next((r for r in rows if r['case'] == c and r['nu'] == nu), None)
            if r is None: continue
            pts = [(s['N'], s['worst_evolved_error']) for s in r['spectral'] if s.get('worst_evolved_error')]
            ax.plot([p[0] for p in pts], [max(p[1], 1e-9) for p in pts], '-o', color=shade[k], ms=4, lw=1.8, label=f'{nu:g}')
        ax.axhline(.01, color='#e0115f', ls='--', lw=1.3); ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_title(SHORT[c], fontsize=11.5, loc='left')
        ax.set_xlabel('spectral modes per axis'); ax.set_ylim(1e-7, 2)
    np.atleast_1d(axes)[0].set_ylabel('worst error at the five output times'); np.atleast_1d(axes)[-1].legend(title='viscosity', frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(assets/'error_vs_resolution.png'); plt.close(fig)
    # 3. localization of the coarse-solve error
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for c in cases:
        rr = [r for r in rows if r['case'] == c and r['error_localization_area_fraction'].get('64') is not None]
        ax.plot([r['nu'] for r in rr], [100*r['error_localization_area_fraction']['64'] for r in rr], '-o', color=COL[c], lw=2, label=SHORT[c])
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlabel('viscosity (lower = sharper)'); ax.set_ylabel('% of domain holding 90% of the\n64-mode solve\'s squared error'); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=10); fig.tight_layout(); fig.savefig(assets/'error_localization.png'); plt.close(fig)
    # 4. fields: reference at the final time and where the 64-mode solve is wrong, highest and lowest viscosity
    pick = [c for c in (2, 1) if c in cases] or cases[:1]
    fig, axes = plt.subplots(len(pick), 4, figsize=(13, 3.3*len(pick)), squeeze=False)
    for i, c in enumerate(pick):
        mine = sorted({r['nu'] for r in rows if r['case'] == c}, reverse=True)
        for j, nu in enumerate([mine[0], mine[-1]]):
            r = next(r for r in rows if r['case'] == c and r['nu'] == nu); z = np.load(Path(r['_dir'])/r['fields']['file'])
            a = axes[i][2*j]; im = a.imshow(z['reference'][-1].T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis'); a.set_title(f'{SHORT[c]}, viscosity {nu:g}: solution at t=0.25', fontsize=10, loc='left'); plt.colorbar(im, ax=a, fraction=.046)
            b = axes[i][2*j+1]; e = z['coarse_error'].T; m = float(np.abs(e).max()) or 1.
            im = b.imshow(e, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu_r', vmin=-m, vmax=m); b.set_title(f'{int(z["coarse_N"])}-mode solve minus reference, t={float(z["coarse_time"]):g}', fontsize=10, loc='left'); plt.colorbar(im, ax=b, fraction=.046)
            for q in (a, b): q.grid(False); q.set_xticks([]); q.set_yticks([])
    fig.tight_layout(); fig.savefig(assets/'fields_and_coarse_error.png'); plt.close(fig)


def report(rows, metas, out, assets):
    rel = assets.name; cases = sorted({r['case'] for r in rows})
    def cell(v, r, kind='spectral'):
        if v: return str(v)
        t = r['reference_N'] if kind == 'spectral' else top_fd(r, kind)
        return f'> {t//2 if kind == "spectral" else t}' if t else 'n/a'
    main = ['| Case | Viscosity | Spectral N for 1% | for 0.5% | for 0.1% | Central FD L for 1% | Upwind FD L for 1% | Reference N | Reference allowance | Reference converged |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        main.append(f"| {SHORT[r['case']]} | {r['nu']:g} | {cell(need(r), r)} | {cell(need(r, '0.005'), r)} | {cell(need(r, '0.001'), r)} | {cell(need(r, '0.01', 'central'), r, 'central')} | {cell(need(r, '0.01', 'upwind'), r, 'upwind')} | {r['reference_N']} | {pc(r['allowance'], 4)} | {r['reference_converged']} |")
    det = ['| Case | Viscosity | 64-mode error | 128-mode error | 256-mode error | 64-mode error on actual 4096² grid | Solve seconds at the 1% resolution | Area holding 90% of 64-mode error | Thinnest front estimate |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        e = {s['N']: s.get('worst_evolved_error') for s in r['spectral']}; w = r['actual4096_witness'].get('64'); n1 = need(r)
        thin = min(g['thickness'] for g in r['gradients'].values() if g['thickness'])
        loc = r['error_localization_area_fraction'].get('64')
        sec = seconds_at(r, n1) if n1 else None
        det.append(f"| {SHORT[r['case']]} | {r['nu']:g} | {pc(e.get(64))} | {pc(e.get(128))} | {pc(e.get(256), 4)} | {pc(max(w)) if w else '—'} | {'—' if sec is None else f'{sec:.2f}'} | {pc(loc, 1)} | {thin:.4f} |")
    cost = ['| Spectral modes per axis | Median warm solve seconds | Runs |', '|---:|---:|---:|']
    for n in sorted({s['N'] for r in rows for s in r['spectral']}):
        v = [seconds_at(r, n) for r in rows if seconds_at(r, n) is not None]
        cost.append(f'| {n} | {np.median(v):.2f} | {len(v)} |')
    hard = [r for r in rows if (need(r) or 10**9) >= 1024]; easy = all((need(r) or 10**9) <= 128 for r in rows)
    unconv = [r for r in rows if not r['reference_converged']]
    worst = max(rows, key=lambda r: need(r) or 10**9)
    low = min(r['nu'] for r in rows); base = max(r['nu'] for r in rows)
    need_base = max((need(r) or 10**9) for r in rows if r['nu'] == base)
    verdict = ('**Every case and viscosity reaches 1% with 128 spectral modes or fewer.** Under the registered rule, local refinement has no job on this equation in this range.' if easy else
               f"**{len(hard)} of {len(rows)} case/viscosity combinations need 1024 spectral modes or more for 1%** (or exceed the finest level run). Under the registered rule those are candidate test beds for local refinement, subject to the localization column." if hard else
               '**No combination needs 1024 modes for 1%, but some need more than 128.** Under the registered rule this is reported as measured, without advancing a method.')
    unconv_line = ('Every reference met the 0.1% allowance.' if not unconv else
                   f"References that did not meet the 0.1% allowance: {len(unconv)} of {len(rows)} (" + ', '.join(f"{SHORT[r['case']]} {r['nu']:g}" for r in unconv) + '); their thresholds are lower bounds.')
    lows = [r for r in rows if r['nu'] == low]
    low_spec = max(need(r) or r['reference_N'] for r in lows); low_central = max(need(r, '0.01', 'central') or 2*(top_fd(r, 'central') or 0) for r in lows)
    up = max(((f['worst_evolved_error'], f['L']) for r in lows for f in r['fd'] if f['scheme'] == 'upwind' and f.get('converged') and f['L'] == max(g['L'] for g in r['fd'] if g['scheme'] == 'upwind' and g.get('converged'))))
    low_upwind, low_upwind_L = up
    locs = [r['error_localization_area_fraction']['64'] for r in lows if r['case'] != 0]; loc_min, loc_max = min(locs), max(locs)
    fdcost = ['| Scheme | Intervals per axis | Median solve seconds | Runs |', '|---|---:|---:|---:|']
    for sch in ('central', 'upwind'):
        for L in sorted({f['L'] for r in rows for f in r['fd']}):
            v = [f['seconds_warm'] if f.get('seconds_warm') is not None else f['seconds_first'] for r in rows for f in r['fd'] if f['scheme'] == sch and f['L'] == L and 'skipped' not in f]
            if v: fdcost.append(f'| {sch} | {L} | {np.median(v):.2f} | {len(v)} |')
    jobs = ', '.join(f"{m['meta']['job']} (commit {(m['meta']['commit'] or 'local')[:9]}, {m['elapsed_seconds']:.0f} s)" for m in metas)
    text = f"""# Burgers regime sweep: what uniform resolution does 1% error need?

State of the numbers: final for this sweep. Generated by `publish_regime_sweep.py` from the retained B9 result JSON; classical solvers only, no ROM and no training. Registered design and decision rule: lane `configs/B9-REGIME-SWEEP.md`.

{verdict}

- At the study's current viscosity ({base:g}), the largest requirement for 1% is {need_base} spectral modes per axis.
- Hardest combination: {SHORT[worst['case']]} at viscosity {worst['nu']:g}, needing {cell(need(worst), worst)} modes for 1% (reference {worst['reference_N']}).
- {unconv_line}
- At the lowest viscosity ({low:g}): spectral needs up to {low_spec} modes, second-order central differences up to {low_central} intervals, and first-order upwind differences still have {pc(low_upwind, 1)} error at {low_upwind_L} intervals on the hardest case.
- The 64-mode solve's error at the lowest viscosity sits in {pc(loc_min, 1)} to {pc(loc_max, 1)} of the domain for the three localized cases.

![Smallest uniform resolution for 1% error against viscosity]({rel}/required_resolution.png)

## Required resolution

Equation $u_t + u\\,(u_x+u_y) = \\nu\\,(u_{{xx}}+u_{{yy}})$ on the unit square, zero boundary, end time 0.25. Error is the worst of the five evolved output times, relative to the reference at the same time, plus the reference allowance. "> N" means not met at the finest level available for comparison.

{chr(10).join(main)}

![Error against spectral resolution]({rel}/error_vs_resolution.png)

## Where the coarse solve is wrong

A small area fraction means the error of a coarse solve sits in a small part of the domain, which is the condition under which refining only there can pay.

{chr(10).join(det)}

![Area fraction holding most of the coarse-solve error]({rel}/error_localization.png)

![Solutions and coarse-solve error maps]({rel}/fields_and_coarse_error.png)

## Cost of the uniform spectral solve

Single-GPU solver seconds from these allocations (A100), warm where a repeat was affordable, otherwise first call including compilation. They exclude synthesis of a 4096-square output and are not a paired benchmark.

{chr(10).join(cost)}

Finite-difference Crank-Nicolson solves (implicit, Newton-Krylov), same caveats:

{chr(10).join(fdcost)}

## Limits

- Spectral sine methods are the strongest uniform comparator for this smooth-boundary problem. Low-order codes need more cells for the same error (finite-difference columns above), and no adaptive-mesh classical solver was run.
- Finite-difference errors are measured at the solver's own nodes; interpolating to a finer output grid adds error. Runs that did not converge or were skipped for time are excluded from the thresholds.
- Only four named initial conditions, one end time and one seedless definition each. This locates a regime; it does not test any tree or neural model, and it opens no sealed test data.
- Jobs: {jobs}.

## Glossary

- **Viscosity ($\\nu$):** the diffusion strength. Lower viscosity gives thinner, sharper fronts.
- **Spectral N / modes per axis:** the number of sine waves per direction in the uniform classical solve; comparable to grid points per direction.
- **FD L:** intervals per direction of a uniform finite-difference grid. Central = second-order; upwind = first-order, the kind of stencil the study's ROM operator uses.
- **Reference N:** the finest spectral level run; all errors are measured against it.
- **Reference allowance:** how much the reference itself still changes (difference from the next-coarser level plus a half-time-step check). Added to every error before testing a threshold.
- **Reference converged:** allowance at or below 0.1%.
- **Actual 4096² grid:** the same error measured on a 4096-by-4096 uniform output grid, as a witness for the coefficient-space number.
- **Area holding 90% of the error:** sort grid cells by squared error of the 64-mode solve; the fraction of the domain needed to collect 90% of it.
- **Thinnest front estimate:** (range of the solution) / (largest gradient), the minimum over saved times; roughly the width of the sharpest feature in domain units.
"""
    Path(out).write_text(text); print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--results', nargs='+', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--assets', required=True); a = ap.parse_args()
    rows, metas = load(a.results); plots(rows, Path(a.assets)); report(rows, metas, a.out, Path(a.assets))
