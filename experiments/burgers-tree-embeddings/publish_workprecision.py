"""B12 report: error against work for the adaptive tree solver and the classical solvers (retained JSON only)."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publish_benchmark import DEV, SHORT, pc, num, sec
from publish_solver import solver_rows

H = Path(__file__).resolve().parent; R = H/'results'
J = lambda p: json.loads(Path(p).read_text())
C = dict(ours='#d10f58', old='#f08bb0', amr='#f47230', uni='#9aa1ad', spec='#257de0', fd='#00b894')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 150})
LOC = DEV[1:]


def classical(nu=.001):
    out = {c: dict(spec=[], fd=[]) for c in DEV}
    for r in J(R/'b9sweepA/output/result.json')['rows']+J(R/'b9sweepB/output/result.json')['rows']:
        if abs(r['nu']-nu) > 1e-12: continue
        c = DEV[r['case']]
        for s in r['spectral']:
            if s.get('worst_evolved_error'): out[c]['spec'].append(((s['N']-1)**2, s['worst_evolved_error']+r['allowance'], s['seconds_warm'] if s.get('seconds_warm') is not None else s['seconds_first']))
        for f in r['fd']:
            if f['scheme'] == 'central' and f.get('converged'): out[c]['fd'].append(((f['L']-1)**2, f['worst_evolved_error'], f['seconds_warm'] if f.get('seconds_warm') is not None else f['seconds_first']))
    for r in J(R/'b10basilisk/output2d_nu0.001/result.json')['rows']:
        if r.get('status') != 'ok': continue
        out[r['case']].setdefault('uni' if r['uniform'] else 'amr', []).append((r['mean_cells'], r['worst_evolved'], r['solver_seconds']))
    return out


def frontier(points):
    """Lower-left envelope: for each error level, the least work that reached it."""
    best = []; pts = sorted(points, key=lambda p: p[0])
    for w, e in pts:
        if not best or e < best[-1][1]: best.append((w, e))
    return best


def work_at(points, target):
    ok = [w for w, e in points if e <= target]
    return min(ok) if ok else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--jobs', nargs='+', required=True); ap.add_argument('--previous', nargs='*', default=[]); a = ap.parse_args()
    assets = Path(a.assets); assets.mkdir(parents=True, exist_ok=True); rel = assets.name
    rows = [r for r in solver_rows(a.jobs) if r['adapt'] and r['shapes'] == 'poly21']; old = [r for r in solver_rows(a.previous) if r['adapt'] and r['shapes'] == 'poly21']
    cl = classical(); gpus = sorted({J(R/j/'output/result.json')['meta']['devices'][0] for j in a.jobs if (R/j/'output/result.json').exists()})
    series = [('Ours, adaptive tree (this round)', C['ours'], 's', lambda c, k: [(r[k], r['worst_evolved']) for r in rows if r['case'] == c]),
              ('Ours, previous round', C['old'], 'D', lambda c, k: [(r[k], r['worst_evolved']) for r in old if r['case'] == c]),
              ('Adaptive mesh, Basilisk (1 CPU core)', C['amr'], '^', lambda c, k: [(p[0] if k == 'mean_unknowns' else p[2], p[1]) for p in cl[c].get('amr', [])]),
              ('Uniform finite volume, Basilisk (1 CPU core)', C['uni'], 'v', lambda c, k: [(p[0] if k == 'mean_unknowns' else p[2], p[1]) for p in cl[c].get('uni', [])]),
              ('Uniform spectral (GPU)', C['spec'], 'o', lambda c, k: [(p[0] if k == 'mean_unknowns' else p[2], p[1]) for p in cl[c]['spec']]),
              ('Uniform central differences (GPU)', C['fd'], 'P', lambda c, k: [(p[0] if k == 'mean_unknowns' else p[2], p[1]) for p in cl[c]['fd']])]
    for key, fname, xl in [('mean_unknowns', 'error_vs_unknowns.png', 'unknowns'), ('wall_seconds', 'error_vs_seconds.png', 'solver seconds')]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
        for ax, c in zip(axes, LOC):
            for name, col, mk, fn in series:
                pts = [p for p in fn(c, key) if p[0] and p[1]]
                if not pts: continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], mk, color=col, ms=6, alpha=.55)
                f = frontier(pts); ax.plot([p[0] for p in f], [p[1] for p in f], '-', color=col, lw=2, label=name)
            ax.axhline(.01, color='#555', ls=':', lw=1.2); ax.axhline(.001, color='#555', ls=':', lw=.8)
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(3e-4, .2); ax.set_title(SHORT[c], fontsize=11.5, loc='left'); ax.set_xlabel(xl)
        axes[0].set_ylabel('worst error over the five output times'); axes[0].legend(frameon=False, fontsize=8, loc='lower left')
        fig.tight_layout(); fig.savefig(assets/fname); plt.close(fig)
    # tables: least work to reach 1%, 0.5%, 0.3%
    def table(key, fmt):
        t = ['| Case | Target | Ours (this round) | Ours (previous) | Adaptive mesh, Basilisk | Uniform finite volume, Basilisk | Uniform spectral | Uniform central differences |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for c in DEV:
            for target in (.01, .005, .003):
                cells = [fmt(work_at([p for p in fn(c, key) if p[0] and p[1]], target)) for _, _, _, fn in series]
                t.append(f"| {SHORT[c]} | {pc(target, 1)} | "+' | '.join(cells)+' |')
        return '\n'.join(t)
    best = {c: min([r for r in rows if r['case'] == c], key=lambda r: r['worst_evolved'], default=None) for c in DEV}
    allrows = ['| Case | Tolerance | Max level | Time step | Regrid every | Worst error | Mean unknowns | Max unknowns | Warm seconds | First-run seconds | of which regrid | of which factorization | Job |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in sorted(rows, key=lambda r: (r['case'], r['job'], -r['tol'])):
        allrows.append(f"| {SHORT[r['case']]} | {r['tol']:g} | {r['lmax']} | {r['dt']:g} | {r.get('regrid_every', '')} | {pc(r['worst_evolved'], 3)} | {r['mean_unknowns']:,.0f} | {r['max_unknowns']:,} | {sec(r['wall_seconds'])} | {sec(r.get('cold_wall_seconds'))} | {sec(r['regrid_seconds'])} | {sec(r['factor_seconds'])} | {r['job']} |")
    faster = []; fewer = []
    for c in LOC:
        for target in (.01, .005, .003):
            o = work_at([(r['wall_seconds'], r['worst_evolved']) for r in rows if r['case'] == c], target); b = work_at([(p[2], p[1]) for p in cl[c].get('amr', [])], target)
            ou = work_at([(r['mean_unknowns'], r['worst_evolved']) for r in rows if r['case'] == c], target); bu = work_at([(p[0], p[1]) for p in cl[c].get('amr', [])], target)
            if o and b: faster.append((c, target, b/o))
            if ou and bu: fewer.append((c, target, bu/ou))
    text = f"""# Adaptive tree solver: error against work, compared with classical solvers (benchmark v1, viscosity 0.001)

State of the numbers: development evidence, final for this pass. Generated by `publish_workprecision.py` from retained result JSON. Every point is a real solve scored against the frozen benchmark references. Our timings are warm (second run in the same process) on {', '.join(gpus)}; Basilisk ran on one CPU core; spectral and central-difference timings are from A100 runs. Seconds are comparable only within one hardware class; unknown counts are comparable across all.

## What was found

- **Unknowns against the adaptive mesh:** Basilisk's unknowns divided by ours, at equal error, range from {min(f[2] for f in fewer):.2f} to {max(f[2] for f in fewer):.2f} across the localized cases and the 1%, 0.5% and 0.3% targets (above 1 means ours needs fewer).
- **Time against the adaptive mesh:** Basilisk's time divided by ours ranges from {min(f[2] for f in faster):.3f} to {max(f[2] for f in faster):.3f} (above 1 would mean ours is faster; different hardware).
- **Best errors reached this round:** {', '.join(f"{SHORT[c]} {pc(best[c]['worst_evolved'], 3)}" for c in DEV if best[c])}.
- The uniform spectral solver remains the fastest method on this problem at every error level measured.

![Error against unknowns]({rel}/error_vs_unknowns.png)

![Error against solver seconds]({rel}/error_vs_seconds.png)

## Least unknowns to reach a target

{table('mean_unknowns', num)}

## Least solver seconds to reach a target

{table('wall_seconds', sec)}

## Every adaptive solve of this round

{chr(10).join(allrows)}

## Limits

- Development cases only; settings were explored on them. The sealed test cohort has not been used.
- Hardware differs between methods. Our solver is a dense-linear-algebra GPU code; Basilisk is a single-core CPU code; no like-for-like timing exists yet.
- Our runs are capped by GPU memory (the patch limit is recorded per job); a capped run can be worse than a looser one.
- Patches are linear combinations of fixed polynomial shapes of degree five.
- 2D, one viscosity.

## Glossary

- **Work:** either the number of unknowns advanced in time (averaged over the steps) or solver seconds.
- **Envelope line:** for each method, the least work that reached each error level among all its runs.
- **Target:** worst error over the five evolved output times.
- **Warm seconds:** second run in the same process, so one-off compilation is excluded; first-run seconds include it.
- **Regrid every:** how many time steps pass between checks of the tree.
"""
    Path(a.out).write_text(text); print('wrote', a.out)


if __name__ == '__main__':
    main()
