"""Generate the B11 report: the adaptive tree as a solver against reduced-model baselines (retained JSON only)."""
import argparse, json, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import bench_score as S
from publish_benchmark import classical2d, basilisk, best, DEV, SHORT, pc, num, sec

H = Path(__file__).resolve().parent; R = H/'results'
J = lambda p: json.loads(Path(p).read_text())
C = dict(ours='#d10f58', fixed='#f08bb0', pod='#257de0', ae='#f47230', coord='#00b894', line='#555')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 150})
LOC = DEV[1:]


def solver_rows(jobs):
    rows = []
    for j in jobs:
        p = R/j/'output/result.json'
        if p.exists(): rows += [dict(r, job=j) for r in J(p)['rows'] if r.get('status') == 'ok']
    return rows


def pick(rows, case, adapt=True, shapes='poly21'):
    """Fastest run meeting 1% for a case; None if none did."""
    ok = [r for r in rows if r['case'] == case and r['adapt'] == adapt and r['shapes'] == shapes and r['meets_1pct']]
    return min(ok, key=lambda r: r["wall_seconds"]) if ok else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--jobs', nargs='+', required=True); ap.add_argument('--baselines', default='b11baselines2'); a = ap.parse_args()
    assets = Path(a.assets); assets.mkdir(parents=True, exist_ok=True); rel = assets.name
    rows = solver_rows(a.jobs); base = J(R/a.baselines/'output/result.json'); assert base['models'] and not base['test_cohort_read']
    for r in rows: r['timing'] = 'warm' if r.get('repeats', 1) > 1 else 'first run'
    cl = classical2d(.001); bas = basilisk(R/'b10basilisk/output2d_nu0.001/result.json')
    models = base['models']
    def floor(m, case): return next(q['worst_evolved'] for q in m['cases'] if q['case'] == case)
    # 1. accuracy against size
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, case in zip(axes, LOC):
        for name, col, lab in [('pod', C['pod'], 'POD (best fit)'), ('ae', C['ae'], 'Autoencoder NM-ROM (best fit)'), ('coord', C['coord'], 'Coordinate-network NM-ROM (best fit)')]:
            ms = sorted([m for m in models if m['model'] == name], key=lambda m: m['latent'])
            ax.plot([m['latent'] for m in ms], [floor(m, case) for m in ms], '-o', color=col, lw=2, ms=5, label=lab)
        ad = sorted([r for r in rows if r['case'] == case and r['adapt'] and r['shapes'] == 'poly21'], key=lambda r: r['mean_unknowns'])
        ax.plot([r['mean_unknowns'] for r in ad], [r['worst_evolved'] for r in ad], 's', color=C['ours'], ms=8, label='Ours, adaptive tree (real solve)')
        fx = [r for r in rows if r['case'] == case and not r['adapt']]
        ax.plot([r['mean_unknowns'] for r in fx], [r['worst_evolved'] for r in fx], 'D', color=C['fixed'], ms=7, label='Ours, tree frozen at start (real solve)')
        ax.axhline(.01, color=C['line'], ls=':', lw=1.2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(SHORT[case], fontsize=11.5, loc='left')
        ax.set_xlabel('online unknowns (latent size)')
    axes[0].set_ylabel('worst error over the five output times'); axes[0].legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.tight_layout(); fig.savefig(assets/'accuracy_vs_size.png'); plt.close(fig)
    # 2. error through time, adaptive vs frozen, plus unknowns through time
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1)); t = [0, .05, .1, .15, .2, .25]
    for case, ls in zip(LOC, ['-', '--', ':']):
        b = pick(rows, case)
        if b: axes[0].plot(t, b['errors'], ls, color=C['ours'], marker='s', ms=4, lw=2, label=f'{SHORT[case]}, adaptive')
        fx = [r for r in rows if r['case'] == case and not r['adapt']]
        if fx: axes[0].plot(t, fx[0]['errors'], ls, color=C['fixed'], marker='D', ms=4, lw=2, label=f'{SHORT[case]}, frozen tree')
        if b: axes[1].plot([h[0] for h in b['history']], [h[2] for h in b['history']], ls, color=C['ours'], lw=2, label=SHORT[case])
    axes[0].axhline(.01, color=C['line'], ls=':', lw=1.2); axes[0].set_yscale('log'); axes[0].set_xlabel('time'); axes[0].set_ylabel('relative error'); axes[0].legend(frameon=False, fontsize=8.5)
    axes[1].set_xlabel('time'); axes[1].set_ylabel('unknowns in use (adaptive)'); axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(assets/'adaptive_vs_frozen.png'); plt.close(fig)
    # 3. final trees
    refs = R/'b10refs2d/output'; src = J(refs/'result.json'); x = (np.arange(400)+.5)/400
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, case in zip(axes, LOC):
        row = next(q for q in src['rows'] if q['label'] == f'{case}_nu0.001'); bb = np.load(refs/row['file'])['coefficients'][5]; Sx = S.sines(x, bb.shape[-1])
        ax.imshow((Sx@bb@Sx.T).T, origin='lower', extent=[0, 1, 0, 1], cmap='Oranges'); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        b = pick(rows, case)
        if b:
            for d, i, j in sorted(b['final_tree']):
                h = 2.**-d; ax.add_patch(plt.Rectangle((i*h, j*h), h, h, fill=False, ec=plt.cm.Blues(.35+.65*d/7), lw=max(.5, 2.2-.28*d)))
            ax.set_title(f"{SHORT[case]}: {b['trees']['0.25']['cells']} cells at t = 0.25, worst error {100*b['worst_evolved']:.2f}%", fontsize=10.5, loc='left')
    fig.tight_layout(); fig.savefig(assets/'solver_trees.png'); plt.close(fig)
    # tables
    t1 = ['| Case | Ours adaptive (solve): worst error, mean unknowns, seconds | Ours frozen tree (solve): worst error, unknowns | POD best fit, 64 / 256 / 1024 modes | Autoencoder best fit, latent 16 / 32 / 64 | Coordinate network best fit, latent 32 / 64 |', '|---|---:|---:|---:|---:|---:|']
    get = lambda name, lat, case: next((floor(m, case) for m in models if m['model'] == name and m['latent'] == lat), None)
    summary = {}
    for case in DEV:
        b = pick(rows, case); fx = [r for r in rows if r['case'] == case and not r['adapt']]
        o = '—' if b is None else f"{pc(b['worst_evolved'])}, {b['mean_unknowns']:,.0f}, {sec(b['wall_seconds'])} ({b['timing']})"
        f = '—' if not fx else f"{pc(fx[0]['worst_evolved'])}, {fx[0]['mean_unknowns']:,.0f}"
        t1.append(f"| {SHORT[case]} | {o} | {f} | {' / '.join(pc(get('pod', l, case)) for l in (64, 256, 1024))} | {' / '.join(pc(get('ae', l, case)) for l in (16, 32, 64))} | {' / '.join(pc(get('coord', l, case)) for l in (32, 64))} |")
        summary[case] = (b, fx[0] if fx else None)
    allrows = ['| Case | Shapes | Adaptive | Tolerance | Max level | Gauss points | Worst error | Meets 1% | Mean unknowns | Max unknowns | Time step | Wall seconds | Timing | of which regrid | of which factorization | Job |', '|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|']
    for r in sorted(rows, key=lambda r: (r['case'], r['shapes'], not r['adapt'], r['lmax'], -r['tol'], r['gauss_per_panel'] if 'gauss_per_panel' in r else 3)):
        allrows.append(f"| {SHORT[r['case']]} | {r['shapes']} | {r['adapt']} | {r['tol']:g} | {r['lmax']} | {r.get('gauss_per_panel', 3)} | {pc(r['worst_evolved'])} | {r['meets_1pct']} | {r['mean_unknowns']:,.0f} | {r['max_unknowns']:,} | {r['dt']:g} | {sec(r['wall_seconds'])} | {r['timing']} | {sec(r['regrid_seconds'])} | {sec(r.get('factor_seconds'))} | {r['job']} |")
    ctx = ['| Case | Ours adaptive: unknowns, seconds (GPU) | Adaptive mesh, Basilisk: cells, seconds (1 CPU core) | Uniform spectral: modes, seconds (GPU) | Uniform central differences: cells, seconds (GPU) |', '|---|---:|---:|---:|---:|']
    for case in DEV:
        b = summary[case][0]; am = best(bas.get(case, []), False, 'mean_cells'); x_ = cl[case]
        ctx.append(f"| {SHORT[case]} | {'—' if b is None else f'{b["mean_unknowns"]:,.0f}, {sec(b["wall_seconds"])}'} | {'—' if am is None else f'{am["mean_cells"]:,.0f}, {sec(am["solver_seconds"])}'} | {num(x_['spectral_unknowns'])}, {sec(x_['spectral_seconds'])} | {num(x_['fd_unknowns'])}, {sec(x_['fd_seconds'])} |")
    met = [c for c in LOC if summary[c][0] is not None]
    best_floor = min(m['worst_dev'] for m in models if m['model'] in ('ae', 'coord')); best_pod = min(m['worst_dev'] for m in models if m['model'] == 'pod')
    worst_ours = max(summary[c][0]['worst_evolved'] for c in met) if met else None
    lw = [(r_['worst_evolved'], p_['worst_evolved']) for c in LOC for r_ in rows if r_['case'] == c and r_['shapes'] == 'learned21' for p_ in rows if p_['case'] == c and p_['shapes'] == 'poly21' and p_['adapt'] and p_['tol'] == r_['tol'] and p_['lmax'] == r_['lmax'] and p_.get('gauss_per_panel') == r_.get('gauss_per_panel') and p_['job'] == r_['job'] and p_['dt'] == r_['dt']]
    text = f"""# Adaptive tree solver against reduced-model baselines (benchmark v1, viscosity 0.001)

State of the numbers: development evidence, final for this pass. Generated by `publish_solver.py` from retained result JSON. Ours is now a **real time-stepping solve**: the tree is refined and coarsened during the solve from the numerical solution alone, and the reference is used only afterwards for scoring. The reduced-model baselines are reported as **best fits** (their latent variables fitted directly to the true field), which is a floor on what any solve with those models could reach. They are our own implementations with modest tuning. The sealed test cohort was not read.

## What was found

- **Our adaptive solve meets 1% on {len(met)} of {len(LOC)} localized development cases** (worst error {pc(worst_ours) if worst_ours else '—'} among those that met it).
- **No global neural reduced model gets close, even as a best fit:** the best autoencoder or coordinate-network floor on the localized cases is {pc(best_floor)}; the best POD floor is {pc(best_pod)} (with {max(m['latent'] for m in models if m['model'] == 'pod')} modes).
- **Adaptivity is what makes it work:** the same solver with the tree frozen after the first step is reported beside each adaptive run below.
- **Cost is the weak point.** Our solve takes tens of seconds; the classical context rows are far faster. No cost comparison against the reduced-model baselines is made, because they were not solved.

![Accuracy against online size]({rel}/accuracy_vs_size.png)

## Ours against reduced-model baselines

Worst error over the five evolved output times on held-out development cases. Ours: fastest configuration that met 1%. Models available: {', '.join(sorted({m['model']+str(m['latent']) for m in models}))}. Baselines trained on {base['training_snapshots']} snapshots ({base['training_cases']['v1_train']} benchmark training cases plus {base['training_cases']['appended']} appended training-only cases).

{chr(10).join(t1)}

![Adaptive against frozen tree, and unknowns in use]({rel}/adaptive_vs_frozen.png)

![Trees at the final time]({rel}/solver_trees.png)

## Classical context

The same cases solved by classical methods (from the benchmark report). These are not the competitors for the reduced-model claim, but a paper has to show them.

{chr(10).join(ctx)}

## Every solver run

{chr(10).join(allrows)}

Learned against polynomial shapes in the solver, same job and settings (worst error learned vs polynomial): {', '.join(f'{pc(a_)} vs {pc(b_)}' for a_, b_ in lw) if lw else 'not available'}.

## Limits

- **Baselines are floors, not solves, and are our implementations.** A best fit can only flatter a baseline, so "ours solved beats their best fit" is a safe direction for an accuracy claim, but published methods with heavier tuning or more data could do better than these floors.
- **Sizes are not like for like.** The baselines use tens of latent variables; ours uses thousands of unknowns. The honest reading is that a small global latent cannot represent these held-out sharp fronts at all, while a local adaptive representation can.
- **No cost claim against reduced models.** Our solve time is measured; theirs is not.
- **Settings were chosen on the development cases** (tolerance, level cap, time step). The sealed test cohort is the confirmation step and has not been used.
- **The patches are still linear combinations of fixed shapes.** This is adaptive refinement for a local reduced basis, not yet a nonlinear-manifold patch.
- 2D only; one viscosity; jobs ran on L40S GPUs, so seconds are not comparable with the A100 timings in the context table beyond order of magnitude.

## Glossary

- **Online unknowns / latent size:** how many numbers are advanced in time (ours) or describe a field (baselines).
- **Best fit / floor:** the lowest error a trained model can reach on a known field when its latent is optimized directly. A solve cannot beat it.
- **POD:** the classical linear reduced basis from a singular value decomposition of training snapshots.
- **Autoencoder NM-ROM:** a neural encoder/decoder pair with one hidden layer each way; the decoder defines a nonlinear manifold.
- **Coordinate-network NM-ROM:** a network that maps a position and a latent code to the field value (CROM style).
- **Adaptive / frozen tree:** whether patches are added and removed during the solve, or fixed after initialization.
- **Tolerance:** the sensor threshold, relative to the solution's maximum, above which a leaf is split.
- **Gauss points:** quadrature points per panel on each leaf (8 panels per axis).
- **Meets 1%:** worst evolved error plus the reference allowance is at most 1%.
"""
    Path(a.out).write_text(text); print('wrote', a.out)


if __name__ == '__main__':
    main()
