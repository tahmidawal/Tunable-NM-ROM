"""B12 report: our adaptive tree solver against reduced-model baselines, all run as real solvers (retained JSON only)."""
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
C = dict(ours='#d10f58', pod='#257de0', ae='#f47230', coord='#00b894')
NAME = dict(pod='POD + LSPG', ae='Autoencoder NM-ROM + LSPG', coord='CROM-style network')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 150})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--ours', nargs='+', required=True); ap.add_argument('--roms', default='b12romsolve'); a = ap.parse_args()
    assets = Path(a.assets); assets.mkdir(parents=True, exist_ok=True); rel = assets.name
    rom = J(R/a.roms/'output/result.json'); assert rom['models'] and not rom['test_cohort_read']
    ours = [r for r in solver_rows(a.ours) if r['adapt'] and r['shapes'] == 'poly21']
    gpu_ours = sorted({J(R/j/'output/result.json')['meta']['devices'][0]+' / '+j for j in a.ours}); models = rom['models']
    def cell(m, case): return next(q for q in m['cases'] if q['case'] == case)
    # error against solve time
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
    for ax, case in zip(axes, DEV):
        o = sorted([(r['wall_seconds'], r['worst_evolved']) for r in ours if r['case'] == case])
        ax.plot([p[0] for p in o], [p[1] for p in o], 's', color=C['ours'], ms=8, label='Ours, adaptive tree')
        for name in ('pod', 'ae', 'coord'):
            pts = [(cell(m, case)['wall_seconds'], cell(m, case).get('worst_evolved'), m['latent']) for m in models if m['model'] == name and cell(m, case)['status'] == 'ok']
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o', color=C[name], ms=8, label=NAME[name])
            for p in pts: ax.annotate(str(p[2]), (p[0], p[1]), textcoords='offset points', xytext=(6, 4), fontsize=8, color=C[name])
        ax.axhline(.01, color='#555', ls=':', lw=1.2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(SHORT[case], fontsize=11.5, loc='left'); ax.set_xlabel('solve seconds (warm)')
    axes[0].set_ylabel('worst error over the five output times'); axes[0].legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.tight_layout(); fig.savefig(assets/'error_vs_solve_time.png'); plt.close(fig)
    # error through time for the best of each family on the localized cases
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True); t = [0, .05, .1, .15, .2, .25]
    for ax, case in zip(axes, DEV[1:]):
        ok = [r for r in ours if r['case'] == case and r['meets_1pct']]
        if ok:
            b = min(ok, key=lambda r: r['wall_seconds']); ax.plot(t, b['errors'], '-s', color=C['ours'], lw=2, ms=5, label='Ours (fastest run under 1%)')
        for name in ('pod', 'ae', 'coord'):
            cand = [(cell(m, case)['worst_evolved'], m) for m in models if m['model'] == name and cell(m, case)['status'] == 'ok']
            if cand:
                m = min(cand, key=lambda q: q[0])[1]; ax.plot(t, cell(m, case)['errors'], '-o', color=C[name], lw=2, ms=5, label=f"{NAME[name]}, size {m['latent']}")
        ax.axhline(.01, color='#555', ls=':', lw=1.2); ax.set_yscale('log'); ax.set_title(SHORT[case], fontsize=11.5, loc='left'); ax.set_xlabel('time')
    axes[0].set_ylabel('relative error'); axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(assets/'error_through_time.png'); plt.close(fig)
    # tables
    head = '| Method | Size (numbers advanced in time) | Training seconds | '+' | '.join(f'{SHORT[c]}: error, solve s' for c in DEV)+' |'
    t1 = [head, '|---|---:|---:|'+'---:|'*len(DEV)]
    def ours_cell(case, pick):
        ok = [r for r in ours if r['case'] == case and r['meets_1pct']]
        if not ok: return '—', None
        r = pick(ok); return f"{pc(r['worst_evolved'])}, {sec(r['wall_seconds'])}", r
    fast = {c: ours_cell(c, lambda ok: min(ok, key=lambda r: r['wall_seconds'])) for c in DEV}
    acc = {c: ours_cell(c, lambda ok: min(ok, key=lambda r: r['worst_evolved'])) for c in DEV}
    rng = lambda d: ' to '.join(num(v) for v in (min(d), max(d))) if d else '—'
    t1.append('| **Ours, adaptive tree: fastest run under 1%** | '+rng([fast[c][1]['mean_unknowns'] for c in DEV if fast[c][1]])+' | 0 | '+' | '.join(fast[c][0] for c in DEV)+' |')
    t1.append('| **Ours, adaptive tree: most accurate run** | '+rng([acc[c][1]['mean_unknowns'] for c in DEV if acc[c][1]])+' | 0 | '+' | '.join(acc[c][0] for c in DEV)+' |')
    for m in sorted(models, key=lambda m: (['pod', 'ae', 'coord'].index(m['model']), m['latent'])):
        cells = []
        for c in DEV:
            q = cell(m, c); cells.append(f"{pc(q['worst_evolved'])}, {sec(q['wall_seconds'])}" if q['status'] == 'ok' else f"diverged, {sec(q['wall_seconds'])}")
        t1.append(f"| {NAME[m['model']]} | {m['latent']} | {sec(m['train_seconds'])} | "+' | '.join(cells)+' |')
    fits = ['| Method | Size | '+' | '.join(f'{SHORT[c]}: initial fit, worst solved' for c in DEV)+' |', '|---|---:|'+'---:|'*len(DEV)]
    for m in sorted(models, key=lambda m: (['pod', 'ae', 'coord'].index(m['model']), m['latent'])):
        fits.append(f"| {NAME[m['model']]} | {m['latent']} | "+' | '.join(f"{pc(cell(m, c)['initial_fit_error'])}, {pc(cell(m, c).get('worst_evolved'))}" for c in DEV)+' |')
    loc = DEV[1:]; best_rom = {c: min((cell(m, c)['worst_evolved'], NAME[m['model']], m['latent'], cell(m, c)['wall_seconds']) for m in models if cell(m, c)['status'] == 'ok') for c in loc}
    under = [(NAME[m['model']], m['latent'], c) for m in models for c in loc if cell(m, c)['status'] == 'ok' and cell(m, c)['worst_evolved'] <= .01]
    text = f"""# Adaptive tree solver against reduced-model solvers (benchmark v1, viscosity 0.001)

State of the numbers: development evidence, final for this pass. Generated by `publish_rom_comparison.py` from retained result JSON. **Every number here is a real time-stepping solve from the initial field**, scored afterwards against the frozen benchmark references. Baselines were trained on {rom['training_snapshots']} snapshots and are our own implementations with modest tuning. Ours: {', '.join(gpu_ours)}. Baselines: {rom['meta']['devices'][0]} (job {rom['meta']['job']}). The sealed test cohort was not read.

## What was found

- **Accuracy on the three localized cases:** our fastest runs under 1% reach {', '.join(f"{SHORT[c]} {fast[c][0].split(',')[0]}" for c in loc)}. The best reduced-model solve on each case is {', '.join(f"{SHORT[c]} {pc(best_rom[c][0])} ({best_rom[c][1]}, size {best_rom[c][2]})" for c in loc)}.
- **Reduced-model solves that reached 1% on a localized case:** {len(under)}{' ('+', '.join(f'{n} {k} on {SHORT[c]}' for n, k, c in under)+')' if under else ''}.
- **Speed:** the best reduced-model solve per case took {', '.join(f"{SHORT[c]} {sec(best_rom[c][3])} s" for c in loc)}; ours took {', '.join(f"{SHORT[c]} {fast[c][0].split(', ')[1]} s" for c in loc)}.
- **Training:** ours with polynomial shapes needs none; the baselines' training times are in the table.

![Error against solve time]({rel}/error_vs_solve_time.png)

## Solves: error and time

Worst error over the five evolved output times; warm solve seconds. Baseline time step {rom['dt']:g}. Grid-based baselines (POD, autoencoder) use a {rom['grid']}×{rom['grid']} grid and every grid point in each step (no hyper-reduction), so their solve times are an upper bound on what a hyper-reduced implementation would take.

{chr(10).join(t1)}

![Error through time]({rel}/error_through_time.png)

## Did the solve lose accuracy relative to the model's own fit?

Initial fit = the model's best representation of the initial field. A solved error far above it means the time stepping drifted, not that the model could not represent the solution.

{chr(10).join(fits)}

## How the baselines were solved

- **POD and autoencoder:** {rom['solver']['pod_ae']}.
- **Coordinate network:** {rom['solver']['coord']}.

## Limits

- **Own implementations, modest tuning.** Published CROM and NM-ROM codes use their own architectures, training schedules and (for NM-ROM) hyper-reduction; they could be more accurate or faster than these.
- **No hyper-reduction for POD and the autoencoder**, so their times are upper bounds. Their errors do not depend on that.
- **Different sizes.** Ours advances thousands of numbers; the baselines advance tens to about a thousand. Size is reported, not matched.
- **Development cases only**, one viscosity, 2D. The sealed test cohort has not been used.
- GPU types can differ between ours and the baselines (stated above); compare seconds as orders of magnitude.

## Glossary

- **LSPG:** least-squares Petrov-Galerkin; at every time step the latent is chosen to minimize how badly the decoded field violates the discretized equation.
- **POD:** linear reduced basis from a singular value decomposition of training snapshots.
- **Autoencoder NM-ROM:** a decoder network with one hidden layer mapping a small latent to the whole grid field.
- **CROM-style network:** a network mapping a position and a latent to the field value; the equation is evaluated at sample points through the network's derivatives.
- **Size:** how many numbers are advanced in time (latent dimension, number of modes, or our unknowns averaged over the steps).
- **Warm seconds:** second run in the same process, so one-off compilation is excluded.
- **Diverged:** the latent became non-finite during the solve.
"""
    Path(a.out).write_text(text); print('wrote', a.out)


if __name__ == '__main__':
    main()
