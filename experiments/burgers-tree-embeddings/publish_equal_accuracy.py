"""B13 report: solve time at equal accuracy, ours against reduced-model solvers (retained JSON only)."""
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
C = dict(ours='#d10f58', pod='#257de0', ae='#f47230', coord='#00b894', fom='#555555')
NAME = dict(pod='POD + LSPG', ae='Autoencoder NM-ROM + LSPG', coord='CROM-style network', fom='Unreduced grid solve (256², finite differences)')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 150})


def ours_time(rows, case, err):
    """Fastest of our runs on this case whose error is at or below `err`."""
    ok = [r for r in rows if r['case'] == case and r['worst_evolved'] <= err]
    return min(ok, key=lambda r: r['wall_seconds']) if ok else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--ours', nargs='+', required=True); ap.add_argument('--roms', nargs='+', required=True); a = ap.parse_args()
    assets = Path(a.assets); assets.mkdir(parents=True, exist_ok=True); rel = assets.name
    ours = [r for r in solver_rows(a.ours) if r['adapt'] and r['shapes'] == 'poly21']; pts = []
    for j in a.roms:
        d = J(R/j/'output/result.json'); assert not d['test_cohort_read']
        for m in d['models']:
            for q in m['cases']:
                if q['status'] == 'ok': pts.append(dict(job=j, model=m['model'], size=m['latent'], case=q['case'], err=q['worst_evolved'], t=q['wall_seconds'], snaps=d['training_snapshots'], train=m.get('train_seconds')))
    # plot
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    for ax, case in zip(axes, DEV):
        o = sorted([(r['wall_seconds'], r['worst_evolved']) for r in ours if r['case'] == case])
        ax.plot([p[0] for p in o], [p[1] for p in o], 's', color=C['ours'], ms=7, alpha=.85, label='Ours, adaptive tree')
        for name in ('pod', 'ae', 'coord', 'fom'):
            pp = [p for p in pts if p['case'] == case and p['model'] == name]
            for big in (False, True):
                q = [p for p in pp if (p['snaps'] > 2000) == big]
                if not q: continue
                ax.plot([p['t'] for p in q], [p['err'] for p in q], 'o' if name != 'fom' else '*', color=C[name], ms=9 if name != 'fom' else 14,
                        mfc=C[name] if big else 'white', mew=2, label=(NAME[name]+(' (5,424 snapshots)' if big and name != 'fom' else ' (1,200 snapshots)' if name != 'fom' else '')))
                for p in q:
                    if name != 'fom': ax.annotate(str(p['size']), (p['t'], p['err']), textcoords='offset points', xytext=(6, 4), fontsize=8, color=C[name])
        ax.axhline(.01, color='#555', ls=':', lw=1.2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(SHORT[case], fontsize=11.5, loc='left'); ax.set_xlabel('solve seconds (warm)')
    axes[0].set_ylabel('worst error over the five output times'); h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc='lower center', ncol=4, bbox_to_anchor=(.5, -.12)); fig.tight_layout(); fig.savefig(assets/'equal_accuracy.png', bbox_inches='tight'); plt.close(fig)
    # table: each baseline solve, and our fastest run that is at least as accurate
    t = ['| Case | Baseline | Size | Training snapshots | Baseline error | Baseline solve s | Ours at least as accurate: error, unknowns, solve s | Baseline time ÷ ours |', '|---|---|---:|---:|---:|---:|---:|---:|']
    ratios = {}
    for case in DEV:
        for p in sorted([p for p in pts if p['case'] == case and p['model'] != 'fom'], key=lambda p: (['pod', 'ae', 'coord'].index(p['model']), p['snaps'], p['size'])):
            o = ours_time(ours, case, p['err'])
            if o: ratios.setdefault(p['model'], []).append((p['t']/o['wall_seconds'], case, p))
            t.append(f"| {SHORT[case]} | {NAME[p['model']]} | {p['size']:,} | {p['snaps']:,} | {pc(p['err'])} | {sec(p['t'])} | "+(f"{pc(o['worst_evolved'])}, {o['mean_unknowns']:,.0f}, {sec(o['wall_seconds'])} | {p['t']/o['wall_seconds']:.2f}" if o else 'none | —')+' |')
    # time to reach targets
    tt = ['| Case | Target | Ours | POD | CROM-style | Autoencoder | Unreduced grid solve |', '|---|---:|---:|---:|---:|---:|---:|']
    def reach(case, model, target):
        q = [p['t'] for p in pts if p['case'] == case and p['model'] == model and p['err'] <= target]
        return min(q) if q else None
    for case in DEV:
        for target in (.05, .01, .005, .002):
            o = ours_time(ours, case, target)
            tt.append(f"| {SHORT[case]} | {pc(target, 1)} | {sec(o['wall_seconds']) if o else 'not reached'} | "+' | '.join((sec(reach(case, m, target)) if reach(case, m, target) is not None else 'not reached') for m in ('pod', 'coord', 'ae', 'fom'))+' |')
    loc = DEV[1:]
    def span(model, big=True):
        q = [x[0] for x in ratios.get(model, []) if x[1] in loc and (x[2]['snaps'] > 2000) == big]
        return f"{min(q):.2f} to {max(q):.2f}" if q else 'no comparable run'
    fom = [p for p in pts if p['model'] == 'fom' and p['case'] in loc]
    text = f"""# Solve time at equal accuracy: adaptive tree against reduced-model solvers (benchmark v1, viscosity 0.001)

State of the numbers: development evidence, final for this pass. Generated by `publish_equal_accuracy.py` from retained result JSON. Every number is a real solve from the initial field on held-out development cases, warm-timed on A100 GPUs. Baselines are our own implementations; POD and the autoencoder run without hyper-reduction. The sealed test cohort was not read.

## What was found

- **POD reaches our accuracy when given more data and more modes.** At equal or better accuracy, POD's solve time divided by ours is {span('pod')} on the localized cases with the larger training set (above 1 means ours is faster).
- **CROM-style network:** with the larger training set and a larger network its solve time divided by ours, at its own accuracy, is {span('coord')}; with the smaller set it was {span('coord', False)}.
- **Autoencoder NM-ROM:** its error (18–25% on the localized cases) stays far above anything our method produces, so the two cannot be matched in accuracy. Against our fastest and far more accurate run, its solve time divided by ours is {span('ae')}.
- **Context:** the unreduced 256² grid solve that POD and the autoencoder project onto reaches {pc(min(p['err'] for p in fom))} to {pc(max(p['err'] for p in fom))} in {sec(max(p['t'] for p in fom))} s or less. No reduced model here, ours included, is faster than the solver it reduces.

![Error against solve time, all methods]({rel}/equal_accuracy.png)

Filled circles: baselines trained on 5,424 snapshots (504 cases). Hollow circles: the earlier baselines trained on 1,200 snapshots (120 cases). Numbers beside circles are the model size (modes or latent variables).

## Time to reach an accuracy target

Fastest solve of each family that is at or below the target. "Not reached" means no run of that family got there.

{chr(10).join(tt)}

## Every baseline solve, matched with ours

For each baseline solve: our fastest solve on the same case that is at least as accurate.

{chr(10).join(t)}

## Limits

- **Own implementations, modest tuning.** Published CROM and NM-ROM codes could be more accurate or faster.
- **No hyper-reduction for POD and the autoencoder.** Their solve times are upper bounds; a hyper-reduced POD would be faster than shown, possibly by a large factor, and that could reverse the POD comparison.
- **Sizes differ.** Ours advances thousands of unknowns; the baselines tens to a few thousand.
- **Training cost is not in the solve time.** The baselines need a library of solved cases (504 here) and minutes to over an hour of training; ours with polynomial shapes needs none.
- **The unreduced grid solve beats every reduced model** on this 2D problem, which is the same conclusion as for the spectral solver: this problem is too cheap classically for model reduction to pay in solve time.
- Development cases only; 2D; one viscosity.

## Glossary

- **Equal accuracy:** comparing solve times only between runs that reach the same error or better.
- **LSPG:** at each time step the latent is chosen to minimize how badly the decoded field violates the discretized equation.
- **Hyper-reduction:** evaluating the equation at a small subset of grid points instead of all of them; the standard way to make POD and autoencoder solves fast.
- **Unreduced grid solve:** the plain finite-difference solver on the full 256 × 256 grid, with no reduced model.
- **Warm seconds:** timing after a compiled warm-up, so one-off compilation is excluded.
"""
    Path(a.out).write_text(text); print('wrote', a.out)


if __name__ == '__main__':
    main()
