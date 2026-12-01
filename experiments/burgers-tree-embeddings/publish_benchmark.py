"""Generate the benchmark v1 comparison report and plots from retained JSON (no solves, no hand-typed numbers)."""
import argparse, json, statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import bench_score as S, patch_tree as PT

H = Path(__file__).resolve().parent; R = H/'results'
J = lambda p: json.loads(Path(p).read_text())
DEV = ['devA_smooth', 'devB_pulse', 'devC_ridge', 'devD_two_pulses']; SHORT = dict(zip(DEV, ['A smooth', 'B pulse', 'C ridge', 'D two pulses']))
C = dict(ours='#d10f58', ours2='#f08bb0', spec='#257de0', fd='#00b894', amr='#f47230', uni='#9aa1ad', trunc='#6a4ce2')
pc = lambda x, d=2: '—' if x is None else f'{100*x:.{d}f}%'
num = lambda x: '—' if x is None else f'{x:,.0f}'
sec = lambda x: '—' if x is None else (f'{x:.2f}' if x < 10 else f'{x:.0f}')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 150})


def classical2d(nu):
    """Uniform spectral and central-FD solves from the B9 sweep (same named cases and viscosities)."""
    rows = J(R/'b9sweepA/output/result.json')['rows']+J(R/'b9sweepB/output/result.json')['rows']; out = {}
    for r in rows:
        if abs(r['nu']-nu) > 1e-12: continue
        n = r['required_spectral_N']['0.01']; L = r['required_fd_L']['central']['0.01']
        s = next((x for x in r['spectral'] if x['N'] == n), None); f = next((x for x in r['fd'] if x['scheme'] == 'central' and x['L'] == L), None)
        t = lambda x: None if x is None else (x['seconds_warm'] if x.get('seconds_warm') is not None else x['seconds_first'])
        out[DEV[r['case']]] = dict(spectral_N=n, spectral_unknowns=None if n is None else (n-1)**2, spectral_seconds=t(s),
                                   spectral_curve=[(x['N'], x['worst_evolved_error']) for x in r['spectral'] if x.get('worst_evolved_error')],
                                   fd_L=L, fd_unknowns=None if L is None else (L-1)**2, fd_seconds=t(f), allowance=r['allowance'])
    return out


def basilisk(path):
    out = {}
    for r in J(path)['rows']:
        out.setdefault(r['case'], []).append(r)
    return out


def best(rows, uniform, key):
    ok = [r for r in rows if r.get('status') == 'ok' and r['uniform'] == uniform and r['meets_1pct']]
    return min(ok, key=lambda r: r[key]) if ok else None


def ours(patch):
    out = {}
    for r in patch['rows']:
        if r['time_index'] == 0: continue
        for name, v in r['variants'].items():
            if 'path' not in v: continue
            out.setdefault(r['case'], {}).setdefault(name, []).append(v)
    return out


def truncation(nu):
    """Exact best-fit control: smallest square set of sine modes within 1% of each reference snapshot."""
    refs = R/'b10refs2d/output'; src = J(refs/'result.json'); out = {}; curves = {}
    for row in src['rows']:
        if row['cohort'] != 'dev' or abs(row['nu']-nu) > 1e-12: continue
        b = np.load(refs/row['file'])['coefficients']; need = []
        for t in range(1, b.shape[0]):
            e = b[t]**2; cum = np.cumsum(np.cumsum(e, 0), 1); err = np.sqrt(np.maximum(0., 1-np.diag(cum)/e.sum()))
            need.append(int((np.argmax(err <= .01)+1)**2)); curves[row['case'], t] = err
        out[row['case']] = need
    return out, curves


def at_target(vs):
    u = [v['unknowns_at_target'] for v in vs]
    return None if any(x is None for x in u) else dict(worst=max(u), median=statistics.median(u), patches=max(v['patches_at_target'] for v in vs))


def plots(a, assets, cl, bas, patch, o, trunc, curves):
    assets.mkdir(parents=True, exist_ok=True); cases = DEV[1:]
    # 1. unknowns needed for 1%
    fig, ax = plt.subplots(figsize=(10.5, 5.6)); labels = []; y = 0; ticks = []
    series = [('Ours: stacked patches, learned shapes (best fit)', C['ours'], lambda c: (at_target(o[c]['learned21']) or {}).get('worst')),
              ('Ours: stacked patches, polynomial shapes (best fit)', C['ours2'], lambda c: (at_target(o[c]['poly21']) or {}).get('worst')),
              ('Spectral truncation (best fit)', C['trunc'], lambda c: max(trunc[c])),
              ('Uniform spectral solve', C['spec'], lambda c: cl[c]['spectral_unknowns']),
              ('Adaptive mesh solve (Basilisk)', C['amr'], lambda c: (best(bas.get(c, []), False, 'mean_cells') or {}).get('mean_cells')),
              ('Uniform finite-volume solve (Basilisk)', C['uni'], lambda c: (best(bas.get(c, []), True, 'mean_cells') or {}).get('mean_cells')),
              ('Uniform central-difference solve', C['fd'], lambda c: cl[c]['fd_unknowns'])]
    for c in cases:
        for k, (name, col, fn) in enumerate(series):
            v = fn(c)
            if v: ax.barh(y, v, color=col, height=.8); ax.text(v*1.08, y, f'{v:,.0f}', va='center', fontsize=9)
            y += 1
        ticks.append((y-len(series)/2-.5, SHORT[c])); y += 1.2
    ax.set_yticks([t for t, _ in ticks]); ax.set_yticklabels([n for _, n in ticks]); ax.invert_yaxis(); ax.set_xscale('log'); ax.grid(axis='y', visible=False)
    ax.set_xlabel('unknowns needed for 1% error (log scale)'); ax.set_xlim(left=500, right=ax.get_xlim()[1]*2.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col) for _, col, _ in series], labels=[n for n, _, _ in series], frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2)
    fig.tight_layout(); fig.savefig(assets/'unknowns_for_1pct.png', bbox_inches='tight'); plt.close(fig)
    # 2. error against unknowns, ridge at the final time
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, c in zip(axes, ['devB_pulse', 'devC_ridge']):
        r = next(x for x in patch['rows'] if x['case'] == c and x['time_index'] == 5)
        for name, col, lab in [('learned21', C['ours'], 'Ours, learned (21 per patch)'), ('poly21', C['ours2'], 'Ours, polynomial (21 per patch)')]:
            p = r['variants'][name]['path']; ax.plot([x['unknowns'] for x in p], [x['error'] for x in p], '-o', color=col, ms=4, lw=2, label=lab)
        e = curves[c, 5]; m = np.arange(8, len(e)+1, 4); ax.plot(m**2, np.maximum(e[m-1], 1e-6), '-', color=C['trunc'], lw=1.8, label='Spectral truncation (best fit)')
        b = sorted([(x['mean_cells'], x['errors'][5]) for x in bas.get(c, []) if x.get('status') == 'ok' and not x['uniform'] and abs(x['tol']-1e-3) < 1e-12])
        ax.plot([x[0] for x in b], [x[1] for x in b], '--^', color=C['amr'], ms=6, lw=1.6, label='Adaptive mesh solve (Basilisk)')
        ax.axhline(.01, color='#555', ls=':', lw=1.2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(5e-4, 1)
        ax.set_title(f'{SHORT[c]}, t = 0.25', fontsize=11.5, loc='left'); ax.set_xlabel('unknowns')
    axes[0].set_ylabel('relative error'); axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(assets/'error_vs_unknowns.png'); plt.close(fig)
    # 3. tree and shapes
    refs = R/'b10refs2d/output'; src = J(refs/'result.json'); row = next(x for x in src['rows'] if x['label'] == f'devC_ridge_nu{a.nu:g}')
    b = np.load(refs/row['file'])['coefficients'][5]; x = (np.arange(400)+.5)/400; Sx = S.sines(x, b.shape[-1]); field = Sx@b@Sx.T
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    r = next(x for x in patch['rows'] if x['case'] == 'devC_ridge' and x['time_index'] == 5)
    for ax, name, lab in zip(axes, ['learned21', 'poly21'], ['learned shapes', 'polynomial shapes']):
        ax.imshow(field.T, origin='lower', extent=[0, 1, 0, 1], cmap='Oranges'); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        cells = r['variants'][name]['cells']
        for d, i, j in sorted(cells):
            h = 2.**-d; ax.add_patch(plt.Rectangle((i*h, j*h), h, h, fill=False, ec=plt.cm.Blues(.35+.65*d/7), lw=max(.5, 2.2-.28*d)))
        fin = r['variants'][name]['final']; ax.set_title(f"Ours, {lab}: {fin['patches']} patches, {fin['unknowns']:,} unknowns, {100*fin['error']:.2f}%", fontsize=10.5, loc='left')
    fig.tight_layout(); fig.savefig(assets/'ours_tree_on_ridge.png'); plt.close(fig)
    V = np.load(R/'b10patch/output/learned_shapes.npz')['V']; q = np.linspace(-.75, .75, 90)
    A = PT.taper(q)[:, None]*np.polynomial.legendre.legvander(q/.75, PT.P1-1)
    fig, axes = plt.subplots(2, 6, figsize=(11, 3.9))
    for n, ax in enumerate(axes.ravel()):
        z = A@V[:, :, n]@A.T; m = np.abs(z).max(); ax.imshow(z.T, origin='lower', cmap='RdBu_r', vmin=-m, vmax=m); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_title(f'shape {n+1}', fontsize=9)
    fig.tight_layout(); fig.savefig(assets/'learned_shapes.png'); plt.close(fig)


def plot_time(assets, table):
    fig, axes = plt.subplots(1, len(table), figsize=(5.6*len(table), 4.2), sharey=True)
    for ax, (nu, cl, bas) in zip(np.atleast_1d(axes), table):
        names = DEV[1:]; w = .2
        ser = [('Uniform spectral (GPU)', C['spec'], lambda c: cl[c]['spectral_seconds']), ('Uniform central differences (GPU)', C['fd'], lambda c: cl[c]['fd_seconds']),
               ('Adaptive mesh, Basilisk (1 CPU core)', C['amr'], lambda c: (best(bas.get(c, []), False, 'solver_seconds') or {}).get('solver_seconds')),
               ('Uniform finite volume, Basilisk (1 CPU core)', C['uni'], lambda c: (best(bas.get(c, []), True, 'solver_seconds') or {}).get('solver_seconds'))]
        for k, (lab, col, fn) in enumerate(ser):
            v = [fn(c) for c in names]
            ax.bar([i+(k-1.5)*w for i in range(len(names))], [x or np.nan for x in v], w, color=col, label=lab)
            for i, x in enumerate(v):
                if x: ax.text(i+(k-1.5)*w, x*1.15, sec(x), ha='center', fontsize=8)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([SHORT[c] for c in names]); ax.set_yscale('log'); ax.grid(axis='x', visible=False)
        ax.set_title(f'viscosity {nu:g}', fontsize=11.5, loc='left')
    np.atleast_1d(axes)[0].set_ylabel('solver seconds to reach 1% (log scale)'); np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8.5, loc='upper left')
    fig.tight_layout(); fig.savefig(assets/'time_for_1pct.png'); plt.close(fig)


def three_d(assets):
    rows = []
    for j in ('A', 'B', 'C'):
        p = R/f'b10sweep3d{j}/output/result.json'
        if p.exists(): rows += [dict(r, _job=j) for r in J(p)['rows']]
    keep = {}
    for r in rows:                                   # a later, deeper job supersedes an earlier row for the same case and viscosity
        k = (r['case'], r['nu'])
        if k not in keep or r['reference_N'] > keep[k]['reference_N']: keep[k] = r
    rows = sorted(keep.values(), key=lambda r: (r['case'], -r['nu']))
    fig, ax = plt.subplots(figsize=(6.4, 4.2)); cols = [C['uni'], C['amr'], C['spec'], C['trunc']]
    for k, c in enumerate(sorted({r['case'] for r in rows})):
        rr = [r for r in rows if r['case'] == c]; ys = [r['required_spectral_N']['0.01'] or r['reference_N'] for r in rr]
        ax.plot([r['nu'] for r in rr], ys, '-', color=cols[k], lw=2, label=c.replace('dev3', '').replace('_', ' '))
        for r, yv in zip(rr, ys): ax.plot(r['nu'], yv, 'o' if r['required_spectral_N']['0.01'] else '^', color=cols[k], ms=8, mfc=cols[k] if r['required_spectral_N']['0.01'] else 'white', mew=2)
    ax.set_xscale('log'); ax.set_yscale('log', base=2); ax.invert_xaxis(); ax.set_yticks([16, 32, 64, 128, 256, 512]); ax.set_yticklabels(['16', '32', '64', '128', '256', '512'])
    ax.set_xlabel('viscosity (lower = sharper)'); ax.set_ylabel('spectral modes per axis for 1% (3D)'); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(assets/'required_resolution_3d.png'); plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--assets', required=True); ap.add_argument('--nu', type=float, default=.001)
    a = ap.parse_args(); assets = Path(a.assets); rel = assets.name
    patch = J(R/'b10patch/output/result.json'); assert patch['status'] == 'complete' and not patch['test_cohort_read']
    o = ours(patch); cl = classical2d(a.nu); bas = basilisk(R/f'b10basilisk/output2d_nu{a.nu:g}/result.json')
    hard = .00025; clh = classical2d(hard); bash = basilisk(R/f'b10basilisk/output2d_nu{hard:g}/result.json')
    trunc, curves = truncation(a.nu); plots(a, assets, cl, bas, patch, o, trunc, curves); plot_time(assets, [(a.nu, cl, bas), (hard, clh, bash)]); rows3 = three_d(assets)
    refs = J(R/'b10refs2d/output/result.json')
    # tables
    def solve_table(cl, bas):
        t = ['| Case | Uniform spectral: modes², seconds (GPU) | Uniform central differences: cells, seconds (GPU) | Adaptive mesh (Basilisk): mean cells, seconds (1 CPU core) | Uniform finite volume (Basilisk): cells, seconds (1 CPU core) |', '|---|---:|---:|---:|---:|']
        for c in DEV:
            x = cl[c]; am = best(bas.get(c, []), False, 'mean_cells'); un = best(bas.get(c, []), True, 'mean_cells')
            f = lambda r: '—' if r is None else f"{r['mean_cells']:,.0f}, {sec(r['solver_seconds'])} (level {r['maxlevel']}, {pc(r['worst_evolved'])})"
            t.append(f"| {SHORT[c]} | {num(x['spectral_unknowns'])}, {sec(x['spectral_seconds'])} | {num(x['fd_unknowns'])}, {sec(x['fd_seconds'])} | {f(am)} | {f(un)} |")
        return '\n'.join(t)
    variants = [v for v in ['learned10', 'poly10', 'learned21', 'poly21', 'learned36', 'poly36', 'full144'] if v in o[DEV[1]]]
    ot = ['| Case | '+' | '.join(variants)+' | Spectral truncation (best fit) | Adaptive mesh cells (solve) |', '|---|'+'---:|'*(len(variants)+2)]
    ratios = []; vs_amr = []; vs_trunc = []
    for c in DEV:
        cells = []
        for v in variants:
            t = at_target(o[c][v]); cells.append('not reached' if t is None else f"{t['worst']:,} ({t['patches']} patches)")
        tr = max(trunc[c]); am = best(bas.get(c, []), False, 'mean_cells')
        ot.append(f"| {SHORT[c]} | "+' | '.join(cells)+f" | {num(tr)} | {num(am['mean_cells']) if am else '—'} |")
        l, p = at_target(o[c]['learned21']), at_target(o[c]['poly21'])
        if c != DEV[0] and l and p: ratios.append(p['worst']/l['worst'])
        if c != DEV[0] and l and am: vs_amr.append(am['mean_cells']/l['worst'])
        if c != DEV[0] and l and tr: vs_trunc.append(tr/l['worst'])
    t3 = ['| Case | Viscosity | Modes per axis for 1% | Unknowns | Solve seconds (GPU) | Reference modes | Allowance | Reference converged | Volume holding 90% of coarse error |', '|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in rows3:
        n = r['required_spectral_N']['0.01']; s = next((x for x in r['spectral'] if x['N'] == n), None)
        ss = None if s is None else (s['seconds_warm'] if s.get('seconds_warm') is not None else s['seconds_first'])
        t3.append(f"| {r['case'].replace('dev3', '').replace('_', ' ')} | {r['nu']:g} | {n or '> '+str(r['spectral'][-2]['N'])} | {num((n-1)**3) if n else '—'} | {sec(ss)} | {r['reference_N']} | {pc(r['allowance'], 3)} | {r['reference_converged']} | {pc(r['error_localization_volume_fraction'], 1)} |")
    b3p = R/'b10basilisk/output3d_nu0.002/result.json'; t3b = []
    if b3p.exists():
        b3 = basilisk(b3p); t3b = ['| Case (viscosity 0.002) | Uniform spectral: unknowns, seconds (GPU) | Adaptive mesh (Basilisk octree): mean cells, seconds (1 CPU core) | Uniform finite volume (Basilisk): cells, seconds (1 CPU core) |', '|---|---:|---:|---:|']
        for r in rows3:
            if abs(r['nu']-.002) > 1e-12: continue
            n = r['required_spectral_N']['0.01']; s_ = next((x for x in r['spectral'] if x['N'] == n), None)
            ss = None if s_ is None else (s_['seconds_warm'] if s_.get('seconds_warm') is not None else s_['seconds_first'])
            am = best(b3.get(r['case'], []), False, 'mean_cells'); un = best(b3.get(r['case'], []), True, 'mean_cells')
            f = lambda q: 'none met 1%' if q is None else f"{q['mean_cells']:,.0f}, {sec(q['solver_seconds'])} (level {q['maxlevel']}, {pc(q['worst_evolved'])})"
            t3b.append(f"| {r['case'].replace('dev3', '').replace('_', ' ')} | {num((n-1)**3) if n else '—'}, {sec(ss)} | {f(am)} | {f(un)} |")
    top3 = max(rows3, key=lambda r: (r['required_spectral_N']['0.01'] or 10**6, r['reference_N']))
    learned_gain = statistics.median(ratios) if ratios else None
    gate2 = bool(vs_amr and min(vs_amr) > 1)
    text = f"""# Adaptive tree benchmark v1: regular solvers against the stacked patch tree

State of the numbers: final for this pass. Generated by `publish_benchmark.py` from retained result JSON. "Ours" appears here only as an **offline best fit** to reference solutions (proof 2). It has not been run as a time-stepping solver, so it has no solve time and its unknown counts are a lower bound on what a solver would need.

## What was found

- **Proof 2, patches against mesh cells (viscosity {a.nu:g}):** to describe a solution within 1%, the stacked patch tree needs {min(vs_amr):.1f}× to {max(vs_amr):.1f}× fewer unknowns than the Basilisk adaptive mesh used while solving, on the three localized cases. Ahead on unknown count in every case: {gate2}. The margin is small and it is an upper bound: ours is a best fit on a tree placed with knowledge of the true error, while Basilisk actually solved the equation. This does not yet justify building the solver on its own.
- **Against the matching best-fit control:** a plain truncated sine series needs {min(vs_trunc):.2f}× to {max(vs_trunc):.2f}× the unknowns of the patch tree for the same 1%.
- **Learned shapes against plain polynomials:** with 21 shapes per patch, polynomial patches need a median {learned_gain:.2f}× the unknowns of learned ones (above 1 favours learned). The learned shapes were trained on {len(patch['train_cases'])} training cases; the development cases were held out.
- **Regular solvers at viscosity {a.nu:g}:** the uniform spectral solve stays the cheapest by a wide margin (table below).
- **3D:** the hardest combination run is {top3['case'].replace('dev3', '').replace('_', ' ')} at viscosity {top3['nu']:g}, needing {top3['required_spectral_N']['0.01'] or 'more than '+str(top3['spectral'][-2]['N'])} modes per axis for 1% (reference {top3['reference_N']}, converged: {top3['reference_converged']}).

![Unknowns needed for 1% error]({rel}/unknowns_for_1pct.png)

## Benchmark v1

Definitions are frozen in the lane file `bench_cases.py` (hash `{refs['cases_sha256'][:12]}`). Error is always the relative L2 difference from the reference at the same saved time; a method meets 1% when its worst error over the five evolved times, plus the reference allowance, is at most 1%.

- 2D development cases: four named definitions at viscosity 0.001 (main tier) and 0.00025 (hard tier).
- 2D training cohort: {sum(r['cohort'] == 'train' for r in refs['rows'])} seeded cases at 0.001, used only to learn patch shapes.
- 2D test cohort: {sum(r['cohort'] == 'test' for r in refs['rows'])} seeded cases at 0.001. **Sealed**: references exist, nothing has been scored on them.
- References: {len(refs['rows'])} spectral ladders, all admitted: {refs['all_admitted']}; largest allowance {pc(max(r['allowance'] for r in refs['rows']), 3)}.

## Regular solvers on the 2D benchmark

Smallest configuration meeting 1%. Spectral and central-difference solves ran on one A100 GPU (from the B9 sweep, same cases and viscosities). Basilisk ran on one core of the local ARM CPU, so its seconds are not comparable hardware; cell counts are.

**Viscosity {a.nu:g}**

{solve_table(cl, bas)}

**Viscosity {hard:g}**

{solve_table(clh, bash)}

![Solver seconds to reach 1%]({rel}/time_for_1pct.png)

## Ours, offline: unknowns needed for 1% (viscosity {a.nu:g})

Worst of the five evolved times. Unknowns = {patch['root_modes']}² root sine modes + (shapes per patch) × (patches). The tree is refined by an oracle that sees the true error, so this is the best case for the representation.

{chr(10).join(ot)}

![Error against unknowns]({rel}/error_vs_unknowns.png)

![The fitted tree on the ridge]({rel}/ours_tree_on_ridge.png)

![The first twelve learned shapes]({rel}/learned_shapes.png)

## 3D regime sweep

Uniform spectral solves of the 3D equation on four separable cases.

{chr(10).join(t3)}

![Spectral modes per axis needed in 3D]({rel}/required_resolution_3d.png)

A 512-mode-per-axis run, attempted to certify the thin sheet at viscosity 0.001, did not fit on one 80 GB GPU (job retained as failed). That case is therefore reported as needing more than 128 modes per axis with an unconverged reference.

**3D, regular solvers at viscosity 0.002**

{chr(10).join(t3b) if t3b else 'Basilisk 3D runs not available.'}

## Limits

- **Ours is a fit, not a solve.** Weights are the best possible for each snapshot and refinement uses the true error. A solver has neither. Proof 3 (refinement during a solve) and proof 4 (total cost) are untested.
- **Unknowns are not cost.** Each patch unknown is more expensive to evaluate than a grid value, and the stacked fit solves a dense system.
- **Basilisk timings are CPU, the others GPU.** Compare unknown counts across methods and seconds only within a hardware class.
- **The patch tree is 2D only** in this pass; there is no 3D "ours".
- **Learned shapes are linear** combinations inside a degree-{PT.P1-1} polynomial space per patch. They cannot represent anything that space cannot.
- Basilisk and finite-difference errors are measured at their own cell centres or nodes.

## Glossary

- **Unknowns:** how many numbers describe the solution at one time (modes, cells, or patch weights).
- **Best fit:** the closest a representation can get to a known solution. No equation is solved.
- **Stacked patch tree (ours):** a few global sine modes plus local corrections on quadtree squares; split squares keep their own correction.
- **Learned / polynomial shapes:** the local building blocks inside a patch, either extracted from training solutions or taken as plain low-degree polynomials.
- **Spectral truncation:** keeping only the first modes of the exact solution; the best-fit version of a uniform spectral method.
- **Adaptive mesh (Basilisk):** a classical quadtree/octree finite-volume solver that refines cells where the solution changes quickly.
- **Mean cells:** Basilisk's number of leaf cells averaged over the time steps of a run.
- **Level:** number of halvings; level L cells are 1/2^L wide.
- **Allowance:** how much the reference itself may still be off; added to every error before testing 1%.
- **Sealed test cohort:** cases held back so that the final method can be scored once on problems nobody tuned against.
"""
    Path(a.out).write_text(text); print('wrote', a.out)


if __name__ == '__main__':
    main()
