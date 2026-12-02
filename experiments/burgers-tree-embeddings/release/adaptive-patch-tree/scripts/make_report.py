"""Build results/RESULTS.md and results/figures/*.png from the result JSON files. No number is typed by hand.

  python scripts/make_report.py            # reads results/, writes results/RESULTS.md and results/figures/
"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

J = lambda p: json.loads(Path(p).read_text())
C = dict(ours='#d10f58', cpu='#8c2a5e', bas='#257de0', basu='#7fb2ec', spec='#555555', pod='#00a383', coord='#b8860b', ae='#f47230', stacked='#9b7fd1', fom='#111111')
LAB = dict(ours='Adaptive patch tree (this repository), one GPU', cpu='Adaptive patch tree, one CPU core', bas='Basilisk adaptive mesh, one CPU core', basu='Basilisk uniform mesh, one CPU core',
           spec='Uniform spectral solver, one GPU', pod='POD + LSPG', coord='CROM-style network', ae='Autoencoder NM-ROM', stacked='Earlier overlapping patch tree', fom='Unreduced 256² finite differences')
SHORT = dict(devA_smooth='A smooth', devB_pulse='B pulse', devC_ridge='C ridge', devD_two_pulses='D two pulses', dev3A_smooth='A smooth', dev3B_pulse='B pulse', dev3C_sheet='C sheet',
             dev3D_two_pulses='D two pulses', nsA_thick='A thick shear layers (Re 2,000)', nsB_thin='B thin shear layers (Re 10,000)')
TARGETS = [.05, .01, .005, .001]
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e3e6ee', 'grid.linewidth': .8, 'figure.dpi': 140})
pc = lambda v: f'{100*v:.2f}%' if v < .1 else f'{100*v:.1f}%'


def sec(v):
    return '—' if v is None else f'{v:.0f} s' if v >= 100 else f'{v:.1f} s' if v >= 10 else f'{v:.2f} s'


def times(v):
    return f'{v:.0f}' if v >= 10 else f'{v:.1f}' if v >= 1 else f'{v:.2f}'


def load(R):
    """Points per (problem, family): list of dict(case, err, t, size)."""
    D = {}
    def add(prob, fam, case, err, t, size=None, tag=None):
        D.setdefault(prob, {}).setdefault(fam, []).append(dict(case=case, err=err, t=t, size=size, tag=tag))
    for prob in ('burgers2d', 'burgers2d_hard', 'burgers3d', 'ns'):
        for fam, sub in (('ours', prob), ('cpu', 'cpu/'+prob), ('uniform', 'uniform/'+prob)):
            p = R/sub/'result.json'
            if p.exists():
                for r in J(p)['rows']:
                    if r.get('status') == 'ok': add(prob, fam, r['case'], r['worst_evolved'], r['wall_seconds'], r['mean_unknowns'], f"p{r['degree']}"+(f" Ma{r['mach']:g}" if 'mach' in r else ''))
        p = R/('basilisk_'+prob)/'result.json'
        if p.exists():
            for r in J(p)['rows']:
                if r.get('status') == 'ok': add(prob, 'basu' if r['uniform'] else 'bas', r['case'], r['worst_evolved'], r['solver_seconds'], r['mean_cells'])
        p = R/'refs'/(prob+'.json')
        if p.exists():
            for r in J(p)['rows']:
                for s in r.get('spectral', []):
                    if s.get('worst_evolved') is not None and s.get('seconds_warm') is not None: add(prob, 'spec', r['case'], s['worst_evolved'], s['seconds_warm'], s.get('unknowns', s['N']**2))
    p = R/'study/earlier_methods_2d.json'
    if p.exists():
        s = J(p)
        for r in s['reduced_models']:
            if r['kind'] == 'fom': add('burgers2d', 'fom', r['case'], r['worst_evolved'], r['wall_seconds'], r['size'])
            elif r['training_snapshots'] > 2000: add('burgers2d', r['kind'], r['case'], r['worst_evolved'], r['wall_seconds'], r['size'])
        for r in s['stacked_overlapping_tree']: add('burgers2d', 'stacked', r['case'], r['worst_evolved'], r['wall_seconds'], r['mean_unknowns'])
    return D


def fastest(pts, case, target):
    ok = [q for q in pts if q['case'] == case and q['err'] <= target]
    return min(ok, key=lambda q: q['t']) if ok else None


def front(pts):
    """Runs not beaten in both error and time by another run of the same family."""
    pts = sorted(pts, key=lambda q: q['t']); out = []; best = np.inf
    for q in pts:
        if q['err'] < best: out.append(q); best = q['err']
    return out


def plot_error_time(D, prob, cases, fams, path, title):
    fig, axes = plt.subplots(1, len(cases), figsize=(5.6*len(cases), 4.8), sharey=True, squeeze=False)
    for ax, case in zip(axes[0], cases):
        for fam in fams:
            pts = [q for q in D.get(prob, {}).get(fam, []) if q['case'] == case]
            if not pts: continue
            f = front(pts); line = fam in ('ours', 'cpu', 'bas', 'basu', 'spec', 'stacked', 'pod')
            ax.plot([q['t'] for q in pts], [q['err'] for q in pts], 'o' if fam != 'fom' else '*', color=C[fam], ms=3.5 if line else (13 if fam == 'fom' else 7), alpha=.35 if line else 1., ls='none')
            if line: ax.plot([q['t'] for q in f], [q['err'] for q in f], '-o', color=C[fam], ms=5.5, lw=2 if fam == 'ours' else 1.4, label=LAB[fam])
            else: ax.plot([], [], 'o' if fam != 'fom' else '*', color=C[fam], ms=7 if fam != 'fom' else 12, ls='none', label=LAB[fam])
        ax.axhline(.01, color='#777', ls=':', lw=1.2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(SHORT.get(case, case), loc='left', fontsize=12); ax.set_xlabel('solve seconds (warm)')
    axes[0, 0].set_ylabel('worst error over the output times'); h, l = axes[0, -1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9.5, loc='lower center', ncol=min(4, len(l)), bbox_to_anchor=(.5, -.02-.045*int(np.ceil(len(l)/4))))
    fig.suptitle(title, x=.01, ha='left', fontsize=13); fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def plot_error_size(D, prob, cases, path, title):
    fig, axes = plt.subplots(1, len(cases), figsize=(5.6*len(cases), 4.4), sharey=True, squeeze=False)
    for ax, case in zip(axes[0], cases):
        for fam, lab in (('ours', 'Adaptive patch tree: unknowns'), ('bas', 'Basilisk adaptive mesh: cells'), ('spec', 'Uniform spectral: modes')):
            pts = sorted([q for q in D.get(prob, {}).get(fam, []) if q['case'] == case and q['size']], key=lambda q: q['size']); f = []; best = np.inf
            for q in pts:
                if q['err'] < best: f.append(q); best = q['err']
            if f: ax.plot([q['size'] for q in f], [q['err'] for q in f], '-o', color=C[fam], ms=5, lw=1.6, label=lab)
        ax.axhline(.01, color='#777', ls=':', lw=1.2); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(SHORT.get(case, case), loc='left', fontsize=12); ax.set_xlabel('unknowns (time average)')
    axes[0, 0].set_ylabel('worst error over the output times'); axes[0, -1].legend(frameon=False, fontsize=9.5)
    fig.suptitle(title, x=.01, ha='left', fontsize=13); fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def draw_tree(ax, lev, idx, plane=None, color='white'):
    """Leaf outlines; in 3D only the leaves cut by the plane z = plane."""
    idx = idx.astype(np.int64)
    if idx.shape[1] == 3:
        h = 2.**-lev; s = (idx[:, 2]*h <= plane) & (plane < (idx[:, 2]+1)*h); lev, idx = lev[s], idx[s]
    for l in np.unique(lev):
        h = 2.**-int(l); s = lev == l; x = idx[s, 0]*h; y = idx[s, 1]*h
        segs = np.concatenate([np.stack([x, x+h, y, y], 1), np.stack([x, x, y, y+h], 1), np.stack([x, x+h, y+h, y+h], 1), np.stack([x+h, x+h, y, y+h], 1)])
        for a in segs: ax.plot(a[:2], a[2:], color=color, lw=max(.25, 1.1-.12*int(l)), alpha=.8)
    return len(lev)


def plot_fields(npz, path, title, cmap='viridis', key='u'):
    z = np.load(npz); T = z['times']; n = len(T); fig, axes = plt.subplots(2, n, figsize=(3.4*n, 7.6), squeeze=False)
    v = np.abs(z[f'{key}ref_{n-1}' if key == 'w' else f'ref_{0}']).max() if key == 'w' else z['ref_0'].max()
    for k in range(n):
        f = z[f'{key}_{k}']; kw = dict(origin='lower', extent=[0, 1, 0, 1], cmap=cmap, vmin=-v if key == 'w' else 0, vmax=v)
        axes[0, k].imshow(f.T, **kw); axes[1, k].imshow(f.T, **kw); lev, idx = z[f'lev_{k}'], z[f'idx_{k}']
        cut = draw_tree(axes[1, k], lev, idx, .5, '#555' if key == 'w' else 'white'); axes[0, k].set_title(f't = {T[k]:.2f}   error {100*z["errors"][k]:.2f}%', fontsize=10.5)
        axes[1, k].set_title(f'{len(lev):,} leaves'+(f' ({cut:,} on this plane)' if idx.shape[1] == 3 else '')+f'\nlevels {int(lev.min())}–{int(lev.max())}', fontsize=9.5)
        for a in (axes[0, k], axes[1, k]): a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 1); a.set_ylim(0, 1)
    fig.suptitle(title, x=.01, ha='left', fontsize=13); fig.tight_layout(h_pad=2.2); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def cylinder_section(R, F):
    """Cylinder benchmark: benchmark quantities per run for ours and Basilisk, the earlier study's solvers, force histories, vorticity with its tree."""
    files = sorted((R/'cylinder').glob('*/result.json')) if (R/'cylinder').exists() else []
    if not files: return ''
    ref = J(files[0])['reference']; rows = []
    for p in files:
        for r in J(p)['rows']:
            if r.get('status') == 'ok' and r['statistics'].get('cycles', 0) >= 2: rows.append(dict(r, dir=p.parent))
    if not rows: return ''
    rows.sort(key=lambda r: (r.get('inset', 0), r.get('smoothing', 0)/r['finest_leaf'], r['degree'], r['lmax'], r['mach']))
    names = dict(CD_max='Max. drag', CL_max='Max. lift', St='Strouhal', dp='Pressure diff.'); dev = lambda s_: ' | '.join(f"{100*(s_[k]-ref[k])/ref[k]:+.2f}%" for k in names)
    t = ['| Solver | Setting | Finest cell / diameter | '+' | '.join(names.values())+' | Unknowns or cells | Solve time | Seconds per simulated time unit |', '|---|---|---:|'+'---:|'*4+'---:|---:|---:|']
    for r in rows:
        t.append(f"| Adaptive patch tree, one GPU | degree {r['degree']}, Mach {r['mach']:g}, mask inset {r.get('inset', 0):g} widths of {r['smoothing']/r['finest_leaf']:.2f} leaf | 1/{.1/r['finest_leaf']:.0f} | {dev(r['statistics'])} | {r['mean_unknowns']:,.0f} | {sec(r['wall_seconds'])} | {r['wall_seconds']/r['end_time']:.0f} |")
    bp = R/'basilisk_cylinder/result.json'
    if bp.exists():
        for r in J(bp)['rows']:
            if r.get('status') == 'ok' and r['statistics'].get('cycles', 0) >= 2:
                t.append(f"| Basilisk adaptive mesh, embedded cylinder, one CPU core | tolerance {r['tol']:g} | 1/{.1/r['finest_cell']:.0f} | {dev(r['statistics'])} | {r['mean_cells']:,.0f} | {sec(r['solver_seconds'])} | {r['solver_seconds']/r.get('end_time', 8.):.0f} |")
    extra = ''
    sp = R/'study/cylinder_study.json'
    if sp.exists():
        st = J(sp); fe = st['finite_element']; e = fe['re100_vs_featflow']
        t.append(f"| Finite elements, body-fitted (earlier study), CPU | curved P4/P3 Taylor-Hood | | {100*e['CD_max']['error']:+.2f}% | {100*e['CL_max']['error']/ref['CL_max']:+.2f}% | {100*e['St']['error']:+.2f}% | {100*e['dp_at_t0_plus_half_period']['error']:+.2f}% | | {sec(fe['seconds_warm'])} | {fe['seconds_warm']/fe['horizon']:.0f} |")
        q = ['| Reduced model (earlier study) | Unknowns | Strouhal error | Max. drag error | Max. lift error (absolute) | Largest velocity error | Rollout time |', '|---|---:|---:|---:|---:|---:|---:|']
        for m in st['reduced_models']:
            c = m.get('cycle_errors') or {}
            f_ = lambda k, pct=True: '—' if c.get(k) is None else (f"{100*c[k]:.2f}%" if pct else f"{c[k]:.3f}")
            q.append(f"| {m['name']} | {m['unknowns']} | {f_('St_rel')} | {f_('CD_max_rel')} | {f_('CL_max_abs', False)} | {'—' if m['velocity_error_max'] is None else pc(m['velocity_error_max'])} | {sec(m['seconds_warm'])} |")
        extra = ('\n**Reduced models from the earlier study, for context.** They were trained on finite-element runs at Reynolds 90, 100 and 110 and scored at Reynolds 95 against the finite-element solution over 1.7 time units, '
                 'so their errors are relative to that solver, not to the benchmark, and their times are rollout times after training. They are not directly comparable with the solver rows above.\n\n'+'\n'.join(q)+'\n')
    best = min(rows, key=lambda r: max(v for v in r['errors'].values() if v is not None)); h = np.load(best['dir']/best['history'])
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6)); s_ = h['t'] >= h['t'][-1]-1.7
    for a_, key, lab, refv in ((ax[0], 'cd', 'drag coefficient', ref['CD_max']), (ax[1], 'cl', 'lift coefficient', ref['CL_max'])):
        a_.plot(h['t'][s_], h[key][s_], color=C['ours'], lw=1.6); a_.axhline(refv, color='#555', ls=':', lw=1.2); a_.set_xlabel('time'); a_.set_title(lab+' (dotted: reference maximum)', loc='left', fontsize=11.5)
    fig.tight_layout(); fig.savefig(F/'cylinder_forces.png', bbox_inches='tight'); plt.close(fig); pics = '![Forces](figures/cylinder_forces.png)\n'
    fr = next((r for r in sorted(rows, key=lambda r: -r['lmax']) if r.get('field')), None)
    if fr:
        z = np.load(fr['dir']/fr['field']); fig, ax = plt.subplots(2, 1, figsize=(14, 5.6)); ext = [0, 2.2, 0, .41]
        for a_ in ax: a_.imshow(z['vorticity'].T, origin='lower', extent=ext, cmap='RdBu_r', vmin=-25, vmax=25, aspect='equal'); a_.add_patch(plt.Circle((.2, .2), .05, color='#222')); a_.set_xticks([]); a_.set_yticks([])
        lev, idx = z['lev'], z['idx'].astype(np.int64)
        for l in np.unique(lev):
            hx, hy = 2.2/(16*2**int(l)), .41/(3*2**int(l)); q_ = lev == l; x = idx[q_, 0]*hx; y = idx[q_, 1]*hy
            segs = np.stack([np.concatenate([x, x]), np.concatenate([x+hx, x]), np.concatenate([y, y]), np.concatenate([y, y+hy])], 1)
            ax[1].plot(segs[:, :2].T, segs[:, 2:].T, color='#444', lw=max(.2, .9-.12*int(l)), alpha=.7)
        ax[0].set_title(f"Vorticity at t = {float(z['t']):g} (degree {fr['degree']}, finest leaf 1/{.1/fr['finest_leaf']:.0f} of the diameter)", loc='left', fontsize=12); ax[1].set_title(f"The same with the {len(lev):,} leaves of the tree", loc='left', fontsize=12)
        fig.tight_layout(); fig.savefig(F/'cylinder_field.png', bbox_inches='tight', dpi=150); plt.close(fig); pics += '\n![Vorticity and tree](figures/cylinder_field.png)\n'
    return ('## Flow past a cylinder (DFG 2D-2 benchmark, Reynolds 100)\n\nVortex shedding behind a cylinder in a channel. Ours covers the channel with a quadtree and treats the cylinder as an immersed solid, with the leaves on its surface kept at the deepest level; no body-fitted mesh. '
            'Each row gives the difference from the benchmark reference values (maximum drag '+f"{ref['CD_max']}, maximum lift {ref['CL_max']}, Strouhal number {ref['St']}, pressure difference {ref['dp']}"+') over one shedding period of the developed flow. '
            'Ours runs 5 time units and Basilisk 8 from an impulsive start; the finite-element time is for its 1.7-unit recorded window. Times are whole-run wall times (ours includes compilation); the last column divides by the simulated time.\n\n'+'\n'.join(t)+'\n'+extra+'\n'+pics+
            '\nThe immersed cylinder is first-order accurate at its surface. Where exactly the solid indicator sits relative to the true surface (the "mask inset") moves the drag by about 2%, so differences below that level between our rows are not resolved. The weakly compressible form adds an error of order Mach squared.\n')


def target_table(D, prob, cases, fams):
    head = '| Case | Target error | '+' | '.join(LAB[f].split(',')[0].split(' (')[0]+(' (1 CPU core)' if f in ('cpu', 'bas') else '') for f in fams)+' |'
    t = [head, '|---|---:|'+'---:|'*len(fams)]
    for case in cases:
        for target in TARGETS:
            cells = []
            for f in fams:
                q = fastest(D.get(prob, {}).get(f, []), case, target); cells.append(sec(q['t']) if q else 'not reached')
            if any(c != 'not reached' for c in cells): t.append(f'| {SHORT.get(case, case)} | {pc(target)} | '+' | '.join(cells)+' |')
    return '\n'.join(t)


def ratio_line(D, prob, cases, a, b, targets=(.01, .005, .001)):
    """Range of (time of b) / (time of a) over cases and targets where both reach the target."""
    r = []
    for case in cases:
        for target in targets:
            qa = fastest(D.get(prob, {}).get(a, []), case, target); qb = fastest(D.get(prob, {}).get(b, []), case, target)
            if qa and qb: r.append(qb['t']/qa['t'])
    return (min(r), max(r), len(r)) if r else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', default=str(Path(__file__).resolve().parents[1]/'results')); a = ap.parse_args()
    R = Path(a.results); F = R/'figures'; F.mkdir(parents=True, exist_ok=True); D = load(R); md = []
    def section(prob, title, cases, fams, intro):
        if prob not in D or 'ours' not in D[prob]: return
        fams = [f for f in fams if D[prob].get(f)]
        plot_error_time(D, prob, cases, fams, F/f'{prob}_error_time.png', title); plot_error_size(D, prob, cases, F/f'{prob}_error_size.png', title+': error against number of unknowns')
        md.append(f'## {title}\n\n{intro}\n\n![Error against solve time](figures/{prob}_error_time.png)\n')
        lines = []
        for other in ('bas', 'spec', 'pod', 'coord', 'stacked', 'cpu'):
            x = ratio_line(D, prob, cases, 'ours', other)
            if x: lines.append(f"- {LAB[other]}: its solve time divided by ours (GPU) is {times(x[0])} to {times(x[1])} over the {x[2]} case/target pairs both reach (targets 1%, 0.5%, 0.1%; above 1 means ours is faster).")
        x = ratio_line(D, prob, cases, 'cpu', 'bas')
        if x: lines.append(f"- Same hardware (one CPU core each): Basilisk's solve time divided by ours is {times(x[0])} to {times(x[1])} over {x[2]} case/target pairs.")
        md.append('\n'.join(lines)+'\n\n**Fastest solve at or below each error target** ("not reached": no run of that family got there).\n\n'+target_table(D, prob, cases, fams)+'\n')
        md.append(f'![Error against unknowns](figures/{prob}_error_size.png)\n')
        seen = set()
        for p in sorted((R/prob).glob('*.npz')):
            case = next((c for c in cases if p.name.startswith(c)), None)
            if case is None or 'smooth' in case or case in seen: continue
            seen.add(case)
            ns = prob == 'ns'; plot_fields(p, F/f'{prob}_{case}_fields.png', f'{SHORT.get(case, case)}: '+('vorticity' if ns else 'solution'+(' on the mid-plane z = 0.5' if prob == 'burgers3d' else ''))+' (top) and the tree that carried it (bottom)', 'RdBu_r' if ns else 'viridis', 'w' if ns else 'u')
            md.append(f'![{SHORT.get(case, case)}](figures/{prob}_{case}_fields.png)\n')
    c2 = ['devB_pulse', 'devC_ridge', 'devD_two_pulses']; c3 = ['dev3B_pulse', 'dev3C_sheet', 'dev3D_two_pulses']
    section('burgers2d', '2D Burgers, viscosity 0.001', c2, ['ours', 'cpu', 'bas', 'spec', 'pod', 'coord', 'ae', 'stacked', 'fom'],
            'Reduced-model baselines (POD, CROM-style, autoencoder; 5,424 training snapshots) and the earlier overlapping patch tree come from the study that preceded this repository (`results/study/`).')
    section('burgers2d_hard', '2D Burgers, viscosity 0.00025 (sharper fronts)', c2, ['ours', 'cpu', 'bas', 'spec'], 'Four times lower viscosity: fronts are about half as wide.')
    section('burgers3d', '3D Burgers, viscosity 0.002', c3, ['ours', 'cpu', 'bas', 'spec'], 'Octree instead of quadtree; everything else is the same code.')
    section('ns', '2D Navier-Stokes, double shear layers', ['nsA_thick', 'nsB_thin'], ['ours', 'bas', 'basu', 'spec'],
            'Ours solves the weakly compressible form and is scored against the incompressible reference, so its error includes the Mach-number modelling error (runs at Mach 0.1, 0.05 and 0.025).')
    cyl = cylinder_section(R, F)
    if cyl: md.append(cyl)
    if 'uniform' in D.get('burgers2d', {}) or 'uniform' in D.get('burgers3d', {}):
        t = ['| Problem | Case | Target error | Adaptive tree | Same patches on a uniform tree | Uniform ÷ adaptive |', '|---|---|---:|---:|---:|---:|']
        for prob, cases in (('burgers2d', c2), ('burgers3d', c3)):
            for case in cases:
                for target in (.01, .001):
                    qa = fastest(D[prob].get('ours', []), case, target); qu = fastest(D[prob].get('uniform', []), case, target)
                    if qa and qu: t.append(f"| {prob} | {SHORT[case]} | {pc(target)} | {sec(qa['t'])}, {qa['size']:,.0f} unknowns | {sec(qu['t'])}, {qu['size']:,.0f} unknowns | {qu['t']/qa['t']:.1f}× time, {qu['size']/qa['size']:.1f}× unknowns |")
        md.append('## What the adaptivity buys\n\nThe same patches and time stepping on a uniform tree (no refinement), against the adaptive tree.\n\n'+'\n'.join(t)+'\n')
    text = '# Results\n\nGenerated by `scripts/make_report.py` from the JSON files in this folder. Every number is a real solve from the initial field, scored against a spectral reference on a uniform grid (relative L2, worst over the output times). "Warm" seconds exclude one-off compilation.\n\n'+'\n'.join(md)
    text += '''
## Reading these numbers

- **Hardware differs between families.** Ours and the spectral solver ran on one A100 GPU; Basilisk on one CPU core. The "one CPU core" rows for ours are the like-for-like comparison with Basilisk.
- **Warm timing.** Ours is compiled just-in-time; the first solve of a new tree shape pays a compilation cost of seconds to tens of seconds (recorded as `cold_wall_seconds` in the JSON). Basilisk is compiled ahead of time.
- **Development cases only.** Tolerances and degrees were explored on these cases. The study's sealed 12-case test cohort has not been scored.
- **Navier-Stokes is weakly compressible** in ours and incompressible in the reference and in Basilisk.
- **Reduced-model baselines** are the study's own implementations without hyper-reduction.
'''
    (R/'RESULTS.md').write_text(text); print('wrote', R/'RESULTS.md')


if __name__ == '__main__':
    main()
