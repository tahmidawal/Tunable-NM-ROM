"""Stage 1 part of the report (called by report.py): adaptive solves with POD leaves next to the decoder tree and the polynomial tree."""
import glob, json, os
import numpy as np

KINDS = [('level', 8), ('level', 9), ('level', 16), ('level', 24), ('pooled', 8), ('pooled', 16), ('pooled', 24)]
name = lambda kind, k: f"POD {'per-level' if kind == 'level' else 'pooled'}, k={k}"
BASE = 'tol_up=3e-3,tol_split=0.05,tol_fit=3e-3,dsplit_max=4'


def write(w, load, polyrows, norm, CL, AD, CASES, pc, short):
    dec = norm(load(f'{AD}/adf1a/f1_nu1e-3.json'), 'decoder k=8'); poly = polyrows(f'{AD}/adf1a/polytree_f1_nu1e-3/result.json')
    pod = {kk: norm(load(f'{CL}/*/pod_{kk[0]}_k{kk[1]}.json'), name(*kk)) for kk in KINDS}; pod = {kk: v for kk, v in pod.items() if v}
    gpus = sorted({r['gpu'] for v in pod.values() for r in v}); dgpu = sorted({r['gpu'] for r in dec}); F1 = list(dict.fromkeys(r['cfg'] for r in dec)); fronts = CASES[1:]
    get = lambda rows, case, cfg: next((r for r in rows if r['case'] == case and r['cfg'] == cfg), None)
    w('## Stage 1: adaptive solves, viscosity 0.001\n')
    w(f'Same solver, sensors, switching and scoring as the decoder tree; only the leaf model differs. Error = relative L2 against the spectral reference, worst of the five output times. Unknowns = time average of (k + 2) per POD or decoder leaf plus 16 per polynomial leaf. Seconds = warm second solve. POD runs: GPU {", ".join(gpus)}, one job per group of runs, nothing else on the GPU. '
      f'Decoder-tree and polynomial-tree rows are the retained results of the decoder study (`nonlinear/adaptive/out/cluster/adf1a`, GPU {", ".join(dgpu)}, an earlier job); they were not rerun except as the timing check below.\n')
    # ---- timing check
    anc = {os.path.basename(os.path.dirname(f)): (norm(json.load(open(f)), 'decoder k=8'), polyrows(os.path.dirname(f)+'/polytree_anchor_decoder_k8/result.json')) for f in sorted(glob.glob(f'{CL}/*/anchor_decoder_k8.json'))}
    if anc:
        w('### Timing check: the decoder tree and the polynomial tree rerun inside each POD job\n')
        w('Each POD job first reran the decoder tree at two of its retained settings and the polynomial ladder, unchanged, so that seconds from different jobs can be put side by side. Ratio = seconds in this study\'s job / seconds in the retained job (same GPU model).\n')
        w('| job | GPU | decoder tree: largest error difference to the retained run | decoder tree: seconds ratio, median (min-max) | polynomial tree: seconds ratio, median (min-max) |'); w('|---|---|---|---|---|')
        for job, (a, p) in anc.items():
            pr = [(x, get(dec, x['case'], x['cfg'])) for x in a]; pr = [(x, y) for x, y in pr if y is not None and np.isfinite(x['err'])]
            de = max(abs(x['err']-y['err']) for x, y in pr); rt = [x['sec']/y['sec'] for x, y in pr]
            pp = [x['sec']/y['sec'] for x in p for y in poly if y['case'] == x['case'] and y['label'] == x['label']]
            w(f"| {job} | {a[0]['gpu']} | {100*de:.3f} percentage points | {np.median(rt):.2f} ({min(rt):.2f}-{max(rt):.2f}) | "+(f'{np.median(pp):.2f} ({min(pp):.2f}-{max(pp):.2f})' if pp else '-')+' |')
        w('')
    # ---- same setting
    fmt = lambda r: '-' if r is None else (f"{pc(r['err'])}, {r['unk']:,.0f}, {r['sec']:.2f} s" if np.isfinite(r['err']) else f"{r['status']}")
    w('### The decoder study\'s base setting, leaf model swapped\n')
    w(f'Setting `{BASE}` (decoder or POD leaves at widths 1/8 and 1/16 only; the setting was chosen for the decoder).\n')
    w('| case | leaf model | latents k | numbers per leaf | error | unknowns (mean) | POD/decoder leaves (mean) | smallest leaf | steps | warm s |'); w('|---|---|---|---|---|---|---|---|---|---|')
    for case in CASES:
        for label, rows, k in [('trained decoder', dec, 8)]+[(name(*kk), pod[kk], kk[1]) for kk in pod]:
            r = get(rows, case, BASE)
            if r is None: continue
            w(f"| {case} | {label} | {k} | {k+2} | {pc(r['err']) if np.isfinite(r['err']) else r['status']} | {r['unk']:,.0f} | {r['nd']:.1f} | 1/{round(1/r['hmin'])} | {r['steps']} | {r['sec']:.2f} |")
    w('')
    # ---- all common settings
    w('### All 15 settings of the decoder study, front cases\n')
    w('Each cell: error, unknowns, warm seconds. First row of each case is the base setting.\n')
    w('| case | setting | trained decoder k=8 | '+' | '.join(name(*kk) for kk in pod)+' |'); w('|---|---|---|'+'---|'*len(pod))
    for case in fronts:
        for c in F1: w(f'| {case} | `{c}` | {fmt(get(dec, case, c))} | '+' | '.join(fmt(get(pod[kk], case, c)) for kk in pod)+' |')
    w('')
    w('Over these settings and the three front cases (cells present for both; the pooled bases and k = 9 were run on 5 of the 15 settings: base, `dsplit_max=3`, `dsplit_max=5`, `split_growth=3`, `dlo=4,dsplit_max=5`, two of which let leaves refine further and take more steps, so their seconds ratio is not comparable with the 45-cell rows):\n')
    w('| leaf model | cells | POD error / decoder error: median (min-max) | POD unknowns / decoder unknowns: median | POD seconds / decoder seconds: median | cells where POD is at least as accurate | cells where POD is at least as accurate AND uses no more unknowns | runs that blew up |'); w('|---|---|---|---|---|---|---|---|')
    for kk in pod:
        pr = [(get(pod[kk], case, c), get(dec, case, c)) for case in fronts for c in F1]; pr = [(a, b) for a, b in pr if a is not None and b is not None]; bad = sum(not np.isfinite(a['err']) for a, b in pr); ok = [(a, b) for a, b in pr if np.isfinite(a['err'])]
        if not ok: continue
        er = [a['err']/b['err'] for a, b in ok]
        w(f"| {name(*kk)} | {len(pr)} | {np.median(er):.1f}x ({min(er):.1f}x-{max(er):.1f}x) | {np.median([a['unk']/b['unk'] for a, b in ok]):.2f} | {np.median([a['sec']/b['sec'] for a, b in ok]):.2f} | {sum(e <= 1 for e in er)} | {sum(a['err'] <= b['err'] and a['unk'] <= b['unk'] for a, b in ok)} | {bad} |")
    w('')
    # ---- equal error
    w('### Equal error: the cheapest run of each leaf model that reaches a target\n')
    w('For each case and target error, over ALL settings run for that leaf model: the run with the fewest unknowns that reaches the target, and the fastest run that reaches it ("-" = no run reached it). '
      'POD leaves were given 6 settings more than the decoder (listed below the table) that let linear leaves refine down to width 1/64 or exist only at fine levels; the decoder tree and the polynomial tree have only their retained runs (15 settings; 8 runs of degree 2 and 3).\n')
    methods = [('polynomial tree (no learned leaves)', poly), ('trained decoder k=8', dec)]+[(name(*kk), pod[kk]) for kk in pod]
    w('| case | target | '+' | '.join(m[0] for m in methods)+' |'); w('|---|---|'+'---|'*len(methods))
    eq = {}
    for case in fronts+CASES[:1]:
        for T in (0.02, 0.01, 0.006):
            cells = []
            for label, rows in methods:
                ok = [r for r in rows if r['case'] == case and r['err'] <= T]
                if not ok: cells.append('-'); eq[(case, T, label)] = None; continue
                a = min(ok, key=lambda r: r['unk']); b = min(ok, key=lambda r: r['sec']); eq[(case, T, label)] = (a['unk'], b['sec'])
                cells.append(f"{a['unk']:,.0f} unknowns ({pc(a['err'])}, {a['sec']:.2f} s); fastest {b['sec']:.2f} s ({pc(b['err'])}, {b['unk']:,.0f})")
            w(f'| {case} | {pc(T, 1)} | '+' | '.join(cells)+' |')
    w('')
    extra = [c for c in dict.fromkeys(r['cfg'] for v in pod.values() for r in v) if c not in F1]
    w('Extra settings run for POD leaves only: '+'; '.join(f'`{c}`' for c in extra)+'.\n')
    w('Unknowns of the cheapest run that reaches the target, relative to the trained decoder (front cases; > 1 means the leaf model needs more unknowns than the decoder tree):\n')
    w('| target | '+' | '.join(m[0] for m in methods if m[0] != 'trained decoder k=8')+' |'); w('|---|'+'---|'*(len(methods)-1))
    for T in (0.02, 0.01, 0.006):
        cells = []
        for label, _ in methods:
            if label == 'trained decoder k=8': continue
            v = [(eq[(c, T, label)], eq[(c, T, 'trained decoder k=8')]) for c in fronts]
            cells.append(', '.join('-' if a is None or b is None else f'{a[0]/b[0]:.2f}' for a, b in v)+' / time '+', '.join('-' if a is None or b is None else f'{a[1]/b[1]:.2f}' for a, b in v))
        w(f'| {pc(T, 1)} | '+' | '.join(cells)+' |')
    w('\nEach cell: pulse, ridge, two pulses; then the same for the fastest run\'s seconds.\n')
    # ---- every POD run
    A = ['# Every POD-leaf run (viscosity 0.001)\n', 'Generated by `report.py`. Sorted by case, leaf model, error.\n', '| case | leaf model | setting | status | error | unknowns (mean) | POD leaves (mean) | smallest leaf | steps | warm s | GPU | file |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for case in CASES:
        for kk in pod:
            for r in sorted([r for r in pod[kk] if r['case'] == case], key=lambda r: r['err']):
                A.append(f"| {case} | {name(*kk)} | `{r['cfg']}` | {r['status']} | {pc(r['err']) if np.isfinite(r['err']) else '-'} | {r['unk']:,.0f} | {r['nd']:.1f} | 1/{round(1/r['hmin'])} | {r['steps']} | {r['sec']:.2f} | {r['gpu']} | {r['file']} |")
    open(os.path.join(os.path.dirname(os.environ.get('POD_SUMMARY', os.path.dirname(os.path.abspath(__file__))+'/SUMMARY.md')), 'RESULTS_ALL.md'), 'w').write('\n'.join(A)+'\n')
    w('Every POD run, one row each: `RESULTS_ALL.md`.\n')
    return dict(eq=eq, pod=pod, dec=dec, poly=poly)


def write_low(w, load, polyrows, norm, CL, AD, CASES, pc, short):
    """Viscosity 0.00025: the decoder is used zero-shot (trained at 0.001); the per-level POD bases are reused by the same rule (same bin of c = two levels finer)."""
    pod = {k: norm(load(f'{CL}/*/pod_level_k{k}_nu0.00025.json'), name('level', k)) for k in (8, 16, 24)}; pod = {k: v for k, v in pod.items() if v}
    if not pod: return
    dec = norm(load(f'{AD}/adf2a/f2_nu2.5e-4.json'), 'decoder k=8'); poly = polyrows(f'{AD}/adf2a/polytree_f2_nu2.5e-4/result.json'); fronts = CASES[1:]
    get = lambda rows, case, cfg: next((r for r in rows if r['case'] == case and r['cfg'] == cfg), None); cfgs = list(dict.fromkeys(r['cfg'] for v in pod.values() for r in v))
    fmt = lambda r: '-' if r is None else (f"{pc(r['err'])}, {r['unk']:,.0f}, {r['sec']:.2f} s" if np.isfinite(r['err']) else f"{r['status']}")
    w('## Stage 1 at viscosity 0.00025 (a smaller check)\n')
    w(f'The decoder was trained at viscosity 0.001 only and is reused here through its size input c (leaves two levels finer see the same c); the per-level POD bases are reused by the same rule. Front cases, {len(cfgs)} settings, k = {", ".join(str(k) for k in pod)}. '
      f'POD runs: GPU {", ".join(sorted({r["gpu"] for v in pod.values() for r in v}))}; decoder and polynomial rows retained from `nonlinear/adaptive/out/cluster/adf2a` (GPU {", ".join(sorted({r["gpu"] for r in dec}))}). Each cell: error, unknowns, warm seconds.\n')
    w('| case | setting | trained decoder k=8 | '+' | '.join(name('level', k) for k in pod)+' |'); w('|---|---|---|'+'---|'*len(pod))
    for case in fronts:
        for c in cfgs: w(f'| {case} | `{c}` | {fmt(get(dec, case, c))} | '+' | '.join(fmt(get(pod[k], case, c)) for k in pod)+' |')
    w('')
    anc = sorted(glob.glob(f'{CL}/*/anchor_decoder_k8_nu2.5e-4.json'))
    if anc:
        a = norm(json.load(open(anc[0])), 'decoder k=8'); pr = [(x, get(dec, x['case'], x['cfg'])) for x in a]; pr = [(x, y) for x, y in pr if y is not None and np.isfinite(x['err']) and np.isfinite(y['err'])]
        p = polyrows(os.path.dirname(anc[0])+'/polytree_anchor_decoder_k8_nu2.5e-4/result.json'); pp = [x['sec']/y['sec'] for x in p for y in poly if y['case'] == x['case'] and y['label'] == x['label']]
        if pr: w(f"Timing check in the same job (decoder tree rerun at two retained settings, polynomial ladder rerun): decoder seconds ratio to the retained job, median {np.median([x['sec']/y['sec'] for x, y in pr]):.2f} (largest error difference {100*max(abs(x['err']-y['err']) for x, y in pr):.3f} percentage points); polynomial tree seconds ratio, median "+(f'{np.median(pp):.2f}' if pp else '-')+'.\n')
    w('Cheapest run that reaches a target error, over all settings run for each leaf model (decoder: its 11 retained settings; polynomial tree: its 8 retained runs):\n')
    methods = [('polynomial tree (no learned leaves)', poly), ('trained decoder k=8 (zero-shot)', dec)]+[(name('level', k), pod[k]) for k in pod]
    w('| case | target | '+' | '.join(m[0] for m in methods)+' |'); w('|---|---|'+'---|'*len(methods))
    for case in fronts:
        for T in (0.02, 0.0125):
            cells = []
            for label, rows in methods:
                ok = [r for r in rows if r['case'] == case and r['err'] <= T]
                if not ok: cells.append('-'); continue
                a = min(ok, key=lambda r: r['unk']); b = min(ok, key=lambda r: r['sec']); cells.append(f"{a['unk']:,.0f} unknowns ({pc(a['err'])}, {a['sec']:.2f} s); fastest {b['sec']:.2f} s ({pc(b['err'])}, {b['unk']:,.0f})")
            w(f'| {case} | {pc(T, 2)} | '+' | '.join(cells)+' |')
    w('')
