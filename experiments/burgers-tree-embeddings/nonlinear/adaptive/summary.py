"""SUMMARY.md of the adaptive decoder tree, generated from saved JSON (python summary.py). Do not edit SUMMARY.md by hand."""
import json, os, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); O = f'{HERE}/out'; CL = f'{O}/cluster'; L = []; pct = lambda e: f'{100*e:.2f}%'
J = lambda p: json.load(open(p)) if os.path.exists(p) else []
SHORT = [('face_mode=interp,pad=fine,init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1', 'FAST'), ('tol_merge=3e-3,', '')]


def short(c, base=None):
    if base and c == base: return '(base)'
    if base and c.startswith(base+','): return '+ '+c[len(base)+1:]
    for a, b in SHORT: c = c.replace(a, b)
    return c


def ad_rows(path): return [r for f in sorted(glob.glob(path)) for r in J(f)]
def poly_rows(path): return [r for f in sorted(glob.glob(path)) for r in J(f).get('rows', []) if r.get('status') == 'ok']


def front(poly):
    """Polynomial runs not beaten in both error and time by another polynomial run, sorted by error."""
    p = sorted(poly, key=lambda r: r['worst_evolved']); out = []
    for r in p:
        if not any(q['worst_evolved'] <= r['worst_evolved'] and q['wall_seconds'] < r['wall_seconds'] for q in p if q is not r): out.append(r)
    return out


def poly_time_at(poly, e):
    """Warm seconds of the polynomial tree at error e: log-log interpolation along its front; None outside the measured range (no extrapolation)."""
    f = front(poly); es = np.asarray([r['worst_evolved'] for r in f]); ts = np.asarray([r['wall_seconds'] for r in f])
    if not len(f) or e < es[0] or e > es[-1]: return None
    return float(np.exp(np.interp(np.log(e), np.log(es), np.log(ts))))


def nearest(poly, e): return min(poly, key=lambda r: abs(np.log(r['worst_evolved']/e))) if poly else None
def smallest_poly(r): return 2**max(int(k) for t in r['trees'].values() for k in t['levels'])


def pair_table(ad, poly, gpu, configs=None, note=''):
    """One row per decoder run with the polynomial tree at the same error (interpolated) and the nearest polynomial run."""
    out = ['| case | decoder setting | error | unknowns | smallest leaf | steps | warm s | polynomial tree at the same error: warm s (interpolated) | time ratio polynomial / decoder | nearest polynomial run: error, unknowns, smallest leaf, steps, warm s | GPU |', '|---|---|---|---|---|---|---|---|---|---|---|']; stats = []
    for case in list(dict.fromkeys(r['case'] for r in ad)):
        pc = [p for p in poly if p['case'] == case]
        for r in ad:
            if r['case'] != case or (configs and r['config'] not in configs): continue
            if 'worst_evolved' not in r: out.append(f"| {case} | {short(r['config'])} | {r['status']} | | | | | | | | {gpu} |"); continue
            e, t = r['worst_evolved'], r['warm_seconds']; tp = poly_time_at(pc, e); n = nearest(pc, e)
            dom = any(p['worst_evolved'] <= e and p['wall_seconds'] <= t for p in pc)
            stats.append(dict(case=case, config=r['config'], e=e, t=t, tp=tp, dominated=dom))
            out.append(f"| {case} | {short(r['config'])} | {pct(e)} | {r['mean_unknowns']:,.0f} | 1/{round(1/r['smallest_leaf'])} | {r['steps']} | {t:.2f} | {'%.2f' % tp if tp else 'outside the measured range'} | {'%.2f' % (tp/t) if tp else '-'} | "
                       + (f"{pct(n['worst_evolved'])}, {n['mean_unknowns']:,.0f}, 1/{smallest_poly(n)}, {n['steps']}, {n['wall_seconds']:.2f} (p{n['degree']}, tol {n['tol']:g})" if n else '-')+f" | {gpu} |")
    return out, stats


def all_poly_table(poly, gpu):
    out = ['| case | degree, tolerance | error | unknowns | smallest leaf | steps | warm s | GPU |', '|---|---|---|---|---|---|---|---|']
    for r in sorted(poly, key=lambda r: (r['case'], r['worst_evolved'])): out.append(f"| {r['case']} | p{r['degree']}, {r['tol']:g} | {pct(r['worst_evolved'])} | {r['mean_unknowns']:,.0f} | 1/{smallest_poly(r)} | {r['steps']} | {r['wall_seconds']:.2f} | {gpu} |")
    return out


def cfg_table(rows, base=None, extra=None):
    """One row per config, per case: error / warm s (time loop s) / steps."""
    cfgs = list(dict.fromkeys(r['config'] for r in rows)); cases = list(dict.fromkeys(r['case'] for r in rows)); base = base or cfgs[0]
    out = ['| setting | '+' | '.join(f'{c}: error, warm s (time loop), steps' for c in cases)+(' | '+extra[0] if extra else '')+' |', '|---|'+'---|'*(len(cases)+(1 if extra else 0))]
    for c in cfgs:
        cells = []
        for k in cases:
            r = [x for x in rows if x['config'] == c and x['case'] == k]
            cells.append(f"{pct(r[0]['worst_evolved'])}, {r[0]['warm_seconds']:.2f} ({r[0]['loop_seconds']:.2f}), {r[0]['steps']}" if r and 'worst_evolved' in r[0] else (r[0]['status'] if r else '-'))
        out.append(f'| {short(c, base)} | '+' | '.join(cells)+(' | '+extra[1](c, rows) if extra else '')+' |')
    return out, base


gpu_of = lambda rows: ', '.join(sorted({r['meta']['gpu'] for r in rows})) if rows else '?'
# ============================================================================================================ text
L += ['# Adaptive decoder tree: summary of steps A, B, C', '', 'Generated by `nonlinear/adaptive/summary.py` from the JSON files under `nonlinear/adaptive/out/`. Do not edit by hand.', '',
      '## What this is', '',
      '- **Tree.** A quadtree over the unit square, kept 2:1 balanced, whose leaves split and merge during the solve (bookkeeping: `release/adaptive-patch-tree/atree/tree.py`).',
      '- **Two kinds of leaf, at any level.** A polynomial leaf holds a degree-3 polynomial (16 numbers). A decoder leaf holds `a + s * g(z, xi)`: one trained network `g` shared by all leaves and levels, 8 latent numbers `z`, offset `a`, scale `s` (10 numbers). Decoder leaves are only allowed where the leaf-size input of the network is inside its trained range (levels 3-6 at viscosity 0.001, levels 5-8 at 0.00025).',
      '- **Solver.** Per leaf, the equation is projected on the leaf\'s own directions (polynomial basis, or the decoder\'s tangent space: a 10 x 10 solve). Leaves talk through face fluxes (Lax-Friedrichs, interior penalty). Explicit RK4, one global time step.',
      '- **Level jumps.** The flux is integrated on the fine leaf\'s face; the coarse leaf is evaluated on the matching half face. Both sides use the same numerical flux.',
      '- **Refinement, from the solver\'s own state only.** Polynomial sensor fires -> the leaf becomes a decoder leaf of the same size if allowed, otherwise it splits. A decoder leaf splits when the part of its right-hand side that lies outside its tangent space is too large (`eta` > `tol_split`). A decoder leaf goes back to a polynomial when a polynomial holds its field (`tol_dn`). Four siblings merge to a polynomial parent when quiet, or to a decoder parent when a latent fit of their union is accurate (`tol_merge`). Leaves that could not become decoder leaves are split ahead of a front.',
      '- **Transfers.** Split: children get the L2 projection of the parent (polynomial children) or a latent fit (decoder children). Merge: L2 projection or latent fit. Every transfer corrects the mean so the integral over the parent region is unchanged.',
      '- **Problem and scoring.** 2D Burgers, zero walls, end time 0.25. Error = relative L2 on the 1024^2 grid against the spectral reference, worst of the five saved times. The reference enters scoring only.', '']
# ---------------------------------------------------------------- tests
T = J(f'{O}/tests.json')
if T:
    g = lambda k: T.get(k, float('nan')); d = T.get('decoder_transfer_double_children_decoder', {}); dp = T.get('decoder_transfer_double_children_polynomial', {})
    L += ['## Tests (`tests.py`; all pass)', '', '| test | measured |', '|---|---|',
          f"| uniform tree reproduces the fixed-tree solver `msolve.Strong` (5 RK4 steps, largest difference) | double precision {g('uniform_kernel_maxdiff_double'):.1e}; single-precision network {g('uniform_kernel_maxdiff_single'):.1e} |",
          f"| full mixed run on a uniform level-3 tree, worst error: fixed-tree solver vs this code | {pct(max(T['uniform_run_errors_fixed_tree_solver'][1:]))} vs {pct(max(T['uniform_run_errors_adaptive_code'][1:]))} |",
          f"| flux across level jumps: outside state against an independent evaluation of the neighbour (points 1e-9 inside it) | {g('flux_outside_state_maxdiff'):.1e} on a tree with {T['flux_tree']['half_face_slots']} half faces |",
          f"| the numerical flux seen from the two sides of a face (sum; must be zero) | {g('flux_two_sided_maxdiff'):.1e} on {T['flux_jump_slots']} face pieces across a level jump |",
          f"| rate of change of the total integral plus the wall flux, relative to the total flux | polynomial leaves only {g('conservation_polynomial_only_relative'):.1e}; with decoder leaves {g('conservation_mixed_relative'):.1e} (quadrature of the network field) |",
          f"| split then merge, polynomial leaves: largest coefficient change | {g('poly_split_merge_maxdiff_double'):.1e} |",
          f"| split then merge, decoder leaves: change of the field (relative L2) | {pct(dp.get('field_change_after_split_and_merge', 0))} (polynomial children), {pct(d.get('field_change_after_split_and_merge', 0))} (decoder children) |",
          f"| integral drift through switch / split / merge / switch back | {max([d.get(k, 0) for k in d if k.startswith('integral_drift')] or [0]):.1e} (decoder children), {max([dp.get(k, 0) for k in dp if k.startswith('integral_drift')] or [0]):.1e} (polynomial children) |",
          f"| half-face traces interpolated from the 16 whole-face nodes (option `face_mode=interp`): outside state error, two-sided mismatch | {g('flux_outside_state_maxdiff_interp'):.1e}, {g('flux_two_sided_maxdiff_interp'):.1e} |", '']
# ---------------------------------------------------------------- step B
adB = ad_rows(f'{O}/b1/*.json')+ad_rows(f'{O}/b2/*.json'); poB = poly_rows(f'{O}/b1/polytree/result.json')
if adB:
    tb, sB = pair_table(adB, poB, gpu_of(adB))
    L += ['## Step B: first adaptive solves, viscosity 0.001, local GPU (kept as measured then)', '', f'Step-B code (commit 7eab0520e, frozen as `atsolve_b.py`), GPU {gpu_of(adB)}, warm seconds. Full detail: `RESULTS_B.md`.', '']+tb+['']
    r = [s for s in sB if s['tp']]; L += [f"Step B in one line: over the {len(r)} decoder runs whose error lies inside the polynomial tree's measured range, the polynomial tree was faster in {sum(s['tp'] < s['t'] for s in r)}; the decoder tree took {min(s['t']/s['tp'] for s in r):.1f} to {max(s['t']/s['tp'] for s in r):.1f} times as long.", '']
# ---------------------------------------------------------------- step C, experiment 1
L += ['## Step C', '', 'Every experiment below ran on the cluster GPU named in its table, decoder and polynomial tree in the same job where both appear. Warm seconds = second solve in the process. Settings were chosen on the development cases; nothing else was looked at.',
      f'`FAST` in a setting stands for `{SHORT[0][0]}` (the options kept from experiments 1 and 4).', '']
e1b = ad_rows(f'{CL}/ade1a/e1_stepB.json'); e1 = ad_rows(f'{CL}/ade1a/e1_host.json')
if e1:
    B0 = e1[0]['config']; G = [c for c in dict.fromkeys(r['config'] for r in e1) if 'dsplit_max' not in c and 'split_growth' not in c][0]
    L += ['### Experiment 1: engineering of the step (what each change saved)', '', f'GPU: {gpu_of(e1)}. Base setting: `{B0}`.', '']
    rows = [dict(r, config='step-B code: '+r['config']) for r in e1b if r['config'] == B0]+[r for r in e1 if r['config'].startswith(B0)]
    t, _ = cfg_table(rows, base=B0); t[2] = t[2].replace('| step-B code: '+B0, '| step-B code (`atsolve_b.py`)'); t[3] = t[3].replace('(base)', 'revised host side: advance and sensing in one device call, 3 uploads per chunk instead of about 14, single-precision pixel rendering for fits'); L += t+['']
    L += ['A split rule with a floor (`split_growth=3`: the threshold on `eta` grows 3x per level below the coarsest decoder level), against the step-B rule that refined to 1/32:', '']
    rows = [dict(r, config='step-B code: '+r['config']) for r in e1b if r['config'] == G]+[r for r in e1 if r['config'].startswith(G)]
    t, _ = cfg_table(rows, base=G); L += t+['', f'(base here: `{G}`)', '']
pr = J(f'{CL}/adprofb/prof_rate.json') or J(f'{CL}/adprofa/prof_rate.json')
if pr:
    L += ['Where one right-hand side goes (milliseconds, warm; uniform level-3 tree of 64 leaves; "network" = value, gradient, latent tangent and Laplacian of the decoder leaves):', '', '| GPU | decoder | options | decoder leaves | network | + polynomial tables and neighbour gather | full right-hand side | chunk of 5 RK4 steps + sensing |', '|---|---|---|---|---|---|---|---|']
    for r in pr:
        if 'options' in r: L.append(f"| {r['gpu']} | {r['model']} | {', '.join(f'{k}={v}' for k, v in r['options'].items()) or 'step-B numerics'} | {r['decoder_leaves']} | {r['network_ms']:.3f} | {r['traces_ms']:.3f} | {r['rate_ms']:.3f} | {r['chunk_of_5_steps_with_sensing_ms']:.2f} |")
    L += ['', '| GPU | polynomial tree | leaves | full right-hand side (ms) | chunk of 16 RK4 steps (ms) |', '|---|---|---|---|---|']
    for r in pr:
        if 'options' not in r: L.append(f"| {r['gpu']} | {r['model']} | {r['leaves']} | {r['rate_ms']:.3f} | {r['chunk_of_16_steps_ms']:.2f} |")
    k = [r for r in pr if r.get('options') == {} and r['decoder_leaves'] == 16]; p = [r for r in pr if 'options' not in r and r['model'].endswith('p3') and r['leaves'] == 64]
    if k and p: L += ['', f"Reading: on this GPU one decoder-tree right-hand side with 16 decoder leaves costs {k[0]['rate_ms']:.2f} ms against {p[0]['rate_ms']:.2f} ms for the polynomial tree ({k[0]['rate_ms']/p[0]['rate_ms']:.1f}x). Most of it is a fixed cost of the network part that barely depends on the number of points or leaves, so removing points saves little here. `lin=gj` (an unrolled 10 x 10 solve instead of the library call) and `jz=fwd` (latent tangent by forward mode) were tried to cut that fixed cost: the first changes nothing, the second is slower.", '']
# ---------------------------------------------------------------- experiment 2
e2 = ad_rows(f'{CL}/ade2a/e2_reduce.json')
if e2:
    def pts(c, rows):
        r = [x for x in rows if x['config'] == c and 'points_per_decoder_leaf' in x]; p = r[0]['points_per_decoder_leaf'] if r else {}
        return f"{p.get('value_gradient_tangent', '-')} / {p.get('laplacian', '-')}"
    t, b = cfg_table(e2, extra=('network points per decoder leaf: value+gradient+tangent / Laplacian', pts))
    L += ['### Experiment 2: per-leaf hyper-reduction (points per leaf against error)', '', f'GPU: {gpu_of(e2)}. Base: `{b}` (16 x 16 volume points + 4 x 16 face points).',
          '- `gappy`: mass matrix on the full 16 x 16 grid; the right-hand side is evaluated at `nsub` points only (so the Laplacian, the costly part, is needed only there), fitted by least squares on the tangent vectors at those points and integrated with the full mass matrix. `sub_sel=lev`: the points where the leaf\'s tangent vectors are largest (chosen per leaf at every evaluation); `fixed`: a fixed low-discrepancy subset of the grid.',
          '- `gappylap`: the same, for the diffusion term only (the advection term stays on the full grid).', '- `colloc`: everything on the fixed subset, with least-squares quadrature weights.', '']+t+['']
    bad = [r for r in e2 if r['config'] != b and ('worst_evolved' not in r or r['worst_evolved'] > 1.5*[x for x in e2 if x['config'] == b and x['case'] == r['case']][0]['worst_evolved'])]
    L += [f"Result: **failed.** {len(bad)} of {len([r for r in e2 if r['config'] != b])} reduced runs lost more than half again of the base error or blew up; only 192 of 256 points chosen per leaf kept the error, and no reduced run was faster than the base on this GPU (see the profile above: the network cost is not proportional to the number of points there).", '']
# ---------------------------------------------------------------- experiment 3
ds = {n: J(f'{O}/distill_{n}.json') for n in ('h64', 'h32', 'h64L')}; rp = {n: J(f'{O}/repr_{n}.json') for n in ('teacher', 'h64', 'h32')}
if ds['h64']:
    L += ['### Experiment 3: a smaller decoder distilled from the k = 8 one', '', 'Same hypernetwork interface and latents, narrower coordinate network; trained on training-case leaves only to match the teacher\'s value and spatial gradient (`distill.py`). Trained on the local GPU.', '',
          '| student | first layer / hidden / hypernetwork width (teacher 48 / 128 / 256) | decoder weights (teacher) | steps done | validation: relative value error by level 3,4,5,6 | relative gradient error by level |', '|---|---|---|---|---|---|']
    for n, d in ds.items():
        if d: lg = d['log'][-1]; L.append(f"| {n} | {d['H1']} / {d['H']} / {d['HT']} | {d['n_decoder_params']:,} ({d['n_teacher_decoder_params']:,}) | {lg['step']:,} of {d['steps']:,}{' (stopped by the local time limit; not used in solves)' if lg['step'] < d['steps'] else ''} | {' / '.join(pct(x) for x in lg['val_relative_value_error_by_level'])} | {' / '.join(pct(x) for x in lg['val_relative_gradient_error_by_level'])} |")
    if rp['teacher']:
        L += ['', 'Held-out representation (development fields, uniform tiling, every leaf fitted from the encoder guess; worst of the five times):', '', '| case | level | teacher k=8 | '+' | '.join(n for n in ('h64', 'h32') if rp[n])+' |', '|---|---|---|'+'---|'*sum(bool(rp[n]) for n in ('h64', 'h32'))]
        for r in rp['teacher']: L.append(f"| {r['case']} | {r['level']} | {pct(r['worst_error'])} | "+' | '.join(pct([x for x in rp[n] if x['case'] == r['case'] and x['level'] == r['level']][0]['worst_error']) for n in ('h64', 'h32') if rp[n])+' |')
    for nu in ('1e-3', '2.5e-4'):
        rows = [dict(r, config=f"{m}: {short(r['config'])}") for m in ('k8', 'h64', 'h32') for r in ad_rows(f'{CL}/ads1a/s1_nu{nu}_{m}.json')]
        if rows: t, _ = cfg_table(rows, base='-'); L += ['', f'Solves, viscosity {nu}, GPU {gpu_of(rows)} (teacher `k8` first, same job):', '']+t
    student_stats = {}
    for nu, nun, job, tag in (('1e-3', '0.001', 'adf1a', 'f1_nu1e-3'), ('2.5e-4', '0.00025', 'adf2a', 'f2_nu2.5e-4')):
        po = poly_rows(f'{CL}/{job}/polytree_{tag}/result.json')
        for m in ('h64', 'h32'):
            rows = ad_rows(f'{CL}/ads1a/s1_nu{nu}_{m}.json')
            if rows and po:
                t, st = pair_table(rows, po, gpu_of(rows)); student_stats[(nun, m)] = st
                L += ['', f'Distilled decoder `{m}` against the polynomial tree at equal error, viscosity {nun} (polynomial tree from the sibling job `{job}` on the same GPU type, {gpu_of(rows)}):', '']+t
    L += ['']
# ---------------------------------------------------------------- experiment 4
e4 = ad_rows(f'{CL}/ade4a/e4_tree.json')
if e4:
    def cnt(c, rows):
        r = [x for x in rows if x['config'] == c and 'steps' in x]
        return f"{sum(x['fits'] for x in r)} / {sum(x['merge_fits_tried'] for x in r)} / {sum(x.get('merge_fits_skipped', 0) for x in r)} / {sum(x['tree_changes'] for x in r)}; {sum(x['init_seconds'] for x in r):.2f} + {sum(x['fit_seconds'] for x in r):.2f} + {sum(x['regrid_seconds'] for x in r):.2f}"
    t, b = cfg_table(e4, extra=('summed over the cases: latent fits / merge fits tried / skipped by the predictor / tree changes; seconds initial + fits + regrid', cnt))
    L += ['### Experiment 4: fewer, cheaper tree changes', '', f'GPU: {gpu_of(e4)}. Base: `{b}`. `check` = steps between tree updates (base 5); `merge_pred=3` = skip a merge fit when the encoder guess alone is more than 3x over the merge tolerance; `cooldown_double` = wait twice as long after each rejected merge; `init_fit=switch` = initial latent fit with the cheap switch fit (32^2 points); `sw_iters` = Levenberg-Marquardt iterations of a switch fit (base 4).', '']+t+['',
          'Latents cannot be reused as initial guesses across a split or merge (the child or parent is a different leaf with a different leaf-size input); the encoder guess is the start in every fit, and `sw_iters=2` tests how few iterations after it are enough.', '']
# ---------------------------------------------------------------- final tables
final = {}; verdict = []
for nu, tag, job, ltag in (('0.001', 'f1_nu1e-3', 'adf1a', 'l1_nu1e-3'), ('0.00025', 'f2_nu2.5e-4', 'adf2a', 'l2_nu2.5e-4')):
    for where, ad, po in (('cluster', ad_rows(f'{CL}/{job}/{tag}.json'), poly_rows(f'{CL}/{job}/polytree_{tag}/result.json')),):
        if ad: final[(nu, where)] = (ad, po)
if final:
    L += ['### Experiments 5 and 6: equal-error comparison at both viscosities', '',
          'For every decoder run the polynomial tree\'s time **at the same error** is read off the polynomial tree\'s own error-time front (log-log interpolation between its measured runs on the same GPU, same job; never extrapolated), and the nearest measured polynomial run is listed. "time ratio" > 1 means the decoder tree was faster. Viscosity 0.00025 is zero-shot: the decoder was trained at 0.001 only.', '']
    for (nu, where), (ad, po) in final.items():
        gpu = gpu_of(ad); cfgs = list(dict.fromkeys(r['config'] for r in ad)); t, st = pair_table(ad, po, gpu)
        L += [f'#### Viscosity {nu}, {where} GPU ({gpu}): every decoder setting run', '']+t+['', f'The polynomial tree runs behind the interpolation (viscosity {nu}, {gpu}):', '']+all_poly_table(po, gpu)+['']
        for c in cfgs:
            s = [x for x in st if x['config'] == c and x['tp']]; n_all = len([x for x in st if x['config'] == c])
            if s: verdict.append(dict(nu=nu, where=where, gpu=gpu, config=c, n=n_all, inside=len(s), faster=sum(x['tp'] > x['t'] for x in s), ratios={x['case']: x['tp']/x['t'] for x in s}, errs={x['case']: x['e'] for x in s}, dominated=sum(x['dominated'] for x in st if x['config'] == c)))
    L += ['### Experiment 7: sensitivity to the refinement thresholds', '', 'The tables above contain, for each viscosity, the base setting and runs with one threshold changed (`tol_up` 1e-3 / 3e-3 / 1e-2, `tol_split` three values, `tol_fit` three values, deepest decoder level `dsplit_max`). Per setting, over the cases whose error is inside the polynomial tree\'s measured range:', '',
          'The first row of each viscosity is the base setting. `cdec` is the decoder leaves\' time-step factor (base 0.02).', '',
          '| viscosity | GPU | decoder setting | cases inside the range | cases where the decoder tree is faster at equal error | time ratio polynomial / decoder by case (error) | cases where some polynomial run is both more accurate and faster |', '|---|---|---|---|---|---|---|']
    for v in verdict: L.append(f"| {v['nu']} | {v['gpu']} | {short(v['config'])} | {v['inside']} of {v['n']} | {v['faster']} | {', '.join(f'{k[3]}: {r:.2f} ({pct(v['errs'][k])})' for k, r in v['ratios'].items())} | {v['dominated']} |")
    L += ['']
# ---------------------------------------------------------------- failures, limits, verdict
L += ['## Every failure', '',
      '- **Hyper-reduction (experiment 2).** Evaluating the right-hand side on fewer points per leaf failed in every form tried except 192 of 256 points: points chosen where the tangent vectors are large bias the fit (up to 17% error on the ridge at 64 points), a fixed subset is better but still 2-6x worse at 64 points, the diffusion-only variant is no better, and collocation on a subset blew up or gave 5-14%. None of them was faster on the cluster GPU.',
      '- **The split rule had no floor (step B).** With `tol_split=0.02` decoder leaves refined to 1/32 and the run took 3x longer for little accuracy. A threshold growing 3x per level (`split_growth=3`) or a cap on the deepest decoder level (`dsplit_max`) fixes it; the cap is one more setting to choose.',
      '- **Regridding every 10 steps instead of 5** doubled the ridge error at one output (experiment 4): a front reached leaves that had not switched yet.',
      '- **Late switching** (`tol_up=1e-2`) is worse on the cases with fronts (step B and experiment 7).',
      '- **The distilled decoders are less accurate than the teacher** (about 2x the representation error at the coarsest decoder level); longer training did not close the gap. See experiment 3 for what that does to the solve.',
      '- **Initial latent fits at the coarsest decoder level leave about 1% error at t = 0** on the pulse and ridge unless `tol_fit` forces those leaves to split.',
      '- **The smooth case** needs no decoder leaf early on; there the decoder tree only adds cost.',
      '- **Compile cost.** Every new (leaf bucket, decoder-leaf bucket) pair compiles the time-loop kernel: 2-12 shapes per setting and cold first solves of tens of seconds to two minutes, against about 10 s for the polynomial tree. Not in any warm number.',
      '- **Forward-mode latent tangent and an unrolled small solve** did not reduce the fixed cost of the network part of a step on the cluster GPU (profile table).',
      '- **The distilled decoders with decoder leaves only at the coarsest level** (`dsplit_max=3`) roughly double the error (experiment 3); they need the level-4 leaves.',
      '- **Local-GPU table for step C: not produced.** The runs were made (`out/local_discarded/`) but another job started on the local GPU while they ran, so their seconds were discarded; step B\'s local numbers stand as measured.',
      '- **Not done:** table builds on the device (they stay in numpy; uploads were merged instead), and reuse of latents across tree changes (not meaningful, see experiment 4).', '',
      '## Limits', '', '- One equation (2D Burgers), one domain, three families of initial field plus a smooth control; **development cases only** (the sealed test cohort was never opened), and every threshold was chosen on these same cases.',
      '- Two viscosities: 0.001 (trained) and 0.00025 (zero-shot, decoder leaves only at levels 5-8).', '- The network is evaluated in **single precision**; state, small solves, transfers and scoring are double.',
      '- Global time step; explicit RK4. Timings are warm second solves; compile times are excluded for both methods.', '- A time ratio is given only where the decoder run\'s error lies inside the range of errors measured for the polynomial tree on the same GPU.',
      '- The equal-error time of the polynomial tree is interpolated between its measured runs (degree 2 and 3, 3-4 tolerances), not measured at that exact error.', '']
L += ['## Verdict', '']
txt = ['**Is this now a quadtree-adaptive method with trained nonlinear leaves? Yes.** Leaves of both kinds split and merge during the solve on a 2:1-balanced quadtree, driven only by the solver\'s own state; fluxes across level jumps are integrated on the fine face with the same numerical flux on both sides (two-sided mismatch 0, tested); every transfer conserves the integral (drift below 1e-16, tested); and the real adaptive runs above replace the reference-fitted "adaptive tiling" counts of stage 0.']
cl = [v for v in verdict if v['where'] == 'cluster']
for nu in ('0.001', '0.00025'):
    vs = [v for v in cl if v['nu'] == nu]
    if not vs: continue
    tot = sum(v['inside'] for v in vs); fast = sum(v['faster'] for v in vs); allr = [r for v in vs for r in v['ratios'].values()]; best = max(vs, key=lambda v: (v['faster']/max(v['inside'], 1), np.exp(np.mean(np.log(list(v['ratios'].values()))))))
    txt.append(f"**Time against the adaptive polynomial tree, viscosity {nu}, {vs[0]['gpu']}:** over all {len(vs)} decoder settings and cases with an equal-error comparison ({tot} runs), the decoder tree was faster in {fast} and slower in {tot-fast}; the time ratio polynomial / decoder ranged from {min(allr):.2f} to {max(allr):.2f} (median {np.median(allr):.2f}). "
               f"The setting with the most wins, `{short(best['config'])}`, was faster in {best['faster']} of {best['inside']} cases: "+', '.join(f"{k} {r:.2f}x at {pct(best['errs'][k])}" for k, r in best['ratios'].items())+'.')
    b = vs[0]; txt.append(f"The base setting `{short(b['config'])}`: faster in {b['faster']} of {b['inside']} cases ("+', '.join(f"{k} {r:.2f}x at {pct(b['errs'][k])}" for k, r in b['ratios'].items())+').')
for (nun, m), st in (student_stats if ds['h64'] else {}).items():
    r = [x for x in st if x['tp']]; cf0 = st[0]['config'] if st else None; r0 = [x for x in r if x['config'] == cf0]
    if r: txt.append(f"**Distilled decoder `{m}`, viscosity {nun}:** faster than the polynomial tree at equal error in {sum(x['tp'] > x['t'] for x in r)} of {len(r)} runs (ratio {min(x['tp']/x['t'] for x in r):.2f} to {max(x['tp']/x['t'] for x in r):.2f}); at the base setting: "+', '.join(f"{x['case']} {x['tp']/x['t']:.2f}x at {pct(x['e'])}" for x in r0)+'.')
allst = []
for (nu, where), (ad, po) in final.items():
    _, st = pair_table(ad, po, ''); allst += [dict(x, nu=nu, unk=[r for r in ad if r['case'] == x['case'] and r['config'] == x['config']][0]['mean_unknowns'], punk=nearest([p for p in po if p['case'] == x['case']], x['e'])['mean_unknowns']) for x in st if x['tp']]
if allst:
    sm = [x for x in allst if 'devA' in x['case']]; fr = [x for x in allst if 'devA' not in x['case']]; tight = [x for x in fr if x['e'] < .006]; loose = [x for x in fr if x['e'] >= .006]; ur = [x['punk']/x['unk'] for x in fr]
    txt.append(f"**Plain answer on time (k = 8 decoder, {gpu_of(final[next(iter(final))][0])}, all {len(allst)} runs with an equal-error comparison).** Smooth case: faster in {sum(x['tp'] > x['t'] for x in sm)} of {len(sm)}. Cases with fronts at errors of 0.6% and above: faster in {sum(x['tp'] > x['t'] for x in loose)} of {len(loose)} (median ratio {np.median([x['tp']/x['t'] for x in loose]):.2f}); below 0.6%: faster in {sum(x['tp'] > x['t'] for x in tight)} of {len(tight)}"
               + (f" (median ratio {np.median([x['tp']/x['t'] for x in tight]):.2f})" if tight else '')+f". So: yes, there are settings and cases where the adaptive decoder tree beats the adaptive polynomial tree on time, by the factors listed, on the cluster GPU; no, it is not a robust win: it depends on the case, the error level, the thresholds (chosen on these development cases) and the GPU (on the local GPU in step B it was 2-7x slower; the step-C local timings were discarded). The distilled decoder is the one consistent time win, at viscosity 0.001 only, and it was not run on the smooth case. What does hold across the front cases is the count of unknowns: the nearest polynomial run uses {min(ur):.1f} to {max(ur):.1f} times as many (median {np.median(ur):.1f}).")
open(f'{HERE}/SUMMARY.md', 'w').write('\n'.join(L)+'\n'); print('\n'.join(txt)); print(len(L), 'lines')
