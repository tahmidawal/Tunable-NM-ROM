"""Generate the report and coordinating log from checked JSON. Formatting from conv-complexity."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def ok(x):
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def f(x, d=2):
    if not ok(x):
        return '—'
    return f'{round(x,d)+0.:.{d}f}'


def pct(x, d=3):
    return f'{100 * x:.{d}g}%' if ok(x) else '—'


def sci(x, d=2):
    return f'{x:.{d}e}' if ok(x) else '—'


def ci(c, d=3):
    return f'[{f(c[0], d)}, {f(c[1], d)}]' if c and ok(c[0]) and ok(c[1]) else '—'


def ms(x):
    return f'{1e3 * x:.3g}' if ok(x) else '—'


def ordered(panel):
    return sorted(panel.items(), key=lambda kv:(int(kv[0].split('/')[0]),kv[0]))


def tab(head, rows):
    esc = lambda c: str(c).replace('|', '\\|')
    out = ['| ' + ' | '.join(esc(c) for c in head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    for r in rows:
        assert len(r) == len(head), (head, r)
        out.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    return '\n'.join(out)



def seq(x,fn=str):
    return ', '.join(fn(a) for a in x) or '—'


def est(a,d=3):
    if a['rate'] is None:
        return 'insufficient pairs'
    if d==5 and abs(a['rate'])<1e-5:
        return f"{sci(a['rate'])} [{seq(a['ci'],sci)}]"
    if ok(a['ci'][0]) and abs(a['ci'][0]-a['ci'][1])<.001:
        d = max(d,4)
    return f"{f(a['rate'],d)} {ci(a['ci'],d)}"


def interval(a,i):
    return f"{sci(a['median'][i])} [{sci(a['median_ci'][0][i])}, {sci(a['median_ci'][1][i])}]"


def setup(F):
    return (F[k] for k in ('config','q1','q2','q3','q4','q5','q6','inventory','match'))

def region(p):
    return est(p['fit']) if p.get('fit') else 'insufficient saturated levels'

def speed(a):
    if not a or not a['winner']:
        return 'no match'
    return f"{a['speedup']:.4g}× [{seq(a['ci'],lambda x:format(x,'.4g'))}]"

def width_result(m,a):
    if not a['median']:
        return f"{m} has no common valid cohort."
    label = 'converged' if all(v['converged'] for v in a['anchors']) else 'descriptive'
    return f"{m} medians are {seq(a['median'],lambda x:pct(x,4))}. The {label} width slope is {est(a)}."

def headlines(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    r = C['cost_width']
    a,b = W['GAL'],W['LSPG']
    flat = sum(h['flat'] for k,h in H.items() if k!='gap')
    full = P['PS/mesh']['stages']['total']
    st = P['model/mesh']['stages']
    pairs = sum(sum(v['used']) for v in T.values())
    total = sum(len(v['used']) for v in T.values())
    speeds = X['dense'][str(r)]['choices']
    return [
        f"In the post-data floor check at widths {seq(C['widths'])}, "+width_result('GAL',a)+' '+width_result('LSPG',b),
        f"At width {r}, dense-time speedups are {speed(speeds.get('median'))} for median matching, "
        f"{speed(speeds.get('worst'))} for worst-case matching and {speed(speeds.get('joint'))} for both. "
        "A ratio below unity means the classical query is cheaper.",
        f"Spectral spatial error decays from {sci(A['space']['median'][0])} to {sci(A['space']['median'][-1])}. "
        f"Time orders by self-convergence are {est(F['q1_self']['time'])} for CN/AB and {est(F['q1_self']['fdTime'])} for FD. "
        f"The FD space order is {est(A['fdSpace']['fit'])}.",
        f"{flat} of {len(H)-1} output-mesh fits are flat. {pairs} of {total} tested halving pairs qualify. "
        f"At width {r}, tight orders are {est(T[f'{r}/GAL/tight'])} for GAL and {est(T[f'{r}/LSPG/tight'])} for LSPG.",
        f"The throughput-qualified exponents against grid points are {region(full)} for the spectral solver, "
        f"{region(st['total'])} for the full model and {region(st['decode'])} for decoding.",
        f"Descriptive slopes against quadrature point count in width order are {seq([est(Q[str(w)]) for w in C['widths']])}."
    ]

def quality(F):
    I=F['inventory']
    checks = [s['gate'] for s in I.values()]
    swaps,times = zip(*(v for g in checks for v in g['controls'].values()))
    return (f"Independent scoring reproduced {sum(z['compared'] for z in checks):,} frame errors. "
            f"The largest absolute difference was {sci(max(z['worst'] for z in checks))}. "
            f"The smallest breaks under case swaps and time shifts were {sci(min(swaps))} and {sci(min(times))}. "
            f"Of {sum(z['rows'] for z in I.values()):,} records, {sum(z['invalid'] for z in I.values())} failed validity. "
            f"The v2 allocations consumed {F['hours']:.4f} GPU-hours.")

def report(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    lines = []
    w = lines.append
    w('# Two-dimensional Navier–Stokes at paper scale')
    w('This report gives the v2 convergence, cost and accuracy-matched results for the periodic vortex pair. '
      'Estimates are final for the registered cohort except where marked descriptive or provisional.')
    w('## Findings')
    w('\n'.join('- '+v for v in headlines(F)))
    pilot = F['pilot']
    w(f"**Pilot only.** The [v1 report](REPORT-v1.md) and [entry](LAB-LOG-ENTRY-v1.md) remain archived. "
      f"Its widths {seq(pilot['config']['widths'])} gave GAL medians {seq(pilot['floor']['median'],pct)}. "
      f"The small-grid spectral exponent {est(pilot['spectral'])} includes launch latency. "
      "Neither pilot cohort nor timing data enter the new fits.")
    w('![Error, cost, and matching by bank width and mesh](v2/checks/study.png)')
    w('## Experiment and intervals')
    w(f"Two smooth co-rotating vortices evolve on a periodic unit square through $T={C['T']}$. "
      f"The viscosity is log-uniform on $[{seq(C['nu'])}]$. The bank uses {C['train_count']} training cases and "
      f"the study uses {C['cases']} separate evaluation cases. Training, network and evaluation seeds are "
      f"{C['train_seed']}, {C['net_seed']} and {C['seed']}. "
      f"Outside matching, each score is the largest velocity error over {C['outputs']} evolved outputs, divided by the initial reference norm.")
    w(r'$$ e=\max_{j>0}\frac{\lVert u(t_j)-u_{\rm ref}(t_j)\rVert_2}{\lVert u_{\rm ref}(0)\rVert_2}. $$')
    w(f"Brackets give paired 95% percentile intervals from {C['bootstrap']} case resamples, seed {C['boot_seed']}. "
      f"Slopes use log medians against the log of the stated variable. Outliers exceed {C['outlier']} times their cell median and remain included. "
      "Each fit uses cases valid across its full comparison. Lists follow the stated order of levels. "
      "The [design](DESIGN-v2.md) and [numerical settings](v2/study.json) identify all registered rules.")
    w('## Q1. How quickly do the full-order solvers converge?')
    w(f"At {C['reference']} steps the Fourier solver uses the strict two-thirds rule and a reference with "
      f"{C['ref_grid']} nodes per side. The spatial decay is spectral and has no fixed power-law order. "
      f"The coarse solver restricts that grid's input to {C['coarse']} nodes per side, evolves it and pads the output back.")
    a = A['space']
    rows = [[n,k,interval(a,i),sci(a['worst'][i]),a['outliers'][i],a['flags'][i]] for i,(n,k) in enumerate(zip(a['levels'],a['cutoff']))]
    a = A['coarse']
    rows.append([f"coarse {C['coarse']}",(C['coarse']-1)//3,interval(a,0),sci(a['worst'][0]),a['outliers'][0],a['flags'][0]])
    w(tab(['Grid side','Mode cutoff per axis','Median error [95% CI]','Maximum','Outliers','Reference flags'],rows))
    w(f"Refining the reference grid to {C['check_grid']} changes the velocity by {interval(A['spaceGap'],0)} in the median "
      f"(maximum {sci(A['spaceGap']['worst'][0])}). Doubling the step count gives {interval(A['timeGap'],0)} "
      f"(maximum {sci(A['timeGap']['worst'][0])}). The absolute warning threshold is {sci(C['ref_limit'])}.")
    w(f"The finite-difference comparator uses the September Arakawa scheme and implicit midpoint, solved with Newton–BiCGStab. "
      f"The largest relative nonlinear residual was {sci(F['newton'])}. The spatial fit uses the finest "
      f"{len(A['fdSpace']['fit']['x'])} grids at {C['fd_reference']} steps. "
      f"Time fits use the {C['ref_grid']} grid and each solver's own fine solution "
      f"({C['reference']} and {C['fd_reference']} steps respectively).")
    rows = []
    for key,label in [('time','CN/AB time'),('fdSpace','FD space'),('fdTime','FD time')]:
        a = A[key]
        rows.append([label,seq(a['levels']),seq(a['median'],sci),seq(a['outliers']),seq(a['fit']['pair'],f),est(a['fit'])])
    w(tab(['Registered fit','Steps or grid sides','Median errors','Outliers','Adjacent orders in fit','Order [95% CI]'],rows))
    w(f"Reference flags by level count cases where refinement exceeds the smaller of {sci(C['ref_limit'])} "
      f"and {pct(C['floor'])} of the observed error. Spectral time has {seq(A['time']['flags'])} "
      f"and FD space has {seq(A['fdSpace']['flags'])}. The FD time comparison has no separate finer reference check.")
    sensitive = [n for n,v in zip(A['time']['levels'],A['time']['sensitive']) if v]
    w(f"**Registered sensitivity.** At step counts {seq(sensitive)} the reference time difference exceeds "
      f"{pct(C['floor'])} of the median CN/AB error. A finite comparison step can steepen the apparent order. "
      "For a separate check, the following fits compare adjacent trajectories directly, using their coarser time step.")
    w(tab(['Solver','Median self-distances','Adjacent orders','Time order [95% CI]'],
          [[name,seq(a['median'],sci),seq(a['pair'],f),est(a)] for name,a in
           [('CN/AB',F['q1_self']['time']),('FD midpoint',F['q1_self']['fdTime'])]]))
    w('### How the bank was trained')
    d = F['train']
    w(f"Each of {C['train_count']} trajectories contributes {C['train_outputs']+1} snapshots including the initial condition. "
      f"We center by kinetic energy and normalize by initial velocity norm, then keep the leading {C['components']} singular components. "
      f"Fixed Fourier features through frequency {C['feature_band']} feed {len(C['hidden'])} SiLU layers of width {C['hidden'][0]}. "
      f"The scalar-potential curls are projected to divergence-free modes through {C['band']} per axis. "
      "This combines the original paper architecture with the later dense sampling. The periodic product initialization is specific to this port.")
    w(f"Adam ran for {C['adam']} updates at learning rate {sci(C['lr'])}. "
      f"The two L-BFGS phases stopped on relative objective reduction after "
      f"{seq([a['iterations'] for a in d['stages'] if 'iterations' in a])} iterations. "
      "The initialization already accounts for much of the fit. The table separates squared projection loss, "
      f"energy above frequency {C['tail']} and squared orthogonality error. The latter enters the final objective with weight {C['orth']}.")
    w(tab(['Training stage','Projection loss','High energy','Orthogonality error'],
          [[a['stage'],*map(sci,a['terms'])] for a in d['stages']]))
    w(f"After QR, a singular value decomposition orders normalized projected training snapshots. "
      "POD gives a training-only lower bound at the same retained band. The following errors are relative root-sum-squares over training snapshots. "
      f"Each prefix uses the first multiple of four covering {pct(C['energy'])} of the energy of every column. "
      f"The full tested tensor uses {C['rule']**2} off-mesh Gauss points by default.")
    w(tab(['Width','POD error','Neural error','Tests','Minimum coverage','Finest tensor discrepancy'],
          [[r,pct(d['pod'][i],4),pct(d['learned'][i],4),F['meta'][str(r)]['M'],pct(F['meta'][str(r)]['min_seen'],6),
            sci(F['meta'][str(r)]['tensor_gap'])] for i,r in enumerate(C['widths'])]))
    w('## Q2. Does a finer output grid improve the model?')
    w(f"On grid sides {seq(C['meshes'])}, we reprojected the input and decoded the same bank. Each grid has its own spectral reference. "
      f"Step-halving differences have medians {seq(H['gap']['median'],sci)} and maxima {seq(H['gap']['worst'],sci)}. "
      f"The model takes {C['mesh_steps']} production steps. Flat requires the entire interval in "
      f"$[-{C['flat']},{C['flat']}]$ for the slope in $h=1/N$. Reference flags count cases over the smaller of "
      f"{sci(C['ref_limit'])} and {pct(C['floor'])} of model error.")
    w(tab(['Width / form','Cases','Median error','Outliers','Reference flags','Adjacent slopes','Slope [95% CI]','Flat'],
          [[k,a['cases'],seq(a['median'],lambda x:pct(x,5)),seq(a['outliers']),seq(a['ref_flags']),
            seq(a['pair'],sci),est(a,5),'yes' if a['flat'] else 'no']
           for k,a in ordered({k:a for k,a in H.items() if k!='gap'})]))
    w("Every output grid resolves the retained bank frequencies. Refining the grid changes the sampled input and reference, "
      "while the space of candidate velocity fields stays fixed.")
    w('## Q3. What time order survives the tolerance check?')
    w(f"Midpoint step counts are {seq(C['steps'])}. Production, tight and audit tolerances are {sci(C['prod'])}, "
      f"{sci(C['tight'])} and {sci(C['tighter'])}. LSPG tests the column-normalized residual gradient. "
      "GAL solves the tangent equations with root residual scaled by column norms, time step and preceding state norm. "
      "The formal second-order expectation applies to Galerkin. LSPG orders are empirical.")
    w(f"Distance $d$ compares consecutive steps in physical coordinates. Contamination $s$ compares a solve with the next tighter solve. "
      f"The threshold is {C['qual']} times the larger endpoint median of $s$. Each bootstrap draw repeats the comparison. "
      "Only passing distances enter the fit. The interval conditions on draws with at least two qualifying distances.")
    rows = []
    for k,a in ordered(T):
        mark = ''.join('Y' if v else '–' for v in a['used'])
        adj = [f(v)+('' if a['used'][i] and a['used'][i+1] else '*') for i,v in enumerate(a.get('case_order',[]))]
        rows.append([k,a['cases'],seq(a['median'],sci),seq(a.get('threshold',[]),sci),mark,seq(adj),est(a),pct(a['short'])])
    w(tab(['Width / form / level','Cases','Median $d$','Threshold','Qualified','Adjacent orders','Order [95% CI]','Short draws'],rows))
    w('Adjacent orders are medians of case orders. An asterisk identifies an unqualified endpoint. '
      'The [fit archive](v2/checks/fits.json) includes all contamination medians and eligible cases.')
    w('## Q4. What error remains at each width?')
    orig=F['q4registered']
    w(f"**Registered comparison, descriptive.** At {C['steps'][-1]} tight steps the median errors changed little, "
      f"but some trajectory distances from {C['steps'][-2]} steps exceeded {pct(C['floor'])} of the fine error. "
      "The original fits cannot establish the converged width rate.")
    w(tab(['Form','Median errors by width','Distance / floor by width','Descriptive rate [95% CI]'],
          [[m,seq(a['median'],lambda x:pct(x,4)),seq([pct(z['dist']) for z in a['anchors']]),est(a)] for m,a in orig.items()]))
    coarse,fine = F['extension']['steps']
    w(f"**Post-data extension V2-A1.** Compare {fine} against {coarse} steps at the original tolerances. "
      f"The change in median error, trajectory distance and tight-to-audit contamination must each be below {pct(C['floor'])} of the fine median. The width rate includes changing test counts. "
      "A failed check makes the corresponding rate descriptive.")
    rows = []
    for m in ['GAL','LSPG']:
        a = W[m]
        for i,v in enumerate(a['anchors']):
            rows.append([m,v['r'],a['cases'],interval(a,i),pct(a['worst'][i]),a['outliers'][i],
                         pct(v['delta']),pct(v['dist']),pct(v['solver']),'yes' if v['converged'] else 'no'])
    w(tab(['Form','Width','Cases','Median error [95% CI]','Maximum','Outliers','Change / floor','Distance / floor',
           'Solver / floor','Converged'],rows))
    w(tab(['Form','All-width rate [95% CI]','Adjacent rates','Interpretation'],
          [[m,est(a),seq(a['pair'],lambda x:f(x,4)),'converged' if a['anchors'] and all(v['converged'] for v in a['anchors']) else 'descriptive']
           for m,a in W.items()]))
    for key,row in F['extension']['failed'].items():
        _,width,method,steps,lev,i=key.split('/')
        w(f"**Exclusion.** At width {width}, case {i} in {method} missed the {sci(C[lev])} audit threshold "
          f"at {row['failed']} of {steps} steps (peak normalized gradient {sci(row['max_stat'])}). "
          f"We excluded that case from all {method} width comparisons in the extension. The two methods therefore use different cohorts.")
    shared = F['extension']['shared']
    w(f"**Descriptive sensitivity.** On the same {shared['GAL']['cases']} cases, median errors by width are "
      f"{seq(shared['GAL']['median'],lambda v:pct(v,4))} for GAL and {seq(shared['LSPG']['median'],lambda v:pct(v,4))} for LSPG. "
      "The small difference at the widest bank gives little evidence that either method is more accurate.")
    if all(W[m]['median'] for m in W):
        best,m,r = min((v,m,r) for m,a in W.items() for r,v in zip(C['widths'],a['median']))
        w(f"The smallest median in this extension is {pct(best,5)} at width {r} with {m}, "
          f"{'below' if best<F['target'] else 'above'} the requested {pct(F['target'])} target. "
          f"The first-to-last reduction factors are "
          f"{seq([f(W[k]['median'][0]/W[k]['median'][-1])+'×' for k in ('GAL','LSPG')])} for GAL and LSPG. "
          f"From width {C['widths'][-2]} to {C['widths'][-1]}, the changes are "
          f"{seq([pct(W[k]['median'][-1]/W[k]['median'][-2]-1,3) for k in ('GAL','LSPG')])}. "
          "The training projection errors also flatten at high width while the POD tail keeps shrinking. "
          "The measured rate describes this width range. The plateau makes extrapolation unreliable.")
    w('### Total error as the step count increases')
    w(tab(['Width / form / level','Median error','Maximum','Outliers'],
          [[k,seq(a['total']['median'],lambda x:pct(x,4)),seq(a['total']['worst'],pct),seq(a['total']['outliers'])] for k,a in ordered(T)]))
    w('## Q5. When does grid size drive query cost?')
    cost = I['scale']
    w(f"Job {cost['job']} used one {cost['gpu'].split(',')[0]} and {C['cost_cases']} cases. "
      f"Each candidate had {C['reps']} timed repetitions per case. A block used at least {C['burn']} seconds of GPU burn-in after compilation. "
      f"Block order used seed {C['timing_seed']}. We take medians over repetitions, then cases. "
      f"The full spectral solver uses {C['cost_fixed']} steps. LSPG uses width {C['cost_width']} at {C['mesh_steps']} production steps. "
      "Host-to-host timing includes input transfer and physical output transfer. Stage medians need not add up to the total median.")
    p = P['PS/mesh']
    g = P['model/mesh']
    st = g['stages']
    w(tab(['Side','Spectral ms','Model ms','Project ms','Evolve ms','Decode ms','Spectral error','Model error','Outliers PS / model'],
          [[n,ms(p['stages']['total']['median'][i]),*[ms(st[k]['median'][i]) for k in ['total','project','evolve','decode']],
            pct(p['scores']['median'][i]),pct(g['scores']['median'][i]),
            f"{p['stages']['total']['outliers'][i]} / {st['total']['outliers'][i]}"] for i,n in enumerate(p['grid'])]))
    w(f"Fit only the high-end contiguous range sustaining at least {pct(C['plateau'])} of each path's peak observed grid throughput, "
      "with at least three levels. This is a throughput criterion for a complete path including transfers. "
      "It cannot measure occupancy of individual kernels. Evolution has fixed dimension and no mesh exponent.")
    w(tab(['Path','Throughput by side (million grid points/s)','Qualifying sides','Exponent in $n=N^2$ [95% CI]'],
          [[k,seq(a['throughput'],lambda x:f(x/1e6,3)),seq(a['region']),region(a)] for k,a in
           [('Spectral',p['stages']['total']),('Model',st['total']),('Project',st['project']),('Decode',st['decode'])]]))
    w(f"Across these sizes the evolution median ranges from {min(st['evolve']['median'])*1000:.2f} to "
      f"{max(st['evolve']['median'])*1000:.2f} ms. Projection alone did not sustain the qualifying throughput for enough levels. "
      f"At side {p['grid'][-1]}, decoding accounts for about {pct(st['decode']['median'][-1]/st['total']['median'][-1])} "
      "of the median query time. The main cost at that size is returning the velocity fields.")
    w(f"The separate step ladder holds the grid side at {C['cost_grid']}. "
      "Each fit uses the full registered step ladder. The step counts differ across methods.")
    w(tab(['Path','Steps','Median ms','Outliers','Exponent in steps [95% CI]'],
          [[kind+' '+k,seq(a['grid']),seq(t['median'],ms),seq(t['outliers']),est(t)] for kind in ['PS','model']
           for a in [P[kind+'/steps']] for k,t in a['stages'].items()]))
    w('### Which classical query matches the model most cheaply?')
    cost = I['match']
    configs = X['configurations']
    classical = [a for k,a in configs.items() if not k.startswith('model')]
    w(f"Job {cost['job']} used one {cost['gpu'].split(',')[0]}. All {C['cases']} cases return "
      f"{C['train_outputs']+1} frames at side {C['ref_grid']}. The classical ladder crosses spectral sides "
      f"{seq(C['match_grids'])} with {seq(C['match_steps'])} steps and FD sides {seq(C['match_fd'])} with "
      f"{seq(C['match_fd_steps'])} steps. Each configuration gets two warm calls and each timed block starts with GPU burn-in. "
      f"Times use {C['match_reps']} repetitions per case. Each score uses the timed trajectory.")
    w("Largest error over evolved frames is computed first for each case. Eligible classical queries must match the median, "
      "the maximum, or both across cases. We discard solver failures, nonfinite results and any candidate with worst error greater than unity. "
      "Speedup equals the cheapest eligible classical median time divided by model median time. Case resampling repeats the selection "
      "with stability fixed and holds each case's repetition median fixed. Intervals condition on a match. Maxima describe this sample only.")
    for win,stride in [('dense',1),('outputs',4)]:
        w(f"#### Scoring at {C['train_outputs']//stride} evolved times")
        w(f"Of {len(classical)} classical candidates, {sum(a[win]['stable'] for a in classical)} passed stability. "
          f"All model queries use {C['mesh_steps']} production LSPG steps. "
          "The time to return all frames is the same for both scoring windows.")
        rows,solutions=[],[]
        for r in C['widths']:
            pair = X[win][str(r)]
            a = configs[pair['model']]
            rows.append([r,pct(a[win]['median'],4),pct(a[win]['worst'],4),a[win]['outliers'],
                         ms(a['time']['median'][0]),a['failures']])
            for metric in ('median','worst','joint'):
                z = pair['choices'].get(metric)
                if not z:
                    solutions.append([r,metric,'invalid model']+['—']*8)
                    continue
                ref = configs.get(z['winner'])
                fd = z['by_family']['FD']
                solutions.append([r,metric,z['winner'] or 'none',
                     pct(ref[win]['median'],4) if ref else '—',pct(ref[win]['worst'],4) if ref else '—',
                     ms(ref['time']['median'][0]) if ref else '—',speed(z),z['unmatched'],
                     fd['winner'] or 'none',speed(fd),z['by_family']['PS']['winner'] or 'none'])
        w(tab(['Width','Model median','Model maximum','Outliers','Model ms','Failed cases'],rows))
        w(tab(['Width','Match','Cheapest','Median','Maximum','ms','Speedup [95% CI]','Unmatched draws',
               'Best FD','FD speedup [95% CI]','Best PS'],solutions))
    matches = X['dense']
    fd_best = {s:min((a['dense'][s],name) for name,a in configs.items() if name.startswith('FD/') and a['dense']['stable'])
               for s in ['median','worst']}
    ratios = [matches[str(r)]['choices']['joint']['speedup'] for r in C['widths'] if matches[str(r)]['choices']]
    if ratios and all(v and v<1 for v in ratios):
        w(f"At the dense times, the fastest solver meeting both thresholds was "
          f"{f(1/max(ratios),1)}–{f(1/min(ratios),1)} times faster than LSPG across the widths. "
          "Every dense-time joint winner used the full output grid. A smaller spectral solve also has to restrict the input and interpolate the outputs. "
          "The ladder measures the combined cost and cannot separate the effect of those operations from differences in transform efficiency.")
    w(f"The smallest dense-time FD median is {pct(fd_best['median'][0],4)} ({fd_best['median'][1]}). "
      f"Its smallest worst-case error is {pct(fd_best['worst'][0],4)} ({fd_best['worst'][1]}). "
      "A missing FD match means none of the tested FD configurations met that threshold. "
      "The large-grid fixed-step timings answer a different question and do not imply an accuracy-matched speedup at those sizes.")
    w('Every candidate, case-level timing repetition and resampled winner frequency is available in the '
      '[timed results](v2/runs/vmatch/archive/output/result.json) and [fit archive](v2/checks/fits.json).')
    w('## Q6. How many quadrature points are needed?')
    q = F['quadrature']
    w(f"Compare each product Gauss order {seq(q[:-1])} against {q[-1]} per axis. Fit all non-finest levels in "
      f"$m=q^2$ at {C['quad_steps']} tight LSPG steps. An asterisk flags a distance at or below "
      f"the larger of {sci(F['noise_floor'])} and {C['qual']} times the tight-to-audit change. "
      "The descriptive fits mix quadrature decay and numerical floors.")
    w(tab(['Width','Cases','Median distance to finest','Outliers','Descriptive slope [95% CI]'],
          [[r,a['cases'],seq([sci(v)+('*' if flag else '') for v,flag in zip(a['median'],a.get('small',[]))]),
            seq(a['outliers']),est(a)] for r,a in ordered(Q)]))
    w('## Integrity and limits')
    w(quality(F))
    w("**Rejected jobs, V2-A2.** The first extension batch produced trajectories but its independent audit tried to open an absent copy of the bank in the output directory. "
      "We discarded the entire batch, corrected the checkpoint path and reran the same configurations. "
      "Only the reruns enter the post-data analysis. GPU accounting includes the failed allocations.")
    w(tab(['Rejected attempt','Job','GPU','Seconds','Source commit'],
          [[a['attempt'],a['job'],a['gpu'].split(',')[0],a['seconds'],a['commit'][:12]] for a in F['rejected']]))
    bad=F['failed_span']
    if bad:
        w(f"The span job recorded {len(bad)} failed trajectories. These rows are excluded using the common-case rule. "
          "The table identifies every affected width, quadrature order and zero-based case.")
        w(tab(['Trajectory','Failed steps'],[[k,v] for k,v in bad.items()]))
    w(f"Independent curl reconstruction differed by at most {sci(max(g['gate']['bank_gap'] or 0 for g in I.values()))}. "
      f"The maximum physical versus modal self-distance discrepancy was {sci(F['physical']['worst'])}. "
      f"Reference time checks across the classical and span jobs differ by at most {sci(F['repeat'])}. "
      "For large grids the physical score uses a padded spectral reference. The independent check uses retained coefficients plus discarded energy. "
      "Every job used one GPU, double precision and highest matrix multiplication precision. Job times include compilation and audit.")
    w(tab(['Task','Job','GPU','Seconds','Rows','Invalid','Affinity warnings','Source commit'],
          [[k,a['job'],a['gpu'].split(',')[0],a['seconds'],a['rows'],a['invalid'],a['affinity'],a['commit'][:12]] for k,a in I.items()]))
    w('Processor affinity warnings concern CPU binding. Logs and checksums remain under [runs](v2/runs). '
      'The [registered design](DESIGN-v2.md) and [source configuration](v2/study.json) give the complete cohort and method choices. '
      'Intervals cover case variation for one bank, horizon and vortex family. Training-seed effects, longer horizons and configurations outside the ladder remain open.')
    w(glossary())
    return '\n\n'.join(lines)+'\n'

def glossary():
    return r"""## Glossary

- **Case, side, cutoff, step.** A case fixes the vortex positions, strength and viscosity. A grid of side $N$ contains $N^2$ points. The cutoff is the largest retained integer frequency per coordinate. Steps divide the same time horizon into equal intervals.
- **Spectral or PS, CN/AB, coarse, FD.** PS evolves Fourier coefficients and removes frequencies that would fold back into retained modes. CN/AB pairs Crank–Nicolson diffusion with Adams–Bashforth advection. Coarse means evolving a restricted input and enlarging its output. FD uses nearby grid values, an Arakawa advection stencil and implicit midpoint. Newton and BiCGStab solve its nonlinear and linear systems.
- **Median, maximum, outliers, flags.** Errors are relative velocity distances. Median denotes the middle case and maximum the largest. Outliers count cases beyond the stated multiple of the median. Flags count cases in which the separate reference check was too large. A self-distance compares two computed solutions without assuming either is exact.
- **Bank, width, prefix, frame.** The bank is an ordered list of velocity fields. Its first $R'$ columns form a prefix of width $R'$. A frame is one output time or, in the moving-frame equations, the translating coordinate system.
- **SiLU, Adam, L-BFGS, QR, POD.** SiLU is the smooth neural activation. Adam and L-BFGS are gradient-based training algorithms. QR gives orthonormal columns. Proper orthogonal decomposition (POD) selects the best linear span for the training data in squared error. Projection loss measures the part outside the span. High energy measures fine-scale content. Orthogonality error measures departure from mutually perpendicular unit columns.
- **Tests, coverage, tensor, quadrature.** Tests are Fourier modes used to measure equation errors. Minimum coverage is the least fraction of a bank column's energy visible to the tests. A tensor stores interactions between columns. Its discrepancy compares two independent integration rules. Quadrature approximates an integral with weighted samples away from the output grid. Order $q$ is the number of Gauss points on each axis.
- **Form, level, threshold, qualified, short draws.** LSPG minimizes the squared tested residual. GAL sets its projection on allowed variations to zero. Levels specify solver stopping tolerances. Qualified pairs pass the contamination threshold. Short draws have too few passing distances to fit an order.
- **Floor, change, distance, solver.** The floor estimates the error left at the finest tight time step. The three checks compare the change of median error, the median distance between trajectories and the effect of tightening the solver, each divided by the floor.
- **Order, slope, exponent, rate, CI.** These log–log slopes measure the response to a change in grid spacing, step size, width, cost variable or point count. Adjacent values use successive levels. CI is a case-bootstrap confidence interval. A descriptive fit may include unresolved numerical error.
- **Project, evolve, decode, throughput.** Projection extracts the starting coefficients. Evolution advances them. Decoding produces grid velocities and returns them to the host. Times are in milliseconds (ms). Throughput divides grid points by elapsed seconds.
- **Match, joint, cheapest, speedup.** A match meets or improves an error threshold. Joint requires both median and maximum. Solver labels list scheme, side and steps. Cheapest means the lowest measured median time among eligible configurations. Unmatched draws count resamples in which no eligible solver was found. A speedup above unity favors the model.
- **Job, rows, invalid, warnings, commit.** A job is one scheduler allocation on one graphics processor (GPU). Each row is one saved trajectory including a timed repetition where relevant. Invalid rows fail the numerical gate. Affinity warnings count processor-binding messages. The commit identifies the staged source version."""

def lab(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    s = ['### NS2D paper-scale follow-up on Tufts',
         'Worktree branch exp/2026-12-17-conv-ns2d, lane experiments/conv-ns2d, namespace /cluster/tufts/paralab/tawal01/conv-ns2d. '
         'The earlier report and log entry are archived as the pilot. The v2 fits supersede its small bank and latency-range estimates.',
         ', '.join(f"{k} {a['job']} ({a['gpu'].split(',')[0]})" for k,a in I.items())+'.',
         *headlines(F),quality(F),
         f"At side {C['ref_grid']}, spectral queries win the dense joint match at all widths. Speedups in width order are "
         f"{seq([speed(X['dense'][str(r)]['choices']['joint']) for r in C['widths']])}. No tested FD candidate met both criteria. "
         f"The extension retained {W['LSPG']['cases']} LSPG and {W['GAL']['cases']} GAL cases after a missed audit tolerance. "
         "The errors flatten at the two highest widths.",
         f"The first floor jobs {seq([a['job'] for a in F['rejected']])} failed the independent checkpoint lookup. They were excluded and rerun after a path fix. "
         f"The registered width rates are descriptive because time refinement failed. The extended fits use the same threshold. The coarsest quadrature rule generated {len(F['failed_span'])} solver failures.",
         'Checksums, controls and raw repetitions are recorded in the lane. The accepted job directories were removed after transfer. '
         'The cost exponents cover the measured throughput range only. Open questions include sensitivity to retraining and longer horizons. '
         'See DESIGN-v2.md, REPORT.md and v2/checks/fits.json for the methods, intervals and comparison limits.']
    return '\n\n'.join(s)+'\n'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    F = json.loads((HERE/'checks/fits.json').read_text())
    from plots import chart
    for path,data in [(HERE/'checks/study.png',chart(F)),(HERE.parent/'REPORT.md',report(F).encode()),
                      (HERE.parent/'LAB-LOG-ENTRY.md',lab(F).encode())]:
        if args.check:
            if path.read_bytes()!=data: raise SystemExit('STALE '+str(path))
            print('byte-identical',path.name)
        else:
            path.write_bytes(data)
            print('wrote',path.name)

if __name__=='__main__':
    main()
