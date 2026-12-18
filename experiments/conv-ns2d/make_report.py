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
    return (F[k] for k in ('config','q1','q2','q3','q4','q5','q6','inventory','rejected'))


def headlines(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    flat = sum(v['flat'] for k,v in H.items() if k!='gap')
    width = C['cost_width']
    pairs = sum(sum(v['used']) for v in T.values())
    total = sum(len(v['used']) for v in T.values())
    a,b = A['space']['median'][0],A['space']['median'][-1]
    lines = [
        f"Spectral spatial error falls from {sci(a)} to {sci(b)}. The registered CN/AB time order is {est(A['time']['fit'])} "
        f"with measurable sensitivity to the finite reference. "
        f"The post-data self-convergence check gives {est(F['q1_sensitivity']['time'])}. "
        f"Finite differences give {est(A['fdSpace']['fit'])} in space and {est(A['fdTime']['fit'])} in time.",
        f"Output-mesh error meets the flatness criterion for {flat} of {len(H)-1} settings. "
        f"At width {width} the LSPG slope is {est(H[f'{width}/LSPG'],5)}.",
        f"{pairs} of {total} halving pairs passed the solver check. At width {width}, tight midpoint time orders are " +
        ' and '.join(f"{m} {est(T[f'{width}/{m}/tight'])}" for m in ['GAL','LSPG'])+'.',
        f"At widths {seq(C['widths'])}, the tight Galerkin medians are {seq(W['GAL']['median'],pct)}. "
        f"The all-width rate is {est(W['GAL'])}" +
        ('.' if W['GAL']['anchors'] and all(x['converged'] for x in W['GAL']['anchors']) else ' (descriptive, convergence unconfirmed).') +
        (f" The median reaches its minimum at width {C['widths'][W['GAL']['median'].index(min(W['GAL']['median']))]}."
         if W['GAL']['median'] and W['GAL']['median'][-1]>min(W['GAL']['median']) else ''),
        f"Cost exponents against grid points are {est(P['PS/mesh']['stages']['total'])} for the spectral query, "
        f"{est(P['model/mesh']['stages']['total'])} for the model query, "
        f"{est(P['model/mesh']['stages']['evolve'])} for evolution and {est(P['model/mesh']['stages']['decode'])} for decoding. "
        f"Against step count the complete-query exponents are {est(P['PS/steps']['stages']['total'])} for the spectral solver "
        f"and {est(P['model/steps']['stages']['total'])} for the model.",
        f"The descriptive quadrature slopes at widths {seq(C['widths'])} are " +
        ', '.join(est(Q[str(r)]) for r in C['widths'])+'. The final change in quadrature order strongly affects these slopes.'
    ]
    return lines


def failure(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    rule = C['quadrature'][-1]
    return (f"Job {X['job']} stopped before any evaluation trajectory. The {rule} × {rule} Gauss tensor at width {X['width']} "
            f"differed from periodic integration by {sci(X['gap'])} relative to its norm. "
            f"Amendment A1 added {F['quadrature'][-1]} nodes per axis as the new finest rule, keeping the gate and base rule fixed. "
            f"The earlier assumption that order {rule} was a verified reference is withdrawn. No scores from the failed job enter a fit.")


def quality(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    checks = [s['gate'] for s in I.values()]
    swaps,times = zip(*(v for g in checks for v in g['controls'].values()))
    return (f"Independent scoring reproduced {sum(z['compared'] for z in checks):,} frame errors. "
            f"The largest absolute difference was {sci(max(z['worst'] for z in checks))}. "
            f"The smallest breaks under case swaps and time shifts were {sci(min(swaps))} and {sci(min(times))}. "
            f"Of {sum(z['rows'] for z in I.values()):,} records, {sum(z['invalid'] for z in I.values())} failed solver validity. "
            f"All attempts consumed {F['hours']:.4f} GPU-hours including the failure.")


def scope(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    return (f"These intervals describe case variation for this trained bank, vortex family and horizon. "
            f"Training-seed variation, longer horizons and accuracy-matched speedups remain open. "
            f"The cost panel fixes different step counts for spectral and reduced queries. "
            f"Quadrature slopes summarize the sampled rules and can include integration or solver floors.")


def report(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    lines = []
    w = lines.append
    w('# Convergence and query cost for two-dimensional incompressible Navier–Stokes')
    w('The accepted Tufts jobs give final estimates for the registered vortex family and the labelled amendments. '
      'The original finest quadrature comparison remains provisional because its tensor check failed.')
    w('## Findings')
    w('\n'.join(f'- {v}' for v in headlines(F)))
    w('![Measured convergence and query times with paired case intervals](checks/ladders.png)')
    w('## Experiment and intervals')
    w(f"Two smooth co-rotating vortices evolve on a periodic unit square through $T={C['T']}$. "
      f"The viscosity is log-uniform on $[{seq(C['nu'])}]$. The bank uses {C['train_count']} training cases and "
      f"the study uses {C['cases']} separate evaluation cases. Training, network and evaluation seeds are "
      f"{C['train_seed']}, {C['net_seed']} and {C['seed']}. "
      f"Each score is the largest velocity error over {C['outputs']} evolved outputs, divided by the initial reference norm.")
    w(r'$$ e=\max_{j>0}\frac{\lVert u(t_j)-u_{\rm ref}(t_j)\rVert_2}{\lVert u_{\rm ref}(0)\rVert_2}. $$')
    w(f"Brackets give paired 95% percentile intervals from {C['bootstrap']} case resamples, seed {C['boot_seed']}. "
      f"Slopes use log medians against the log of the stated variable. Outliers exceed {C['outlier']} times their cell median and remain included. "
      "Each fit uses cases valid across its full comparison. Lists follow the stated order of levels. "
      "The [design](DESIGN.md) and [numerical settings](study.json) identify all registered rules.")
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
    w(f"Reference flags by level (A2) count cases where refinement exceeds the smaller of {sci(C['ref_limit'])} "
      f"and {pct(C['floor'])} of the observed error. Spectral time has {seq(A['time']['flags'])} "
      f"and FD space has {seq(A['fdSpace']['flags'])}. The FD time comparison has no separate finer reference check.")
    sensitive = [n for n,v in zip(A['time']['levels'],A['time']['sensitive']) if v]
    w(f"**Post-data sensitivity, A1.** At step counts {seq(sensitive)} the reference time difference exceeds "
      f"{pct(C['floor'])} of the median CN/AB error. A finite comparison step can steepen the apparent order. "
      "For a separate check, the following fits compare adjacent trajectories directly, using their coarser time step.")
    w(tab(['Solver','Median self-distances','Adjacent orders','Time order [95% CI]'],
          [[name,seq(a['median'],sci),seq(a['pair'],f),est(a)] for name,a in
           [('CN/AB',F['q1_sensitivity']['time']),('FD midpoint',F['q1_sensitivity']['fdTime'])]]))
    w('## Q2. Does a finer output grid improve the model?')
    w(f"The network takes periodic Fourier features through frequency {C['feature_band']}, with SiLU hidden widths "
      f"{seq(C['hidden'])}. A scalar potential produces divergence-free velocity. The training projection loss on the "
      f"retained band went from {sci(F['train'][0])} to {sci(F['train'][1])}. "
      f"The ordered bank retains frequencies through {C['band']} per axis. Each prefix uses the first multiple of four "
      f"with at least four tests per coefficient and at least {pct(C['energy'])} coverage of each column. "
      f"The moving-frame solve uses all selected rows and a stored tensor assembled at {C['rule']**2} off-mesh points.")
    w(tab(['Width','Tests','Minimum coverage','Finest tensor discrepancy'],
          [[r,F['meta'][str(r)]['M'],pct(F['meta'][str(r)]['min_seen'],5),sci(F['meta'][str(r)]['tensor_gap'])] for r in C['widths']]))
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
      "while the space of candidate velocity fields stays fixed. The tiny fitted slopes should be read as flat within this family.")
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
    w('Galerkin shows second-order decay at every width. LSPG is close to first order even at tight tolerance. '
      'Adjacent orders are medians of case orders. An asterisk identifies a comparison with an unqualified distance. '
      'A two-distance fit gives a two-point slope. All endpoint contamination medians and eligible case IDs are in `checks/fits.json`.')
    w('## Q4. What error remains at each width?')
    w(f"At {C['steps'][-1]} tight steps, compare with {C['steps'][-2]} steps. The change in median error, trajectory distance and "
      f"tight-to-audit contamination must each be below {pct(C['floor'])} of the fine median. The width rate includes changing test counts. "
      "Galerkin is the primary comparison.")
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
    w(f"The improvement is concentrated in the first doubling. The median rises slightly from width {C['widths'][-2]} "
      f"to {C['widths'][-1]} for both forms. The all-width fit therefore gives little guidance about further widening.")
    w('### Total error as the step count increases')
    w(tab(['Width / form / level','Median error','Maximum','Outliers'],
          [[k,seq(a['total']['median'],lambda x:pct(x,4)),seq(a['total']['worst'],pct),seq(a['total']['outliers'])] for k,a in ordered(T)]))
    w('## Q5. Where does query time go?')
    cost = I['span']
    w(f"All timing measurements came from job {cost['job']} on {cost['gpu'].split(',')[0]}. "
      f"The first {C['cost_cases']} cases have {C['reps']} repetitions each, randomized with seed {C['timing_seed']}. "
      f"Each call follows at least {C['burn']} seconds of GPU warmup. Report the median of per-case medians. "
      "Totals measure one host-to-host call with initial projection, evolution, returned fields and transfers. "
      "Stages synchronize inside that call. Decode includes the return transfer. Offline assembly, compilation and scoring are excluded. "
      "The same calls supply the errors. Timing intervals quantify case variation within this job.")
    if cost['affinity']:
        w(f"**Timing caveat.** The job emitted {cost['affinity']} CPU-affinity warnings. Host scheduling can affect these measurements.")
    w(f"The mesh comparison uses {C['cost_fixed']} steps for both Fourier paths and {C['mesh_steps']} steps for production "
      f"LSPG at width {C['cost_width']}. The coarse path includes restriction and prolongation. The step comparison uses grid side {C['cost_grid']}. "
      "The mesh fit is against grid points $n=N^2$. The step fit is against the number of steps. "
      "The spectral solver and decoding both grow fastest on the last refinement. The exponents summarize warm GPU latency over these meshes only.")
    rows,acc = [],[]
    for key,a in P.items():
        sizes = seq([n if key.endswith('mesh') else s for n,s in a['grid']])
        for stage,v in a['stages'].items():
            rows.append([key,stage,v['cases'],sizes,seq(v['median'],ms),seq(v['outliers']),seq(v['pair'],f),est(v)])
        if a['ids']:
            acc.append([key,seq(a['scores']['median'],pct),seq(a['scores']['worst'],pct),sci(a['max_repetition_gap'])])
    w(tab(['Method / axis','Stage','Cases','Grid side or steps','Milliseconds','Outliers','Adjacent exponents','Exponent [95% CI]'],rows))
    w(tab(['Timed method / axis','Median error','Maximum error','Maximum repetition spread'],acc))
    w('## Q6. How does off-mesh quadrature affect the trajectory?')
    qs = F['quadrature']
    w(f"Tight LSPG takes {C['quad_steps']} steps. Each product rule has $m$ equal to the square of its order. "
      f"The order sequence is {seq(qs)}. The original comparison uses {qs[-2]**2} points. "
      f"A1 uses {qs[-1]**2} points for the reference. Both fits are descriptive. Gauss integration of trigonometric products "
      "can give rapidly changing adjacent slopes. These fits do not imply an asymptotic power law.")
    rows = []
    for r in C['widths']:
        a = Q[str(r)]
        for key,v in [('Original, provisional due to tensor failure',a['original']),('A1',a)]:
            rows.append([r,key,v['cases'],seq(v['median'],sci),seq(v['outliers']),seq(v['pair'],f),est(v)])
    w(tab(['Width','Comparison','Cases','Median distances to finest','Outliers','Adjacent slopes','Slope in $m$ [95% CI]'],rows))
    w(tab(['Width','Consecutive median distances','Maximum distances to A1 finest','Base contamination','Small distances at orders'],
          [[r,seq(a['consecutive']['median'],sci),seq(a['worst'],sci),sci(a.get('noise')),
            seq([q for q,v in zip(qs,a.get('small',[])) if v])] for r,a in ordered(Q)]))
    v = Q[str(C['cost_width'])]
    w(f"At width {C['cost_width']}, the median distance to the finest solution was "
      f"{sci(v['median'][qs.index(C['rule'])])} at the deployed {C['rule']**2} points and "
      f"{sci(v['median'][-1])} at {qs[-2]**2} points. "
      f"The last adjacent slope was {f(v['pair'][-1])}, which helps explain the steep all-level fit.")
    w(f"Small marks a distance at or below the larger of {sci(F['noise_floor'])} and {C['qual']} times the median tight-to-audit gap "
      "for the base rule. This is a diagnostic. The quadrature panel did not re-solve every order at the audit tolerance. "
      "The last comparison at the two narrower widths is close enough to this scale to warrant caution.")
    w('## Verification, failed attempt and limitations')
    w(failure(F))
    w(quality(F))
    w(f"Direct physical reconstruction of {F['physical']['count']} trajectory distances agreed with the modal calculation "
      f"within {sci(F['physical']['worst'])} in absolute terms (A2).")
    rows = []
    for a in [I['classical'],X,I['span']]:
        gate = a.get('gate',{})
        rows.append([a['attempt'],a['job'],a['commit'][:10],a['gpu'].split(',')[0],a['seconds'],
                     gate.get('status','rejected'),gate.get('compared','—'),sci(gate.get('worst')),a.get('invalid','—'),a['affinity']])
    w(tab(['Attempt','Job','Commit','GPU','GPU-seconds','Decision','Frames','Largest difference','Invalid records','Affinity warnings'],rows))
    rows = [[v['attempt'],tag,sci(diff[0]),sci(diff[1])] for v in I.values() for tag,diff in v['gate']['controls'].items()]
    w(tab(['Attempt group','Control trajectory','Case swap','Time shift'],rows))
    w(f"All controls must break agreement by more than {sci(C['control'])}. The frame gate allows {sci(C['gate_atol'])} plus "
      f"{sci(C['gate_rtol'])} times the error. The independent analytic network reconstruction differs by at most "
      f"{sci(I['span']['gate']['bank_gap'])} in modal entries. The largest cross-job difference in reference refinement scores is "
      f"{sci(F['repeat'])}. Local Taylor–Green checks had maximum discrepancy "
      f"{sci(max(e for name,e in F['smoke']['checks'].items() if 'Taylor Green' in name))}.")
    w('The accepted jobs passed GPU preflight, double precision, highest matmul precision, code and output checksums, '
      'Slurm accounting and cleanup. The JSON source is [checks/fits.json](checks/fits.json). '
      'Individual coefficients, diagnostics and repetitions are under `runs/`. The [large-file manifest](LARGE_FILES.sha256) identifies the local Fourier archives.')
    w(scope(F))
    w('## Glossary')
    terms = [
        ('Case, reference, output','One parameter draw, its high-resolution solution and a saved velocity field at one sampling time.'),
        ('Grid side, mode cutoff, coarse','Nodes along one axis, largest retained integer frequency along it, and a solver running on a smaller grid then returning the requested size.'),
        ('PS, CN/AB','Fourier pseudo-spectral solver with high modes removed to prevent aliasing, Crank–Nicolson diffusion and two-step Adams–Bashforth advection.'),
        ('FD, Newton–BiCGStab','Finite differences in space with an iterative nonlinear solve and a stabilized bi-conjugate gradient linear solver.'),
        ('Bank, SiLU, width','A learned set of spatial velocity functions, the smooth activation in its coordinate network, and the count of leading functions used.'),
        ('Coverage, tests, tensor','Fraction of squared bank energy measured, Fourier functions used to measure it, and coefficients of tested quadratic advection. Tensor discrepancy is relative to exact periodic integration.'),
        ('GAL, LSPG, frame','Galerkin sets residual components along the trial and shift directions to zero. Least-squares Petrov–Galerkin minimizes squared tested residuals. The frame follows the translating field.'),
        ('Production, tight, audit','Progressively stricter stopping tolerances. The level called prod in tables is production.'),
        ('Median, maximum, CI','Middle and largest case values. A confidence interval gives the middle 95% of bootstrap estimates obtained by resampling cases together across levels.'),
        ('Order, rate, exponent','Slope on logarithmic axes. Adjacent uses neighboring levels only. A positive order indicates decay with smaller spacing or step. A negative width or quadrature rate indicates decay with increasing count.'),
        ('Contamination, qualified, short','Distance after tightening the solver, a distance clearing both endpoint thresholds (Y), and the share of resamples with too few qualifying distances. A dash means missing or unqualified.'),
        ('Floor, change, distance, solver','Fine-step error, change in median from the preceding step size, distance between those two solutions, and distance to a stricter solve. Ratios divide by the floor.'),
        ('Quadrature, order, finest','Numerical integration using weighted samples outside the output grid. Order counts nodes per axis. Finest denotes the largest comparison rule.'),
        ('Project, evolve, decode','Map input to coefficients, advance those coefficients and shifts, then reconstruct the output velocity fields. Repetition spread is the largest within-case error range.'),
        ('Attempt, invalid, control','A job directory, a record missing solver convergence, and a deliberate mismatch that scoring must detect. Frame counts include initial states. Affinity warnings concern binding a process to a CPU.'),
        ('Registered, A1, A2, provisional','Fixed before production, added by the quadrature amendment, added by the verification amendment, or subject to an unresolved verification issue.')]
    w('\n'.join(f'- **{t}** — {v}' for t,v in terms))
    return '\n\n'.join(lines)+'\n'


def lab(F):
    C,A,H,T,W,P,Q,I,X = setup(F)
    jobs = ', '.join(f"{j['attempt']} {j['job']} ({j['seconds']} s)" for j in (I['classical'],X,I['span']))
    return '\n\n'.join(['## 2026-12-17','### conv-ns2d — convergence and cost of the moving-coordinate span',
        f"Branch `exp/2026-12-17-conv-ns2d`, Tufts `/cluster/tufts/paralab/tawal01/conv-ns2d/`. Jobs were {jobs}. "
        "The accepted jobs used GPU JAX, float64 and highest matmul precision. Checksums verified and job directories removed. "
        "See `experiments/conv-ns2d/DESIGN.md` and `experiments/conv-ns2d/REPORT.md`.",
        f"Brackets give 95% case-bootstrap intervals on {C['cases']} evaluation cases ({C['cost_cases']} timed).",
        '\n'.join('- '+t for t in headlines(F)),failure(F),quality(F),scope(F)])+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    F = json.loads((HERE/'checks/fits.json').read_text())
    from plots import chart
    figure = HERE/'checks/ladders.png'
    pixels = chart(F)
    if args.check:
        if figure.read_bytes()!=pixels:
            raise SystemExit('STALE '+str(figure))
    else:
        figure.write_bytes(pixels)
    for name,fn in [('REPORT-v1.md',report),('LAB-LOG-ENTRY-v1.md',lab)]:
        path = HERE/name
        text = fn(F).encode()
        if args.check:
            if path.read_bytes()!=text:
                raise SystemExit('STALE '+name)
            print('byte-identical',name)
        else:
            path.write_bytes(text)
            print('wrote',name)


if __name__=='__main__':
    main()
