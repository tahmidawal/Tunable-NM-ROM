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

def match_ms(x):
    return f'{1e3 * x:.2f}' if ok(x) else '—'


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

def percent_interval(a,i):
    return f"{pct(a['median'][i],4)} [{pct(a['median_ci'][0][i],4)}, {pct(a['median_ci'][1][i],4)}]"

def math_number(x):
    base,exponent=format(x,'.6e').split('e')
    return f"{float(base):g}"+r"\times 10^{"+str(int(exponent))+"}"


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

def sensitivity(F):
    a=F['extension']
    p=a['projection']['median']
    return (f"Post-data S1 used {a['levels'][1][0]} steps. "+width_result("LSPG",a['refined'])+
            f" Independent projections of each held-out frame had median maximum errors of {seq(p,lambda x:pct(x,5))}.")

def matching_status(F):
    count=len(F['match']['configurations'])
    v=F['inventory']['match2']
    method=(f"S1 job {v['job']} repeated the full menu with contiguous restriction and zero padding. "
            "The [copy checks](v3/checks/copy.log) gave identical coefficients for the tested square and strip shapes. "
            "Both attempts used the same bank, inputs, step counts, timing boundaries and selection rule.")
    if F['incomplete']:
        d=F['incomplete']['match']
        return (f"Original matching job {d['job']} on {d['gpu'].split(',')[0]} timed out after {d['seconds']} GPU seconds "
                f"with {d['completed']} of {count} configurations logged as complete. "
                "It produced no accepted comparison. Its [log and accounting](v3/runs/wmatch) remain in the archive. "
                +method)
    return method+" The original implementation remains primary."

def joint_summary(F,window):
    X=F['match']
    C=F['config']
    cfg=X['configurations']
    choices=[X[window][str(r)] for r in C['widths']]
    joint=[item['choices'].get('joint') for item in choices]
    if not all(a and a['winner'] for a in joint):
        return 'At least one width lacked a joint comparison.'
    names=list(dict.fromkeys(a['winner'] for a in joint))
    models=[match_ms(cfg[item['model']]['time']['median'][0]) for item in choices]
    winners=seq(names,lambda k:k+' at '+match_ms(cfg[k]['time']['median'][0])+' ms')
    return (f"Over {C['outputs'] if window=='dense' else C['outputs']//4} evolved times, the cheapest joint "
            + ('match was ' if len(names)==1 else 'matches were ') + winners+'. '
            + (f"Model times in width order were {seq(models)} ms. " if window=='dense' else '')+
            f"The ratios of classical to model time were {seq(joint,speed)}.")

def headlines(F):
    C,A,H,T,W,P,Q,I,X=setup(F)
    p=F['pilots'][-1]
    r=C['cost_width']
    joint=[X['dense'][str(i)]['choices'].get('joint') for i in C['widths']]
    good=[a['speedup'] for a in joint if a and a['speedup']]
    win=sum(v>1 for v in good)
    flat=sum(a['flat'] for a in H.values())
    passed=sum(sum(a['used']) for a in T.values())
    total=len(T)*(len(C['steps'])-1)
    return [
        f"The classical pilot first met {pct(C['target'])} median error at sampled side {p['first']}. "
        f"Below side {C['meshes'][0]}, the missing Fourier modes force at least {pct(p['bound'],4)} median error against that reference.",
        f"LSPG was faster at {win} of {len(good)} matched widths when requiring both dense-time error thresholds. "
        f"The widths are {seq(C['widths'])}. Values below unity favor the classical solver.",
        joint_summary(F,'dense'),joint_summary(F,'outputs'),
        f"Q1 spectral error falls from {sci(A['space']['median'][0])} to {sci(A['space']['median'][-1])}. "
        f"CN/AB time order is {est(A['time']['fit'])}. FD orders are {est(A['fdSpace']['fit'])} in space and {est(A['fdTime']['fit'])} in time.",
        f"Q2 gives {flat} flat fits out of {len(H)}. Q3 admits {passed} of {total} halving pairs. At width {r} the tight orders are "
        f"{est(T[f'{r}/GAL/tight'])} for GAL and {est(T[f'{r}/LSPG/tight'])} for LSPG.",
        "Q4 errors increased with width. "+width_result("GAL",W['GAL'])+' '+width_result("LSPG",W['LSPG']),
        sensitivity(F),
        f"Q5 grid-point exponents are {region(P['PS/mesh']['stages']['total'])} for full-square spectral, "
        f"{region(P['model/mesh']['stages']['total'])} for the complete model and {region(P['model/mesh']['stages']['decode'])} for decoding.",
        f"Q6 descriptive slopes against quadrature count are {seq([est(Q[str(i)]) for i in C['widths']])}."
    ]

def quality(F):
    I=F['inventory']
    checks=[a['gate'] for a in I.values()]
    mx=max(a['worst'] for a in checks)
    swap,roll=map(min,zip(*(v for a in checks for v in a['controls'].values())))
    return (f"The {len(I)+len(F['incomplete'])} v3 jobs used {F['hours']:.4f} GPU-hours including incomplete work. "
            f"Independent checks reproduced {sum(a['compared'] for a in checks):,} frame scores with maximum discrepancy {sci(mx)}. "
            f"Every swapped-case and shifted-time control failed as intended. The smallest discrepancies were {sci(swap)} and {sci(roll)}, "
            f"both above {sci(F['config']['control'])}. The largest checked difference between coefficient and Fourier self-distances was {sci(F['physical'])}.")

def report(F):
    C,A,H,T,W,P,Q,I,X=setup(F)
    lines=[]
    w=lines.append
    w('# Thin double shear layers in two-dimensional Navier–Stokes')
    w('The classical spectral solver was faster at matched accuracy at every tested width on the harder shear family. '
      'The v3 estimates are final for this bank and cohort, with the amended timing implementation and post-data checks identified below.')
    w('## Findings')
    w('\n'.join('- '+t for t in headlines(F)))
    w('![Convergence and cost on the shear family](v3/checks/study.png)')
    w('The [v1 pilot](REPORT-v1.md) and [v2 smooth-pair study](REPORT-v2.md) use different flows. '
      'Their results remain separate. See the [registration and amendments](DESIGN-v3.md), [configuration](v3/study.json) and [fitted data](v3/checks/fits.json).')
    w('## Why the problem qualifies')
    w(f"Two thin counter-flowing layers on the unit square evolve without forcing to $T={C['T']}$. "
      f"The initial velocity has components $u=\\tanh(\\sin(2\\pi Y)/(2\\pi\\delta))$ and "
      r"$v=a\sin(16\pi X)+b\sin(32\pi X)$ in translated coordinates. "
      f"The thickness parameter is {C['delta']}. The amplitudes are uniform on $[{seq(C['a'])}]$ and $[{seq(C['b'])}]$. "
      f"Viscosity is log-uniform on $[{seq(C['nu'],math_number)}]$. The streamwise period is one eighth of the square. "
      "Restricting Fourier evolution to that strip retains all nonzero harmonics of the exact flow.")
    w(r'$$e=\max_{j>0}\frac{\lVert u_j-u_j^{\rm ref}\rVert_2}{\lVert u_0^{\rm ref}\rVert_2}.$$')
    w(f"Use {C['outputs']} evolved frames and report errors relative to the initial velocity norm. "
      f"On {C['pilot_cases']} pilot cases (seed {C['pilot_seed']}), the reference side was {C['ref_grid']} with {C['reference']} steps. "
      "Only classical outcomes were available when the problem was accepted.")
    w(tab(['Pilot','Job','First passing side','Unresolved norm','Grid refinement','Time refinement','Square vs strip','Qualified'],
          [[label,p['job'],p['first'],pct(p['bound'],5),sci(p['space']),sci(p['time']),sci(p['cross']),'yes' if p['passed'] else 'no']
           for label,p in zip(['Original','P1'],F['pilots'])]))
    w(f"**Failed original control.** The first square solve sampled the profile directly at side {C['meshes'][0]}, introducing aliasing. "
      "P1 replaced only its initial field by the same spectral projection used on the strip. Both ladders are retained. "
      f"The unresolved norm measures the median maximum component outside the square of modes through {(C['meshes'][0]-1)//3} per axis. "
      "Orthogonality makes it a lower bound on error for every smaller dealiased grid. We make no claim about the exact crossing between sampled sides.")
    w('## Q1. Classical convergence')
    w(f"The frozen evaluation seed {C['seed']} gave {C['cases']} fresh cases after training. "
      f"Brackets are paired percentile 95% intervals over {C['bootstrap']} case resamples, seed {C['boot_seed']}. "
      f"We regress log medians against the log of the stated variable. Outliers exceed {C['outlier']} times the median and remain included. "
      "Lists follow the registered level order. All fits use common valid cases within a comparison.")
    a=A['space']
    w(tab(['Side','Mode cutoff','Pilot median','P1 median','Held-out median [95% CI]','Maximum','Outliers'],
          [[n,a['cutoff'][i],*[sci(p['medians'][i]) for p in F['pilots']],interval(a,i),sci(a['worst'][i]),a['outliers'][i]] for i,n in enumerate(a['levels'])]))
    w(f"The coarse comparator is the first row. Spectral error decays with retained modes and has no fixed power-law order. "
      f"Refining side {C['ref_grid']} to {C['check_grid']} changed held-out trajectories by {interval(A['spaceGap'],0)} in the median, maximum {sci(A['spaceGap']['worst'][0])}. "
      f"Doubling the step count gave {interval(A['timeGap'],0)}, maximum {sci(A['timeGap']['worst'][0])}. "
      f"The registered absolute tolerance is {sci(C['ref_limit'])}.")
    w(tab(['Fit','Grid sides or coarse steps','Median errors or distances','Outliers','Order [95% CI]'],
          [[name,seq(a['levels']),seq(a['median'],sci),seq(a['outliers']),est(a['fit'])] for name,a in
           [('Spectral time',A['time']),('FD space',A['fdSpace']),('FD time',A['fdTime'])]]))
    w(f"Time order uses successive step halvings. The spectral side is {C['output']} and the Arakawa FD side is {C['meshes'][0]}. "
      f"FD space uses {C['fd_reference']} steps and fits the finest three sides. The observed spatial rate falls short of the stencil’s formal second order on these thin layers. "
      f"The separate iterative midpoint FD solve on side {C['newton_grid']} gave {interval(A['newton'],0)} with largest Newton residual {sci(A['residual'])}.")
    w('## Bank and tested equations')
    d=F['train']
    w(f"The bank uses {C['train_count']} training trajectories (seed {C['train_seed']}) with {C['outputs']+1} frames each, "
      f"grid side {C['train_grid']} and {C['train_steps']} steps. The network seed is {C['net_seed']}. "
      "We align translations by the phases of the two fundamental harmonics. Joint inversion leaves the aligned potential even and its velocity odd. "
      "The translation is fixed in this symmetric subspace. The two free translation directions of the smooth-pair study decouple.")
    w(f"The streamfunction network takes mixed cosine features derived from the first {C['hidden']//2} training components, "
      f"then applies {C['layers']} trainable SiLU layers of width {C['hidden']} and a linear readout. "
      f"Its Fourier interpolant gives the divergence-free curl. We retain {C['band'][0]} streamwise harmonics and transverse frequencies through {C['band'][1]}. "
      f"Adam used {C['adam']} updates followed by two L-BFGS phases. The loss uses {C['components']} compressed training components, "
      f"penalizes energy above {C['tail']} and adds an orthogonality term after QR conditioning.")
    w(tab(['Stage','Projection loss','High energy','Orthogonality error','L-BFGS iterations'],
          [[a['stage'],*map(sci,a['terms']),a.get('iterations','—')] for a in d['stages']]))
    w(tab(['Width','Training POD error','Training neural error','Tests','Minimum coverage','Compressed rows','Discarded fraction','Tensor check'],
          [[r,pct(d['pod'][i],4),pct(d['learned'][i],4),m['M'],pct(m['seen'],5),m['rows'],sci(m['discard']),sci(m['gap'])]
           for i,r in enumerate(C['widths']) for m in [F['meta'][str(r)]]]))
    w(f"Training errors are relative root-sum-squares within the retained Fourier band. POD is a randomized training-only reference. "
      "A singular value decomposition orders the normalized projected snapshots. "
      f"The smallest multiple of four tests covering {pct(C['energy'])} of every bank column fixes the nominal count. "
      "The even rows vanish by symmetry. LSPG retains the linear and viscous columns and the strongest quadratic interactions in an orthogonal row basis. "
      "The discarded fraction is the relative norm of the omitted tensor weighted by training spreads. It does not bound rollout error. GAL tests the span directly. "
      "Each method advances the span coefficients by implicit midpoint. GAL uses Newton iteration. LSPG uses Levenberg–Marquardt on the compressed weak residual.")
    w('## Q2. Output resolution')
    w(f"On sides {seq(C['meshes'])}, we evaluate the same {C['mesh_steps']}-step production trajectory and the checked reference in each open Nyquist box. "
      f"The coarsest side clips some bank frequencies. The finest side interpolates the resolved reference. Flat requires the full slope interval in $[-{C['flat']},{C['flat']}]$ against $h=1/N$.")
    w(tab(['Width / method','Cases','Median relative errors','Outliers','Slope [95% CI]','Flat'],
          [[k,a['cases'],seq(a['median'],lambda x:pct(x,5)),seq(a['outliers']),est(a,5),'yes' if a['flat'] else 'no'] for k,a in ordered(H)]))
    w(f"All slopes are slightly negative, and all intervals exclude zero. They meet the registered definition of practical flatness. "
      f"The increase in error is concentrated between sides {C['meshes'][0]} and {C['meshes'][1]}, where more frequencies enter the comparison.")
    w('## Q3. Time refinement')
    w(f"Step counts are {seq(C['steps'])}. Production, tight and audit thresholds are {sci(C['prod'])}, {sci(C['tight'])} and {sci(C['tighter'])}. "
      f"Each distance compares a rollout with twice as many steps. Each resample requires the median distance to reach {C['qual']} times the larger median change on tightening at its two endpoints. "
      "Short draws have fewer than two qualifying distances and do not enter the interval.")
    w(tab(['Width / method / level','Cases','Median distances','Thresholds','Pass','Order [95% CI]','Short draws'],
          [[k,a['cases'],seq(a['median'],sci),seq(a.get('threshold',[]),sci),''.join('Y' if v else '–' for v in a['used']),est(a),pct(a['short'])] for k,a in ordered(T)]))
    w("GAL tracks second order throughout this ladder. The LSPG rate decreases with width even after tightening. "
      "These rates describe convergence toward each method’s own trajectory. Time refinement need not reduce error against the reference.")
    w('## Q4. Width floor')
    w(f"Compare {C['steps'][-1]} tight steps against {C['steps'][-2]}. The change in median error, median rollout distance and median audit change must each stay below {pct(C['floor'])} of the fine median. "
      "All-width rates are descriptive if any check fails. The rates include changing test counts.")
    w(tab(['Method','Width','Cases','Median [95% CI]','Maximum','Outliers','Change / floor','Distance / floor','Solver / floor','Pass'],
          [[m,b['r'],a['cases'],percent_interval(a,i),pct(a['worst'][i]),a['outliers'][i],pct(b['delta']),pct(b['dist']),pct(b['solver']),'yes' if b['converged'] else 'no']
           for m,a in W.items() for i,b in enumerate(a['anchors'])]))
    w(' '.join(width_result(m,a) for m,a in W.items()))
    ext=F['extension']
    a=ext['refined']
    proj=ext['projection']
    w('### Post-data sensitivity S1')
    w(f"The original LSPG distance check failed at widths {seq([b['r'] for b in W['LSPG']['anchors'] if not b['converged']])}. "
      f"We kept those estimates above and repeated the check at {ext['levels'][0][0]} and {ext['levels'][1][0]} steps. "
      "For a separate diagnostic we project each reference frame onto the trained prefix at the recovered input translation. "
      "This gives the smallest possible error at that alignment and width if coefficients were known at every frame.")
    w(tab(['Width','Best projection [95% CI]','Tight LSPG [95% CI]','Maximum LSPG','Outliers','Change / floor','Distance / floor','Solver / floor','Pass'],
          [[b['r'],percent_interval(proj,i),percent_interval(a,i),pct(a['worst'][i]),a['outliers'][i],pct(b['delta']),pct(b['dist']),pct(b['solver']),'yes' if b['converged'] else 'no']
           for i,b in enumerate(a['anchors'])]))
    w(sensitivity(F))
    w(f"Even the best aligned projection at the largest width misses the {pct(C['target'])} target. "
      "The nested spans cannot lose approximation capacity as columns are added. The larger rollout errors arise during evolution in these tested spaces. "
      "This comparison does not isolate the effects of the test set, compression and dynamics. The training run and bank stayed fixed.")
    w('### Total error as the step count increases')
    w(tab(['Width / form / level','Median error','Maximum','Outliers'],
          [[k,seq(a['total']['median'],lambda x:pct(x,4)),seq(a['total']['worst'],pct),seq(a['total']['outliers'])] for k,a in ordered(T)]))
    w('## Q5. When does grid size drive query cost?')
    cost = I['scale']
    w(f"Job {cost['job']} used one {cost['gpu'].split(',')[0]} and {C['cost_cases']} cases. "
      f"Each candidate had {C['reps']} timed repetitions per case. A block used at least {C['burn']} seconds of GPU burn-in after compilation. "
      f"Block order used seed {C['timing_seed']}. We take medians over repetitions, then cases. "
      f"The full spectral solver uses {C['cost_fixed']} steps. LSPG uses width {C['cost_width']} at {C['mesh_steps']} production steps. "
      "Host-to-host timing includes input transfer and transfer of six physical frames. Stage medians need not add up to the total median. "
      f"Here the input is sampled at each grid size. At side {C['scale'][0]} some input frequencies alias because the bank exceeds its Nyquist limit. "
      "The output-resolution study instead keeps the input and trajectory fixed.")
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
      f"{max(st['evolve']['median'])*1000:.2f} ms. "
      f"At side {p['grid'][-1]}, decoding accounts for about {pct(st['decode']['median'][-1]/st['total']['median'][-1])} "
      "of the median query time.")
    w(f"The separate step ladder holds the grid side at {C['cost_grid']}. "
      "Each fit uses the full registered step ladder. The step counts differ across methods.")
    w(tab(['Path','Steps','Median ms','Outliers','Exponent in steps [95% CI]'],
          [[kind+' '+k,seq(a['grid']),seq(t['median'],ms),seq(t['outliers']),est(t)] for kind in ['PS','model']
           for a in [P[kind+'/steps']] for k,t in a['stages'].items()]))
    w('### Which classical query matches the model most cheaply?')
    w(matching_status(F))
    cost = I[F['primary']]
    w(f"The matching estimates below use job {cost['job']} on one {cost['gpu'].split(',')[0]}. "
      f"Every query reads the same side-{C['output']} velocity field and returns {C['outputs']+1} full square frames. "
      f"All {C['cases']} cases have {C['match_reps']} timed calls per candidate. We include velocity conversion, restriction, interpolation, replication and host transfers. "
      "Each timed output also provided its error. The dense and sparse windows differ only in the frames scored.")
    w(f"Classical steps {seq(C['match_steps'])} are crossed with square PS sides {seq(C['match_square'])}, "
      f"strip PS sides {seq(C['match_grids'])} and strip FD sides {seq(C['match_fd'])}. "
      f"Each LSPG model uses {C['mesh_steps']} production steps. "
      "Discard an entire candidate if any solve fails or a score is nonfinite or exceeds unity. "
      "Select the lowest median time meeting the model median, maximum, or both. Recompute those thresholds and reselect in each case resample with stability fixed. "
      "Intervals condition on a match. They capture case sampling with the measured timings fixed. "
      "They do not quantify clock variation across jobs, retiming, or different training seeds.")
    for panel in ['match']+(['alternate'] if 'alternate' in F else []):
      X=F[panel]
      configs=X['configurations']
      w(f"Across all model and classical repetitions in job {I[F['primary'] if panel=='match' else 'match2']['job']}, "
        f"the largest within-case, within-configuration change of any frame score was {sci(max(d['rep_gap'] for d in configs.values() if d['rep_gap'] is not None))}.")
      for win,stride in [('dense',1),('outputs',4)]:
        label='S1' if panel=='alternate' or F['primary']=='match2' else 'Original'
        w(f"#### {label} maximum over {C['outputs']//stride} evolved times")
        eligible=[k for k,a in configs.items() if not k.startswith('model') and a[win]['stable']]
        classical=[k for k in configs if not k.startswith('model')]
        w(f"Stable classical candidates numbered {len(eligible)} of {len(classical)}.")
        excluded=[k for k in classical if k not in eligible]
        if excluded:
            w(tab(['Excluded','Median','Maximum','Above unity','Outliers','Failed cases'],
                  [[k,pct(b['median'],5),pct(b['worst'],5),b['above_one'],b['outliers'],a['failures']]
                   for k in excluded for a in [configs[k]] for b in [a[win]]]))
        models,answers=[],[]
        for r in C['widths']:
            pair=X[win][str(r)]
            model=configs[pair['model']]
            a=model[win]
            models.append([r,pct(a['median'],4),pct(a['worst'],4),a['outliers'],match_ms(model['time']['median'][0]),
                           *[match_ms(model['stages'][s]['median'][0]) for s in ('project','evolve','decode')],model['failures']])
            for metric in ['median','worst','joint']:
                res=pair['choices'].get(metric)
                if not res:
                    answers.append([r,metric,'invalid model']+['—']*8)
                    continue
                name=res['winner']
                other=configs.get(name)
                answers.append([r,metric,name or 'none',pct(other[win]['median'],4) if other else '—',
                       pct(other[win]['worst'],4) if other else '—',match_ms(other['time']['median'][0]) if other else '—',
                       speed(res),res['unmatched'],*[res['by_family'][k]['winner'] or 'none' for k in ('strip','PS','FD')]])
        w(tab(['Width','Median','Maximum','Outliers','Model ms','Project ms','Evolve ms','Decode ms','Failed cases'],models))
        if win=='dense':
            first=configs[X[win][str(C['widths'][0])]['model']]
            decode=first['stages']['decode']['median'][0]
            w(f"At width {C['widths'][0]}, decoding and returning the physical frames alone took {match_ms(decode)} ms, "
              f"about {pct(decode/first['time']['median'][0])} of total query time.")
        w(tab(['Width','Match','Winner','Median','Maximum','ms','Speedup [95% CI]','Unmatched draws','Best strip','Best square PS','Best FD'],answers))
        square=[X[win][str(r)]['choices']['joint']['by_family']['PS'] for r in C['widths']]
        bestfd=min((k for k in eligible if k.startswith('FD/')),key=lambda k:configs[k][win]['median'])
        w(f"Restricting the comparison to full-square spectral solves gives joint speedups of {seq(square,speed)}. "
          "The strip comparator exploits the same periodicity as the model. Both still return the whole square. "
          f"The lowest FD median was {pct(configs[bestfd][win]['median'],4)} at {bestfd}.")
    w('The [fitted archive](v3/checks/fits.json) includes per-family matches, winning frequencies and intervals. '
      'The [independent selection check](v3/check_matches.py) repeats the search from the saved calls and verifies the winners on the cohort, their bootstrap counts and speedup intervals. '
      'Speedups are conditional on the measured menu, one model training and one output resolution. Fixed-step scaling cannot establish speedups at matched accuracy.')
    w('## Q6. Off-mesh quadrature')
    q=F['quadrature']
    w(f"Shifted product rules on one strip use $m=q^2/16$ samples. The largest rule integrates every retained triple product exactly. "
      f"At {C['quad_steps']} tight LSPG steps we compare counts {seq([x*x//16 for x in q[:-1]])} against {q[-1]**2//16}. "
      f"An asterisk marks a distance at or below the larger of {sci(F['noise_floor'])} and {C['qual']} times the solver change. "
      f"Flagged distances numbered {sum(sum(a['small']) for a in Q.values())}. "
      "The descriptive fits use every non-finest level. Their slopes need not generalize to other rules.")
    w(tab(['Width','Cases','Median distances to finest','Outliers','Slope [95% CI]'],
          [[r,a['cases'],seq([sci(x)+('*' if flag else '') for x,flag in zip(a['median'],a.get('small',[]))]),seq(a['outliers']),est(a)] for r,a in ordered(Q)]))
    w('## Verification and limitations')
    w(quality(F))
    w(f"The [reservation ledger](v3/checks/allocated-v3) totals {F['reserved']:g} GPU-hours under the {C['gpu_hours']} GPU-hour cap. "
      "Actual usage sums scheduler elapsed seconds for all single-GPU jobs. Each job directory was removed after checksum verification.")
    w('A second process reconstructed the velocity from spectral coefficients and the network from its stored weights. '
      'Timing checks compare returned physical fields to an independent energy sum over the streamwise mean across periods and deviations from it. '
      'Each model check includes the input shift and reference energy outside the model band. '
      'Every job logged `jax_backend=gpu`, double precision and highest matrix multiplication precision on Tufts. The [archives](v3/runs) include transfer and source hashes. '
      'A local smoke attempt ran out of free GPU memory during CUDA initialization. A fresh isolated run passed. No CPU fallback was accepted.')
    w(tab(['Task','Job','GPU','GPU seconds','Trajectories','Invalid','Affinity warnings','Commit'],
          [[k,v['job'],v['gpu'].split(',')[0],v['seconds'],v['rows'],v['invalid'],v['affinity'],v['commit'][:12]] for k,v in I.items()]))
    w("Affinity warnings indicate that the runtime could not pin a host thread to a requested processor. "
      "They may affect host timing variability. Each speed comparison is within one allocation. "
      "The first pilot passed the reconstruction audit but failed the scientific equivalence control.")
    if F['failed']:
        w('The following reduced trajectories failed the tolerance gate. Each comparison excludes the affected cases across all its levels.')
        w(tab(['Trajectory','Failed steps'],list(F['failed'].items())))
    w('A longer horizon, disturbances that break the strip symmetry, retraining variation and accuracy matching on other output grids remain open. '
      'The result concerns the specified flow and menu. It does not establish the relative speed of all reduced or classical solvers.')
    w(glossary())
    return '\n\n'.join(lines)+'\n'
def glossary():
    return r"""## Glossary

- **Case, side, cutoff, step.** A case fixes the layer positions, perturbations and viscosity. Held-out cases are unseen in training. A square grid of side $N$ contains $N^2$ points. The cutoff is the largest retained integer frequency per coordinate. Steps divide the same time horizon into equal intervals.
- **Spectral or PS, CN/AB, coarse, FD.** PS evolves Fourier coefficients and removes frequencies that would fold back into retained modes. CN/AB pairs Crank–Nicolson diffusion with Adams–Bashforth advection. Coarse means evolving a restricted input and enlarging its output. FD uses nearby grid values and an Arakawa advection stencil, with CN/AB or a separate implicit midpoint comparator. Newton and BiCGStab solve its nonlinear and linear systems.
- **Pilot, P1, S1.** The pilot checks the problem using only classical solvers. P1 corrects the initial field in its square-versus-strip control. S1 checks smaller model time steps and changes how the classical solvers copy Fourier coefficients in the timing study. The unresolved norm measures velocity missing from the retained frequencies. Refinement columns show the largest change when increasing resolution or step count.
- **Median, maximum, outliers, exclusions.** Errors are relative velocity distances. The median is the middle of the ordered sample and the maximum is its largest value. Outliers exceed the stated multiple of the median. Above unity counts relative errors greater than one. Failed cases have at least one unsuccessful solve. A self-distance compares two computed solutions without assuming either is exact.
- **Bank, width, prefix, frame.** The bank is an ordered list of velocity fields. Its first $R'$ columns form a prefix of width $R'$. A frame is one output time or, in the moving-frame equations, the translating coordinate system.
- **SiLU, Adam, L-BFGS, QR, POD.** SiLU is the smooth neural activation. Adam and L-BFGS are gradient-based training algorithms. QR gives orthonormal columns. Proper orthogonal decomposition (POD) selects the best linear span for the training data in squared error. Projection loss measures the part outside the span. High energy measures fine-scale content. Orthogonality error measures departure from mutually perpendicular unit columns.
- **Tests, coverage, tensor, quadrature.** Tests are Fourier modes used to measure equation errors. Minimum coverage is the least fraction of a bank column's energy visible to the tests. A tensor stores interactions between columns. Its discrepancy compares two independent integration rules. Quadrature approximates an integral with weighted samples away from the output grid. The strip rule uses $q$ transverse and $q/16$ streamwise samples.
- **Form, level, threshold, qualified, short draws.** Least-squares Petrov–Galerkin (LSPG) minimizes the squared tested residual. Galerkin (GAL) sets its projection on allowed variations to zero. Levels specify solver stopping tolerances. A Y marks a time pair that passes the contamination threshold. Short draws have too few passing distances to fit an order.
- **Floor, change, distance, solver.** The floor estimates the error left at the finest tight time step. The three checks compare the change of median error, the median distance between trajectories and the effect of tightening the solver, each divided by the floor.
- **Order, slope, exponent, rate, CI.** These log–log slopes measure the response to a change in grid spacing, step size, width, cost variable or point count. Adjacent values use successive levels. CI is a case-bootstrap confidence interval. A descriptive fit may include unresolved numerical error.
- **Project, evolve, decode, throughput.** Projection extracts the starting coefficients. Evolution advances them. Decoding produces grid velocities and returns them to the host. Times are in milliseconds (ms). Throughput divides grid points by elapsed seconds.
- **Match, joint, cheapest, speedup.** A match meets or improves an error threshold. Joint requires both median and maximum. Solver labels list scheme, side and steps. Strip uses the smallest repeating domain. PS without the strip label uses the whole square. Cheapest means the lowest measured median time among eligible configurations. Unmatched draws count resamples in which no eligible solver was found. A speedup above unity favors the model.
- **Job, rows, invalid, warnings, commit.** A job is one scheduler allocation on one graphics processor (GPU). Each trajectory includes a timed repetition where relevant. Invalid trajectories fail the numerical gate. Compressed rows count residual coordinates after projection. Warnings count host thread placement failures. The commit identifies the staged source version."""

def lab(F):
    C,A,H,T,W,P,Q,I,X=setup(F)
    lines=['### NS2D v3 — thin double shear layers on Tufts',
           'Lane experiments/conv-ns2d on exp/2026-12-17-conv-ns2d, cluster namespace /cluster/tufts/paralab/tawal01/conv-ns2d. '
           'The earlier smooth flows remain archived. The harder family and complete menu were frozen before opening the held-out cases.',
           ', '.join(f"{k} {a['job']} ({a['gpu'].split(',')[0]})" for k,a in I.items())+'.',
           *headlines(F),matching_status(F),quality(F),
           f"The original strip control compared different inputs and failed at {sci(F['pilots'][0]['cross'])}. P1 used identical projected inputs and passed at {sci(F['pilots'][1]['cross'])}. "
           f"Invalid reduced study trajectories numbered {len(F['failed'])}. The report keeps both pilot versions.",
           'Open questions include symmetry-breaking perturbations, longer integrations, retraining and other output sizes. See DESIGN-v3.md, REPORT.md and v3/checks/fits.json.']
    return '\n\n'.join(lines)+'\n'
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
