"""R1–R2. Write answers and full development and timing records from checked results."""
from pathlib import Path
import numpy as np
from report import emit, table, pct, read
from stats_three import MODES,ARMS

L=dict(zip(MODES,('Final state','Charge + energy','Dense distribution')))
def num(x): return f'{x:,}'
def sec(x):return f'{x:.4g}'
def seq(xs):return ' → '.join(map(str,xs))
def ratio(r):
    if not r:return '—'
    lo,hi=r['ci']
    return f"{r['ratio']:.3f}× [{lo:.3f}, {hi:.3f}]"+(f" ({r['omitted']} omitted)" if r['omitted'] else '')
def short(r):
    return f"{r['ratio']:.3f}×" if r else '—'


def joint(lines,log,proofs,runs,frozen):
    levels=[]
    scores=[]
    grow=[]
    trials=[]
    evidence=['# Development and timing records for the three architectures','',
              'Final results on the unchanged wider test. The main report defines the three services, estimators and reference checks.','',
              '## Global phase-space functions','',
              'Projection permits an exact best coefficient vector for each reference snapshot. The rollout solves the reduced equations. Each error is the worst over development cases and applicable outputs. The common error is the larger of the charge and electric energy errors.']
    picks=read('three_config.json')['diagnostic']
    for d,meta in frozen.items():
        p=int(d)
        tag=meta['tag']
        raw=runs[tag]
        s=proofs[tag]['summary']
        basis=s['floors']
        f=s['choices'].get('Factor')
        label='Factor_'+picks[d]
        extra=' × '.join(picks[d].split('_'))
        levels.append([2*p,tag,len(raw['train'][0]),pct(s['span']),extra,pct(basis[label]),' × '.join(f.split('_')[1:]),num(np.prod(list(map(int,f.split('_')[1:])))),pct(basis[f]),pct(s['roll'][f+'_64']['worst'])])
        cohort=sorted({int(k.split('_')[1]) for k in basis if k.startswith('Global')})
        for n in cohort:
            z=f'Global_{n}'
            models=sorted([k for k in basis if k.startswith(z+'_')],key=lambda k:int(k.split('_')[2]))
            passed=[k for k in models if basis[k]<=.01]
            reach=s['choices'].get(z)
            last=models[-1]
            score=s['roll'][last+'_64']
            grow.append([2*p,n,num(4*n),num(int(last.split('_')[-1])),pct(basis[last]),pct(score['dense']),pct(score['common']),
                         passed[0].split('_')[-1] if passed else '—',reach.split('_')[-1] if reach else '—',sec(s['timing'][z])])
            for key in models:
                m=s['roll'][key+'_64']
                trials.append([2*p,n,key.split('_')[-1],pct(basis[key]),pct(m['dense']),pct(m['common']),pct(m['worst']),m['cases']])
        for model in ('Product',f,*[s['choices'][k] for k in s['choices'] if k.startswith('Global')]):
            for bits in (32,64):
                k=f'{model}_{bits}'
                steps=[s['tuned'][k+'_'+m] for m in MODES]
                scores.append([2*p,model,bits,*[t or '—' for t in steps],raw['trials'][k]['steps'] or '—',pct(s['roll'][k]['worst'])])
    table(evidence,['Dimensions','Training cases','R','Projection','Dense rollout','Common rollout','Worst','Cases scored'],trials)
    r=runs[frozen['1']['tag']]
    n=len(r['params'])
    base=len(runs['wMore1']['train'])
    steps=max(map(int,r['trials']['Product_64']['attempts']))
    note=(f"We regenerated the full training fields and measured the span on {n} development cases per dimension. With {base} runs and all {base*4} training snapshots the best possible global errors were {seq(a[3] for a in levels)}. "
          'The fit uses the target-grid norm and permits independent coefficients at each output time. The diagnostic factor ranks test a different space. They combine any retained position mode with any retained joint velocity mode.')
    lines.extend(['### Representation and evolution','',note,''])
    log.extend(['',note,''])
    cols=['Dimensions','Job tag','Inputs','Global span floor','Diagnostic ranks','Factor floor','Selected ranks','Unknowns','Selected floor','Worst rollout']
    table(lines,cols,levels)
    lines.extend([f"The first diagnostic factor space has enough directions to span the full requested {r['mesh'][0]} by {r['mesh'][0]} output. Its near-zero floor is numerical roundoff. These floors use target-grid samples with a free fit at every time. Different projection meshes and rank pairs need not reproduce the earlier verifier estimates. The six-dimensional training mesh here is {runs[frozen['3']['tag']]['train_mesh'][0]} by {runs[frozen['3']['tag']]['train_mesh'][1]} per pair.",''])
    table(log,cols,levels)
    lines.extend([f"Floors refer to the distribution at the requested side. Rollout also checks both observables at {4*steps} total steps in double precision. We selected the smallest passing number of factor coefficients on the registered rank menu. We skipped ranks whose projection alone failed. The velocity basis contains the constant for charge conservation.",'',
                  '### How many global functions suffice?','',
                  'For each training size the first two rollout columns describe the largest available rank. The next columns give the first tested rank meeting the projection target alone and the first passing all rollout targets. A dash means no pass. The complete rank curves are in the [development record](THREE-MENU.md).',''])
    cols=['Dimensions','Runs','Snapshots','Rank cap','Floor at cap','Dense at cap','Common at cap','First floor pass','First rollout pass','Setup s']
    table(lines,cols,grow)
    table(log,cols,grow)
    lines.extend(['The global POD surrogate orders phase-space POD functions in a fixed support learned from the initial training cohort. Each derivative evaluation expands the global vector in this larger space. Those costs are included even though the expanded entries are not independent dynamical unknowns. Increasing the training set refits the global functions within that support. Its floor can differ from the unrestricted training span. The factor and global methods project the full transport equation, retaining field coupling. Spatial differentiation and Poisson use periodic Fourier operators. The force on equilibrium uses integration by parts. The factor method advances a matrix of coefficients. The global method advances one vector, expanding it in the support and projecting the derivative at each stage.','',
                  r'$$h(x,v,t)=X(x)^{\mathsf T}A(t)V(v),\qquad A(t)=\sum_{i=1}^{R}c_i(t)C_i\quad\text{for the global POD surrogate}.$$','',
                  'Here the departure from equilibrium is $h$, the learned position and velocity modes are $X$ and $V$, and the fixed matrices $C_i$ represent entire phase-space functions. A global update can still be expensive even for a short vector. The compact factor model evolves every entry of $A$ independently. The product method instead has a spatial grid and separate per-axis velocity modes.','',
                  '### Development step choices','',
                  f"The final-state column counts total RK4 steps. The other columns count steps per output interval. Joint requires the full trajectories and both observables at the same step count. The last column checks the original {steps*4} total steps before bisection. Each service uses its own integer bisection down to an adjacent miss. In both precisions we used the representation selected by the double-precision sweep.",''])
    table(lines,['Dimensions','Model','Bits','Final','Common','Dense','Joint','Original worst'],scores)
    return evidence


def development_details(items,runs,proofs,frozen):
    items+=['## Factor ranks','',
            'Ranks are position and joint velocity counts. We evaluate every floor. A blank rollout means the floor already failed or a smaller passing model had already been found. The worst rollout includes charge and energy.']
    rows=[]
    for d,z in frozen.items():
        r=proofs[z['tag']]['summary']
        for k,b in r['floors'].items():
            if not k.startswith('Factor'):continue
            _,x,v=k.split('_')
            a=r['roll'].get(k+'_64')
            rows.append([2*int(d),int(x)*int(v),x,v,pct(b),pct(a['worst']) if a else '—'])
    table(items,['Dimensions','Unknowns','Position','Velocity','Projection','Worst rollout'],sorted(rows))
    items+=['## Step brackets','',
            'Each setting must pass all development cases. The lower count is rejected as soon as a case fails. Its reported error can be a lower bound. Steps count full steps to final state or steps per requested interval.']
    rows=[]
    for d,z in frozen.items():
        r=runs[z['tag']]
        for k,t in r['tuning'].items():
            num0=t['steps']
            a=t['attempts']
            passed=pct(np.max(a[str(num0)])) if num0 else '—'
            lower=str(num0-1) if num0 else max(a,key=int)
            bad=pct(np.max(a[lower])) if a.get(lower) else '—'
            rows.append([2*int(d),k,num0 or '—',passed,lower,bad])
    table(items,['Dimensions','Model_bits_service','Pass','Worst','Lower','Observed miss'],rows)


def setup(frozen,proofs,d,config):
    costs=proofs[frozen[d]['tag']]['summary']['timing']
    method=config['method']
    if method=='Global':return costs[method+'_'+str(config['trains'])]
    return costs[method] if method in ARMS else 0.


def selected(item):
    return item['key'].rsplit('_',2)[0]


def all_times(evidence,doc,proof):
    evidence+=['## Timed settings','',
               'Identifiers give method, source sizes, bits, steps, service and batch. For Product use position side and per-axis velocity rank. Factor gives joint ranks. Global gives rank and training runs. Grid identifiers give position and velocity sides. State counts total steps. Common and dense count steps per interval. Slow counts clocks over three times the within-group median.','']
    for d,s in proof['summary'].items():
        evidence.append(f"### {2*int(d)} dimensions")
        rows=[]
        for k,c in sorted(s['entries'].items()):
            q=c['errors']
            rows.append([k,sec(c['ms']),pct(np.median(q)),pct(max(q)),sum(v>.01 for v in q),c['slow'],
                         ' / '.join(map(pct,c['parts'])) if c['mode']=='common' else '—'])
        table(evidence,['Identifier','ms per query','Median','Worst','Misses','Slow','Charge / energy'],rows)
    evidence+=['## Matched results by method and global POD training size','',
               'Rows with a missing ratio failed on at least one test case. We report the observed error of the setting minimizing the worst error among failures. Grid32 and Grid64 constrain the grid precision. Conservative applies a diagnostic reference margin. The other rows use the original threshold.']
    for d,panels in doc['panels'].items():
        rows=[]
        for b,sets in panels.items():
            for m,choices in sets.items():
                for method,r in choices.items():
                    rows.append([b,L[m],method,selected(r),num(r['unknowns']),sec(r['ms']),pct(r['peak']),ratio(r['ratio'])])
        evidence.append(f'### {2*int(d)} dimensions')
        table(evidence,['Batch','Output','Group','Setting','Unknowns','ms','Worst','Grid / setting'],rows)


def compare(lines,log,doc,proofs,frozen):
    panels=doc['panels']
    results=[]
    for d,sets in panels.items():
        s=proofs[frozen[d]['tag']]['summary']
        rows=[]
        for m in MODES:
            for model in (*ARMS,'Grid'):
                if model not in sets['2'][m]:
                    rr=max((k for k in s['floors'] if k.startswith('Global')),key=lambda k:tuple(map(int,k.split('_')[1:])))
                    _,n,R=rr.split('_')
                    rows.append([L[m],model,n,num(int(R)),'Joint miss','—','—','—','—','—'])
                    continue
                r=sets['2'][m][model]
                one=sets['1'][m][model]
                rows.append([L[m],model,r['trains'],num(r['unknowns']),selected(r),pct(r['peak']),sec(r['ms']),ratio(r['ratio']),sec(one['ms']),pct(one['peak'])])
        caption=f"### {2*int(d)} dimensions"
        lines.extend([caption,'',f"![Per-query cost at equal batch size](figures/three_{2*int(d)}d.png)",''])
        header=['Output','Method','Runs','Unknowns','Pair setting','Worst','Pair ms','Grid / method','Single ms','Single worst']
        table(lines,header,rows)
        log.append(caption)
        table(log,header,rows)
        if '64' in sets:
            results.extend([[2*int(d),L[m],method,num(r['unknowns']),sec(r['ms']),pct(r['peak']),ratio(r['ratio'])]
                            for m in MODES for method in (*ARMS,'Grid') if (r:=sets['64'][m].get(method))])
    lines+=['### Larger equal batches','',
            'Every solver fits the larger batch in the first two dimensions tested. The largest six-dimensional source limits the common batch under the memory rule. Each batch repeats the same cases.']
    table(lines,['Dimensions','Output','Method','Unknowns','ms per query','Worst','Grid / method'],results)


def growth(lines,log,doc,proofs,frozen):
    lines+=['### What grows with dimension','',
            'Each sequence goes from lowest to highest dimension. Equal pairs determine the selected settings. Setup is the measured cost of data generation and fitting, including operator construction and first-use compilation where incurred. Global setup includes the initial joint support plus the indicated training prefix and final global fit. It excludes discarded smaller global fits. Setup times are budgets from the development jobs. Grid methods need no training. We exclude static solver setup and JIT compilation from online clocks on both sides.','']
    rows=[]
    for m in MODES:
        for name in (*ARMS,'Grid'):
            q=[z['2'][m].get(name) for z in doc['panels'].values()]
            def series(f):
                return seq('—' if r is None or not r['ok'] else f(str(i+1),r) for i,r in enumerate(q))
            rows.append([L[m],name,series(lambda d,r:num(r['unknowns'])),series(lambda d,r:sec(r['ms'])),
                         series(lambda d,r:num(r['trains'])),series(lambda d,r:sec(setup(frozen,proofs,d,r))) if name!='Grid' else 'No training'])
    header=['Output','Method','Unknowns','ms per query','Training runs','Setup s']
    table(lines,header,rows)
    table(log,header,rows)


def build(lines,log,proofs,runs):
    frozen=read('checks/three_freeze.json')
    section=['','## Three reduced models on the same wide family','',
             'We retained the earlier family, four output times and all reference meshes. The same test inputs had already been measured in the preceding study. Their earlier results and the verifier’s estimates were known. All model fitting, rank selection and step bisection in this follow-up used training and development only. We froze the resulting settings and hashes before rerunning the test cohort. This is a controlled repeat on known cases.','']
    log.extend(['','## Three reduced models on the same wide family',''])
    evidence=joint(section,log,proofs,runs,frozen)
    development_details(evidence,runs,proofs,frozen)
    if 'xTime' in proofs:
        doc=read('checks/three_matched.json')
        final(section,lines,log,doc,proofs,runs,frozen)
        all_times(evidence,doc,proofs['xTime'])
        if 'xLastTime' in proofs:exceptions(section,log,evidence,proofs,runs,frozen)
    evidence+=['## Glossary','',
               '- R counts global basis functions. The projection floor allows exact coefficients. Rollout uses the computed coefficients. A rank counts independent basis directions.',
               '- Common returns charge density and mean electric-field energy. Dense returns distributions. State stops at the native final state.',
               '- Product means a position grid and per-axis velocity factors. Factor uses separate position and joint velocity POD spaces. Global advances one coefficient per complete phase-space function.',
               '- Batches group queries in one compiled call. Brackets are paired bootstrap intervals. A ratio above one favors the listed reduced method. Time in ms means milliseconds per query.',
               '- FFT and Delta advance the full distribution and perturbation by spectral splitting. A suffix 4 denotes fourth-order composition. Rank4 adds a rank cap. Real uses a local stencil and Lin evolves independent linear waves.']
    emit('THREE-MENU.md',evidence)
    lines.extend(section)


def final(section,lines,log,doc,proofs,runs,frozen):
    job=proofs['xTime']
    panels=doc['panels']
    n=runs['xTime']['mesh'][0]
    sizes=sorted(int(v) for v in panels['1'])
    b=str(sizes[1])
    top=list(panels)[-1]
    cases=len(runs['xTime']['bydim']['1']['params'])
    times=sum(len(k['entries']) for k in job['summary'].values())
    for_test=f"This repeat uses the same {cases} test inputs per dimension at side {n}. Training and development are disjoint from them. Previous test results were known. The main comparison admits only representations that passed all development services. Final-state-only exceptions have a separate comparison below. Each number below compares methods on {job['job']['gpu']} job {doc['job']} with the same batch size and the same error ceiling. A grid can meet the ceiling at a different error from the model."
    intro=['## Earlier tuned comparison on the four reused cases','',
           '**The compact factor model was fastest for all three outputs in every dimension in the equal-pair comparison.** '
           'It learns separate position and joint velocity spaces. The tuned product-grid method also beats the grid on median elapsed time in pairs. '
           'The global POD surrogate advances one coefficient per full function. It loses the paired comparison in the lower dimensions and misses the full development target in the highest dimension.','',for_test,'']
    from historical import corrections
    intro[2:2]=corrections(doc,proofs,runs,frozen)
    lead=[]
    for m in ('common','dense','state'):
        best=[]
        for d,v in panels.items():
            candidates=[(a['ms'],name) for name,a in v[b][m].items() if name in (*ARMS,'Grid') and a['ok']]
            best.append(min(candidates)[1])
        lead.append([L[m],*best])
    table(intro,['Fastest at equal batch '+b,*[f'{2*int(d)}D' for d in panels]],lead)
    intro.extend(['Time ratios below divide the fastest eligible grid time by the reduced time. Above unity favors the reduced method. A dash means the method did not qualify.',''])
    rows=[]
    for m in ('common','dense','state'):
        for name in ARMS:
            rows.append([L[m],name,*[short(z[b][m].get(name,{}).get('ratio')) for z in panels.values()]])
    table(intro,['Grid / model', 'Method',*[f'{2*int(d)}D' for d in panels]],rows)
    dense=[v[b]['dense'] for v in panels.values()]
    u=[z['Factor']['unknowns'] for z in dense]
    v=[z['Grid']['unknowns'] for z in dense]
    intro+=['### What this tells us about dimension','',
            f"The compact factor state grows through {seq(map(num,u))} coefficients, a {u[-1]/u[0]:,.0f}× increase overall. The fastest dense grids use {seq(map(num,v))} cells. "
            f"The full position-grid product solver grows {dense[-1]['Product']['unknowns']/dense[0]['Product']['unknowns']:,.0f}× in unknowns. The factor advantage for charge grows with dimension. For the dense distribution the first two point estimates are similar and the largest gain occurs in {2*int(top)}D.",'',
            r"**These data do not establish $O(N)$ sampling.** The per-axis output side is fixed. The factor solver still visits a full spatial grid to evaluate the field coupling. It uses full training fields and evaluates the background on a velocity grid. Coefficients count evolving unknowns. Samples and arithmetic costs are separate quantities. The cost of dense output itself grows as $N^d$. A resolution sweep with independent sample-count tuning would be needed to test the proposed law.",'']
    high=panels[top][b]
    q=high['state']['Grid']
    ref=proofs['xTime']['summary'][top]['quality']
    text=(f"The fastest {2*int(top)}D final-state grid has {pct(q['peak'])} worst error. Its margin is smaller than the {pct(ref['space'])} spatial refinement gap. The compact factor model still wins if that grid is excluded. The intervals here measure repeated timings on the same inputs. They exclude reference uncertainty and variation across test cohorts.")
    intro.extend([text,''])
    if 'xLastTime' in proofs:
        last=read('checks/final_matched.json')['panels'][top][b]['state']
        small=last['Global']
        careful=last['Conservative']
        intro.extend([f"A separate [final-state-only check](#additional-global-models-for-final-state-alone) found a {num(small['unknowns'])}-mode global POD surrogate meeting the final target at {pct(small['peak'])}. Its paired grid / global ratio is {short(small['ratio'])}, or {careful['ms']/small['ms']:.3f}× with the reference buffer. Its development trajectory failed.",''])
    intro.extend(['[Matched results and projection floors](#three-reduced-models-on-the-same-wide-family) · [All measured configurations](THREE-MENU.md)',''])
    lines[2:2]=intro
    log[2:2]=intro
    section+=['### Paired benchmark','',
              f"All {times:,} settings come from the same allocation. The primary batch is {b}, matching every solver and dimension under the earlier memory rule. We use both disjoint pairs. We also measure one input per call everywhere and batches of {sizes[-1]} where all candidates fit. Batches repeat the same test inputs. The tables show medians per query, worst errors, and the number of unknowns evolved. Grid unknowns count cells. The smaller global vector still incurs expansion and projection costs.",'',
              'Final state includes initialization and evolution, with reconstruction for scoring outside the clock. Common returns charge relative to neutrality and mean electric energy at every output. Dense returns all phase-space fields. The error is the worst normalized perturbation error for distribution outputs. For common output it is the larger peak discrepancy in charge or energy divided by the respective peak reference norm. W4 and W5 define the identical reference and service grids. Each measured configuration must pass all cases for its service.', '',
              f"The grid menu reuses the prior bracketed sources and step counts, including float32 and float64. Each reduced model uses frozen development counts. The fastest passing precision is selected per method and service. The global row also selects among passing training budgets. This finite search on the reused cases favors selection among many candidates. Ratios use {doc['B']:,} paired bootstrap draws with seed {doc['seed']}. Single calls resample cases. Batches resample timing repetitions, holding the mix fixed. Intervals span the central 95% and repeat selection among measured settings. They do not predict the error on a fresh population.",'',
              'Settings list method, two sizes, precision in bits and steps. For a grid use position and velocity side. For Product use position side and velocity rank per axis. For Factor use position and joint velocity rank. For Global use rank and training runs. Counts cover the full march for state and one interval for other outputs. The pair and single winners can differ. The [complete menu](THREE-MENU.md) records both and all failed settings.', '']
    compare(section,log,doc,proofs,frozen)
    growth(section,log,doc,proofs,frozen)
    service_checks(section,log,proofs,runs,frozen,doc)
    sensitivity=[]
    for d,sets in panels.items():
        s=job['summary'][d]['quality']
        for m in ('state','dense'):
            z=sets[b][m]
            best=z['Grid']
            second=z.get('Conservative')
            sensitivity.append([2*int(d),L[m],pct(best['peak']),pct(s['space']),pct(s['temporal']),
                                selected(second) if second else '—',pct(second['peak']) if second else '—',
                                sec(second['ms']) if second else '—'])
    section.extend(['### How close is the grid to the threshold?','',
                    'This sensitivity check adds the estimated time error and spatial refinement gap to the grid error before reselection. It is a diagnostic for borderline passes. Those estimates are neither guaranteed bounds nor direct estimates for charge. The primary ratios use the registered reference without a margin.', ''])
    table(section,['Dimensions','Output','Grid worst','Space gap','Time estimate','Buffered winner','Worst','ms'],sensitivity)
    g=job['gate']
    replay=(f"NumPy reproduced all scored configurations and rejected {g['swap']['failed']:,} case swaps and {g['shift']['failed']:,} shifted trajectories. The largest scaled replay difference was {g['real']['max_gap']:.3g}. "
            'Replay checked the earlier reference samples, velocity reconstructions at position zero from saved coefficients, sampled errors, full charge and energy, and the complete timed menu. Full phase-space norms reuse GPU block reductions. Float32 sample reconstruction and energy have separate rounding tolerances. These checks do not regenerate a full independent reference.')
    groups=[doc]
    if 'xLastTime' in proofs:groups.append(read('checks/final_matched.json'))
    checks=sum(r['ok'] for g0 in groups for vs in g0['panels'].values() for block in vs.values() for points in block.values() for k,r in points.items() if k in (*ARMS,'Grid32','Grid64'))
    replay+=f" A separate reduction from raw repetition arrays reproduced {checks} ratios and intervals across the timed studies."
    section.extend(['### Verification','',replay,''])
    log.extend(['',replay,''])


def service_checks(section,log,proofs,runs,frozen,doc):
    p='3'
    meta=frozen[p]
    tag=meta['tag']
    a=proofs[tag]['summary']
    cap=max([int(z.split('_')[1]) for z in a['floors'] if z.startswith('Global')])
    key=max([k for k in a['floors'] if k.startswith('Global_'+str(cap)+'_')],key=lambda k:int(k.split('_')[-1]))
    z=a['roll'][key+'_64']
    b=runs[tag]['trials']['Product_64']
    j=b['steps']
    frames=len(runs[tag]['rows'][0]['lin'])
    high=np.max(b['attempts'][str(j)]['errors'])
    low=np.max(b['attempts'][str(j-1)]['errors'])
    for k in ('xChunk3','xLong3'):
        attempt=runs[k]['trials']['Product_64']
        assert attempt['steps']==j and abs(high-np.max(attempt['attempts'][str(j)]['errors']))<1.e-10
    ext=read('external_steps.json')
    mid=a['roll']['Global_96_384_64']
    expanded=np.prod([max(q) for q in runs[tag]['width']])
    note=(f"At {2*int(p)}D the global POD surrogate with {num(cap)} training runs and {num(int(key.split('_')[2]))} modes projects to {pct(a['floors'][key])}. Its actual trajectory reaches {pct(z['dense'])} dense error and {pct(z['common'])} common error. "
          "The best available coefficients can represent the snapshots. That does not guarantee accurate dynamics. "
          f"At rank {int(key.split('_')[2])//16}, the smaller cohort already showed instability with {pct(mid['dense'])} dense error. Every stage pays for the full factor derivative and two matrix-vector products with a {num(int(key.split('_')[2]))} × {num(expanded)} matrix. "
          f"The independent verifier reports final errors {seq(map(pct,ext['relative']))} for {seq(ext['steps'])} steps and little precision sensitivity. These final-frame checks argue against time step or roundoff as the explanation for the trajectory miss. They cannot identify a unique closure error. "
          "No larger global POD surrogate was tested.")
    section+=['### Checks on the interpretation','',note,'',
              f"Two clean development allocations agreed on the product solver’s joint threshold in {2*int(p)}D. With {j*frames} total steps the worst error was {pct(high)}. At {(j-1)*frames} steps one case already missed at {pct(low)}. "
              "We therefore used the measured thresholds in place of extrapolating an earlier CPU estimate. The original timing conclusion was specific to its fixed double-precision step count.",'']
    log.extend(['',note,''])
    series=doc['panels']
    a=series['1']['1']
    note=(f"In single queries the lowest-dimensional global POD surrogate does beat the grid for state, common and dense outputs, by {seq(short(a[m]['Global']['ratio']) for m in MODES)}. "
          f"In pairs the corresponding ratios fall to {seq(short(series['1']['2'][m]['Global']['ratio']) for m in MODES)}. Its dense pair interval includes equality. "
          "These short calls are sensitive to GPU overhead. The fastest method can change with the batch size. The single-query and batch ratios use separate timed invocations.")
    section.extend([note,''])
    log.extend([note,''])
    address=[proofs[u['tag']]['job']['gpu'] for u in frozen.values()]
    ref=proofs['xChunk3']
    section.extend([f"Development devices in dimensional order were {seq(address)}. Offline seconds are job-specific. The separate {ref['job']['gpu']} six-dimensional replication needed {sec(ref['summary']['timing']['Factor'])} s for the factor setup and {sec(ref['summary']['timing']['Product'])} s for Product. Only the common timing allocation enters speed ratios.",''])
    rows=[]
    for d,s in series.items():
        t=runs[frozen[d]['tag']]
        x,v=t['train_mesh']
        factor=t['choices']['Factor']
        r,m=map(int,factor.split('_')[1:])
        p=int(d)
        rows.append([2*p,x,v,num(x**p),num(v**p),num(r*m),num(24*frames*(x*v)**p)])
    table(section,['Dimensions','Position side','Velocity side','Field sites','Velocity sites','Factor unknowns','Original training values'],rows)
    global_rows=[]
    for d,s in series.items():
        t=runs[frozen[d]['tag']]
        x,v=t['train_mesh']
        rx,rv=[max(u) for u in t['width']]
        peak=max(int(k.split('_')[1]) for k in t['basis'] if k.startswith('Global'))
        global_rows.append([int(d)*2,rx,rv,num(rx*rv),num(peak),num(peak*frames*(x*v)**int(d))])
    table(section,['Dimensions','Position support','Velocity support','Expanded entries','Largest global training cohort','Training values at cap'],global_rows)
    section+=['The field sites enter the nonlinear update. Velocity sites enter the initial projection and the fixed operators. Training values count the uncompressed fields. They explain why timing gains in this family do not imply dimension-independent sampling.','']


def exceptions(lines,log,evidence,proofs,runs,frozen):
    doc=read('checks/final_matched.json')
    gate=proofs['xLastTime']['gate']
    dev=runs['xLastDev']
    paragraph=(f"After the main timing run we identified additional ranks passing the final frame alone on development. "
               f"They failed the joint requirement. We froze their settings separately before timing them against the same final-state grid menu in {proofs['xLastTime']['job']['gpu']} job {doc['job']}. "
               "The test cases have been reused again. Only the final frame is scored here. These ratios use new within-job clocks. They cannot replace the full-output comparison.")
    rows=[]
    for d,sets in doc['panels'].items():
        z=dev['bydim'][d]
        for b,svc in sets.items():
            a=svc['state']['Global']
            g=svc['state']['Grid']
            pick=selected(a)
            _,rank,training,bits,_=pick.split('_')
            key=f'Global_{training}_{rank}_{bits}_state'
            t=z['tuning'][key]
            score=np.max(t['attempts'][str(t['steps'])])
            rows.append([int(d)*2,b,pick,pct(score),pct(a['peak']),sec(a['ms']),selected(g),pct(g['peak']),sec(g['ms']),ratio(a['ratio'])])
    cols=['Dimensions','Batch','Global_rank_runs_bits_steps','Dev final','Test final','Global ms','Grid setting','Test final','Grid ms','Grid / global']
    last=doc['panels']['3']['2']['state']['Global']
    extra=(f"In 6D the final-only bank with {num(last['unknowns'])} modes from {num(last['trains'])} runs had {pct(last['peak'])} worst final error at batch two. "
           f"It took {sec(last['ms'])} ms per query, with grid / global {ratio(last['ratio'])}. "
           f"Replay rejected all {gate['swap']['failed']} swaps and {gate['shift']['failed']} reference time shifts. Its largest scaled discrepancy was {gate['real']['max_gap']:.3g}.")
    last_panel=doc['panels']['3']['2']['state']
    winner=last_panel['Grid']
    cautious=last_panel['Conservative']
    extra+=(f" The fastest grid scored {pct(winner['peak'])}, inside the reference uncertainty margin. Under the diagnostic buffer the fastest remaining grid scores {pct(cautious['peak'])} and takes {sec(cautious['ms'])} ms. "
            f"That gives grid / global {cautious['ms']/last['ms']:.3f}×. The ranking for this exception is sensitive to the reference. Neither result establishes a pass for all output times.")
    for dst in (lines,log):
        dst+=['### Additional global models for final state alone','',paragraph,'']
        table(dst,cols,rows)
        dst.extend([extra,''])
    evidence.extend(['## Post hoc final-state study','',paragraph,''])
    all_times(evidence,doc,proofs['xLastTime'])
