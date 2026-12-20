"""Audited wider-family evidence, including failed architectures and all timings."""
from pathlib import Path
from report import pct,table,read,emit
from wide_stats import RULES,LOOK,ARM,MODES
import numpy as np

LABEL=dict(state='Native state',common='Charge and energy',dense='Dense fields')
UNIT=dict(single='One query',batch='Batch',pairs='Paired batches')


def val(x):return f'{x:.4g}'
def seq(a):return ' → '.join(map(str,a))
def amount(n):return f'{n:,}' if n else '—'


def build(lines,log,proofs,runs):
    first=len(lines),len(log)
    frozen=read('checks/wide_freeze.json')
    g=runs['wMore1']
    box=read('wide_config.json')
    pmax=max(map(int,frozen))
    levels=list(range(1,pmax+1))
    ds=[2*p for p in levels]
    lin=[frozen[str(p)]['linear'] for p in levels]
    note=(f"With {len(g['train'])} training and {len(g['params'])} development cases per dimension, the median peak error of the resolved linearization was "
          f"{seq(map(pct,lin))} across {seq(ds)} dimensions. The strongest of three tables by worst error missed by "
          f"{seq(pct(min(frozen[str(p)]['lookup'].values())) for p in levels)}. The simpler two-parameter results cannot be used as evidence for this family.")
    lines+=['','## A wider family over a plasma period','',note,'',
            f"Run to {g['T']} in units of inverse plasma frequency, or {g['T']/(2*np.pi):.3g} plasma periods. Every case has {box['frames']} output times. "
            f"Use wave numbers in {box['k']}, beam speed in {box['speed']} and thermal spread in {box['spread']}. "
            f"The force parameter spans {box['force']}. Wave magnitudes have independent multipliers in {box['multiplier']} and phases span a full turn. "
            "Drive every coordinate direction, a doubled first wave and adjacent sums. The velocity distribution is a product of symmetric Gaussian mixtures.",'',
            r'$$f(0,x,v)=F(v)\left[1+\Re\sum_i c_i e^{i q_i\cdot x}\right],\qquad c_i=\frac{KA b_i e^{i\phi_i}}{\sqrt{\sum_j b_j^2/|q_j|^2}}.$$','',
            r'The initial root mean square force is $A/\sqrt 2$ in every dimension. The base weight of the longer wavevectors is half the coordinate weight. Bank width, factor ranks and quadrature were fixed before drawing the test cases.','',
            '### Does a table suffice?','',
            'All memorisers see exactly the same training fields as the bank. They predict departures from equilibrium and add back the exact background. Affine uses least squares. Kernel adds Gaussian interpolation of the residual. Quadratic uses a polynomial kernel. Features include both components of each complex wave amplitude, so a phase wrap cannot by itself defeat a table.','']
    log+=['','## Wider counterstreams','',note]
    rows=[]
    for p in levels:
        s=proofs[f'wMore{p}']['summary']
        rows.append([2*p,*[pct(s['table'][m]) for m in LOOK],pct(s['linear']),pct(np.median([row['outside'][-1] for row in runs[f'wMore{p}']['rows']])),pct(min(s['peaks']['lin'])),
                     pct(s['space']),pct(s['temporal'])])
    table(lines,['Dimensions','Affine worst','Kernel worst','Quadratic worst','Linear median','Final new modes, median','Linear minimum','Space gap','Time estimate'],rows)
    lines.extend([f"The development gates required each table to miss by more than {pct(box['miss'])}. The ratio of largest to smallest median linearization error was {max(lin)/min(lin):.3f}, below the prespecified {box['linear_ratio']}. "
                  'This makes nonlinearity comparable by the linearization error alone. New-mode energy is much lower than in the earlier narrow test. Data starvation limits all three tables. A small training cohort sparsely covers independent phases and varying beam parameters. This failure does not establish that the family requires time integration at higher training budgets.','',
                  '### What the bank learned','',
                  "Each dimension has a separate ordered set of velocity functions. The first is constant. The others are principal components of the training perturbations, pooling only axes of that dimension. Products of those functions form the velocity basis. Spatial coefficients live on a full periodic table. The electric field acts on the evolving distribution. Offline quadrature estimates the projected operators. The number of evolving unknowns includes every position and velocity coefficient.",'',
                  r'$$\partial_t c=-K\sum_i V_i\partial_{x_i} c+\sum_i E_i D_i(c+c_F).$$','',
                  'Here $V_i$ and $D_i$ are velocity multiplication and derivative matrices. The equilibrium coefficients are $c_F$. Evolution uses classical fourth-order Runge–Kutta. Charge follows from the constant component.', ''])
    fits=[]
    rows=[]
    for p in levels:
        r=runs[f'wMore{p}']
        a,s=[r['choices'][m] for m in RULES]
        rows.append([2*p,a['x'],a['m'],amount(a['x']**p),amount(a['m']**p),amount(a['width']),
                     amount(a['b']**p),s['b'],pct(a['peak']),pct(s['peak'])])
        fits.append([2*p,' × '.join(map(str,r['train_mesh'])),len(r['train']),amount(r['values']),
                     *[val(r[k]) for k in ('generation','fit','validation','search')],
                     val(sum(r[k] for k in ('generation','fit','validation','search'))),
                     val(sum(proofs[f'{tag}{p}']['job']['seconds'] for tag in ('wFit','wPod','wMore')))])
    table(lines,['Dimensions','x side','m per axis','Position rank','Velocity rank','Width','Tensor sites','Sobol visits','Tensor dev worst','Sobol dev worst'],rows)
    table(log,['Dimensions','x side','m per axis','Position rank','Velocity rank','Width','Tensor sites','Sobol visits','Tensor dev worst','Sobol dev worst'],rows)
    table(lines,['Dimensions','Training sides','Cases','Values','Data s','Fit s','Validation s','Search s','Total s','All searches s'],fits)
    lines.extend(['The reported width is $(xm)^p$ for $p$ space–velocity pairs. The search used increasing width at the training integration order, then checked reduced quadratures at those ranks. This is a conditional minimum on the stated menu. Tensor sites count the equivalent velocity product rule. Its one-dimensional integrals are factored. Sobol visits integrate their marginals using the same sequence, with the lowest count at the search boundary. Neither rule eliminates the online spatial grid. No linear node-count law follows from these observations.',
                  'Validation includes generating development references, testing the linearization and fitting and checking the tables. Total covers the final expanded search. The last column sums the allocated seconds of the original Hermite, first empirical and final empirical searches. These offline records are from separate H200 allocations.',''])
    rows=[]
    for p in levels:
        f=runs[f'wFit{p}']
        s=proofs[f'wFit{p}']['summary']
        top=f['choices']['failed']
        last=f"Tensor_{top['x']}_{top['m']}_{top['b']}"
        err=np.max(f['trials'][last])
        orig=runs[f'wPod{p}']['choices']['Tensor']
        rows.append([2*p,f['job_id'],amount(top['width']),pct(err),amount(orig['width']),pct(orig['peak']),amount(runs[f'wMore{p}']['choices']['Tensor']['width'])])
    table(lines,['Dimensions','Hermite job','Largest width','Observed miss','First POD width','First dev worst','Expanded POD width'],rows)
    text=(f"All initial Hermite marches missed. The reported miss is a lower bound on the maximum because the search stopped each trial at its first failure. "
          f"On the initial {len(runs['wPod1']['params'])} development cases the empirical basis passed. We increased development to {len(g['params'])} before test because one result was close to the ceiling. That changed all the selected widths. "
          "This is an architecture change on open data. The same training cases are used throughout. The empirical basis keeps a full product of the selected factors. Its width counts everything marched online and differs from the narrow study’s count of global basis functions.")
    lines+=['',text,'']
    log+=['',text,'']
    if Path('checks/wide_shortlist.json').exists():
        brackets(lines,log,proofs,runs)
    if 'wBench' in proofs:
        final_section(lines,log,proofs,runs,first)


def brackets(lines,log,proofs,runs):
    groups={p:[] for p in (1,2,3)}
    for k,z in proofs.items():
        if k.startswith('wScan'):groups[int(z['job']['panel'][-1])].append(k)
    rows=[]
    screens=[]
    for p,tags in groups.items():
        s=proofs[tags[0]]['summary']['quality']
        test=runs[tags[0]]
        outside=np.array([r['outside'][-1] for r in test['rows']])
        rows.append([2*p,len(test['params']),pct(min(s['linear'])),pct(s['linear_median']),pct(np.median(outside)),
                     ' × '.join(map(str,test['reference'])),' × '.join(map(str,test['fine'])),pct(s['space']),pct(s['temporal'])])
        totals=[sum(proofs[k]['summary'][label] for k in tags) for label in ('count','cutoffs','odd')]
        summary=read('checks/wide_shortlist.json')[str(p)]
        candidates=[(method,mode,x,v,count) for method,services in summary.items()
                    for mode,cells in services.items() for x,v,count in cells]
        assert totals[1]==len(candidates)
        edges=sum(x==4 or v==8 or num==1 for method,mode,x,v,num in candidates)
        screens.append([2*p,', '.join(tags),*totals,edges])
    note=(f"The test cases were sealed until the bank was frozen. Their median linearization errors were {seq(row[3] for row in rows)}. "
          f"The grid search made {sum(v[2] for v in screens):,} accuracy checks. It retained {sum(v[3] for v in screens):,} source and step combinations across services and precisions, including {sum(v[4] for v in screens):,} odd counts.")
    lines.extend(['### Independent test and grid search','',note,''])
    log.extend(['',note,''])
    table(lines,['Dimensions','Cases','Linear minimum','Linear median','New modes at end, median','Reference sides','Fine sides','Space gap','Time estimate'],rows)
    lines.extend(['New modes give the share of the squared distribution departure outside the initial spatial frequencies and the mean. The nonlinearity test here uses the linearization error. The space gap compares interpolated reference fields with finer fields. The time estimate divides the change under step doubling by the fourth-order Richardson divisor. Neither is a rigorous reference error bound.',''])
    table(lines,['Dimensions','Runs','Settings checked','Retained','Odd counts','At a lower edge'],screens)
    lines.extend(['Each nonlinear solver and precision started from the same source ladder. At the first passing grid and at the requested grid when it passed, we decreased position and velocity sides separately. We kept every reachable passing grid. A smaller neighbor must either fail at the screening step count or itself enter the timing menu. We then bisected integer step counts to a pass and adjacent miss. An edge marks a retained grid or step count at the bottom of a ladder. The archive includes early rejections. A pass for charge encountered while screening a larger dense source does not extend the charge ladder beyond its own first passing rung.','',
                  'This search assumes approximately monotone accuracy and cost. It can miss cancellation at untested step counts or a faster grid beyond the first passing rung. Test cases also select among comparator settings, which favors those solvers. No bank setting changed after development.',''])


def cfg(a):
    method,x,v,bits=a['spec']
    source=f'{x} × {v}' if x else f'v={v}'
    count=a['count']
    if method in RULES and a['mode']=='state':count*=read('wide_config.json')['frames']
    march=f' / {count}' if count else ''
    return f'{method} f{bits} / {source}{march}'


def interval(a):
    if a['ratio'] is None:return '—'
    ci=a['ci']
    out=f"{a['ratio']:.3f}×"
    if ci:out+=f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    if a['invalid']:out+=f" ({a['invalid']} omitted)"
    return out


def factor(a,b):
    if a is None or b is None or a==0:return '—'
    return f'{b/a:,.0f}×' if b/a>=1000 else f'{b/a:.3g}×'


def panel_rows(doc,stage,regime):
    return [(d,z[stage+'_'+regime]) for d,z in doc['panels'].items() if stage+'_'+regime in z]


def winner(q,arm):
    return q['banks'][arm] if arm in RULES else q['matches'][arm]['key']


def menu(doc,proof):
    read_target=read('wide_config.json')['target']
    items=['# Timings on the wider counterstream family','',
           'Final results on the fixed test cohort. Each entry is one timed configuration, grouped by delivered output. The main report gives the design and reference checks.','',
           f"Job {doc['job']} ran on {proof['job']['gpu']} at commit {proof['job']['commit']}. [Inputs and repetitions](runs/wBench/output/result.json) · [Replay](checks/wBench.json) · [Selection and intervals](checks/wide_matched.json).",'',
           'A source is position side × velocity side, with per-axis velocity rank replacing velocity side for a bank. Steps are total for state and per interval for multi-output services. Lookup has no steps. Errors for charge and energy give the separate worst values. Slow counts clocks more than three times their within-group median.','']
    for d,panels in doc['panels'].items():
        data=proof['summary'][d]['entries']
        items.extend([f'## {d} dimensions',''])
        for mode in MODES:
            rows=[]
            for key,a in sorted(data.items()):
                if a['mode']!=mode:continue
                split=' / '.join(map(pct,a['per_component'])) if mode=='common' else '—'
                rows.append([cfg(a),a['batch'],val(a['ms']),pct(a['median']),pct(a['peak']),split,
                             sum(q>read_target for q in a['errors']),a['slow']])
            items.append('### '+LABEL[mode])
            table(items,['Method / side / steps','Batch','ms per query','Median error','Worst error','Charge / energy','Misses','Slow'],rows)
        for key,q in panels.items():
            mode,run=key.split('_')
            items.extend([f"### {LABEL[mode]} · {UNIT[run]}",'',
                          'When no configuration qualifies, the listed diagnostic minimizes the worst error. It gets no matched time ratio.'])
            rows=[]
            for arm in (*RULES,*ARM,*LOOK,'Grid','Grid32','Grid64'):
                k=winner(q,arm)
                a=q['points'][k]
                m=q['matches'].get(arm)
                times=[interval(m[rule]) for rule in RULES] if m else ['—','—']
                rows.append([arm,cfg(data[k]),a['batch'],val(a['ms']),pct(a['peak']),'miss' if a['miss'] else 'pass',*times])
            table(items,['Arm','Selected source','Batch','ms','Worst','Test','Time / Tensor','Time / Sobol'],rows)
    items.extend(['## Growth of per-query times','',
                  'Factors compare selected eligible median times, first across successive pairs of dimensions and then across the full range. Failing diagnostic times are excluded from growth.'])
    for regime in ('single','batch'):
        rows=[]
        for mode in MODES:
            for arm in (*RULES,*ARM,*LOOK,'Grid','Grid32','Grid64'):
                costs=[]
                for d,q in panel_rows(doc,mode,regime):
                    a=q['points'][winner(q,arm)]
                    costs.append(None if a['miss'] else a['ms'])
                a,b,c=costs
                rows.append([LABEL[mode],arm,*['—' if x is None else val(x) for x in costs],factor(a,b),factor(b,c),factor(a,c)])
        items.append('### '+UNIT[regime])
        d1,d2,d3=doc['panels']
        table(items,['Output','Arm',*[d+'D ms' for d in doc['panels']],d2+'D / '+d1+'D',d3+'D / '+d2+'D',d3+'D / '+d1+'D'],rows)
    items.extend(['## Glossary','',
                  '- Batch counts inputs per call. Paired batches use the same small count for every solver. Time in ms is the median elapsed milliseconds per query.',
                  '- Median and worst summarize peak errors across test cases. Misses count cases over the ceiling. Grid picks the fastest qualifying grid solver. Grid32 and Grid64 restrict that selection to one precision.',
                  '- Tensor and Sobol are the frozen product bases with different offline integration. FFT advances the full distribution. Delta advances departures. The suffix 4 means fourth order. Rank4 adds a rank cap. Real uses a local stencil. Lin drops nonlinear coupling.',
                  '- Affine, Kernel and Quadratic predict from training data without marching. The f prefix denotes precision in bits. A ratio above unity favors the denominator. Brackets give resampling intervals.'])
    items[2:2]=[qualification(doc),'']
    emit('WIDE-MENU.md',[rename(s) for s in items])


def timing_tables(lines,log,doc,proof,runs):
    benchmark=runs['wBench']
    n=benchmark['mesh'][0]
    cases=len(benchmark['bydim']['1']['params'])
    count=sum(len(q['entries']) for q in proof['summary'].values())
    box=read('wide_config.json')
    budget=doc['B']
    lines.extend(['### What does each timed call return?','',
                  f"All {count:,} timed settings used {proof['job']['gpu']} job {doc['job']}. Each dimension has {cases} independent held-out cases. The step counts, float precision and source sizes can differ by output. Every eligible setting meets {pct(box['target'])} on every test case for that service. Ratios divide the fastest passing grid time by bank time. Above unity favors the bank.",'',
                  f"- **Native state** stops after initialization and evolution to the final time. Score the final distribution after a separate, untimed reconstruction. States differ across methods.",
                  f"- **Charge and energy** returns the charge departure from neutrality at {n} points per position axis plus spatial mean electric-field energy at each of {box['frames']} times. Normalize the peak absolute discrepancy of each by its peak reference norm and take the worse ratio.",
                  f"- **Dense fields** returns the distribution at {n} points per phase-space axis at each of the same times. Use peak relative perturbation error.",'',
                  r'$$e_f=\max_t\frac{\|f(t)-f_{\rm ref}(t)\|_2}{\|f_{\rm ref}(t)-F\|_2},\qquad e_{\rm common}=\max_{u\in\{\rho,\mathcal E\}}\frac{\max_t\|u(t)-u_{\rm ref}(t)\|_2}{\max_t\|u_{\rm ref}(t)\|_2}.$$','',
                  "These are separate calls. The differences between times do not estimate an isolated reconstruction stage. A grid may qualify for charge while missing the phase-space target. Both sides start with parameters on device. Outputs stay on device. Include interpolation, exclude compilation and static setup. Table methods can use precomputed training charges.",'',
                  f"Each single-case time is a median over three synchronized repetitions, followed by the median across cases. A batch cycles the same {cases} inputs under one compiled call, with five timed repetitions. The reported throughput divides elapsed time by batch size. A fixed memory rule limits larger sources. A batch of two uses both disjoint pairs, with the median across their medians. Repetition adds no independent test cases.",'',
                  f"The intervals use {budget:,} paired bootstrap draws with seed {doc['seed']} and percentile endpoints at 2.5% and 97.5%. They repeat the selection over timed candidates. Single-query intervals resample cases. Batch intervals resample timing repetitions at fixed case mix. They describe measurement variation only. Neither captures hardware changes or unseen parameter populations.",'',
                  "The [full menu](WIDE-MENU.md) includes each setting’s error, outliers, batch size, charge and energy errors, precision and step count. It gives intervals and growth for each solver, including the Sobol comparison. FFT and Delta are second-order Strang splittings. FFT4 and Delta4 compose them at fourth order. Rank4 truncates a full fourth-order grid after each step, so it still pays for grid operations. Real transports by a real-space stencil. Lin is the driven-mode linearization.",''])
    method=benchmark['bydim']['1']['times']
    steps=next(a['count'] for a in method.values() if a['spec'][0]=='Tensor')*box['frames']
    lines.extend([f"The bank keeps {steps} Runge–Kutta steps and double precision. The grid solvers optimize both. In the tables a source lists position side × velocity side, then total steps for state or steps per output interval otherwise. The f prefix gives precision in bits. A setting close to the ceiling can be closer than the estimated reference discrepancy. Eligibility uses the recorded reference without a safety margin.",''])
    for mode in ('common','dense','state'):
        lines+=['#### '+LABEL[mode],'',f"![{LABEL[mode]} against dimension](figures/wide_{mode}.png)",'']
        rows=[]
        for regime in ('pairs','single','batch'):
            for d,q in panel_rows(doc,mode,regime):
                a=q['points'][q['banks']['Tensor']]
                m=q['matches']['Grid']
                k=m['key']
                b=q['points'][k]
                rows.append([UNIT[regime],d,a['batch'],val(a['ms']),pct(a['peak']),
                             cfg(proof['summary'][d]['entries'][k]),b['batch'],val(b['ms']),pct(b['peak']),interval(m['Tensor'])])
        header=['Run','Dimensions','Bank batch','Bank ms','Bank worst','Grid / sides / steps','Grid batch','Grid ms','Grid worst','Grid / bank']
        table(lines,header,rows)
        log.extend(['','### '+LABEL[mode]])
        table(log,header,rows)
    lines+=['### Per-query times for every method','',
            'Each cell gives milliseconds and worst test error. The × symbol after the error marks a failure. For a failed method we show the setting with smallest worst error. For a passing method we show its cheapest passing setting. The grid selection considers both precisions. Bank times use double precision throughout.','']
    for regime in ('single','batch'):
        lines.append('#### '+UNIT[regime])
        rows=[]
        for mode in MODES:
            for arm in (*RULES,*ARM,*LOOK):
                row=[LABEL[mode],arm]
                for d,q in panel_rows(doc,mode,regime):
                    a=q['points'][winner(q,arm)]
                    row.append(f"{val(a['ms'])} · {pct(a['peak'])}"+(' ×' if a['miss'] else ''))
                rows.append(row)
        table(lines,['Output','Method',*[d+'D ms · worst' for d in doc['panels']]],rows)
    menu(doc,proof)
    precision(lines,log,doc,proof)


def costs(lines,log,doc,proof,runs):
    d1,d2,d3=doc['panels']
    times=runs['wBench']['bydim']
    fields={}
    def record(name,v):
        fields.setdefault(name,[]).append(v)
    cost=[]
    runtime=[]
    for d,panels in doc['panels'].items():
        p=int(d)//2
        r=times[str(p)]
        c=r['width']['Tensor']
        offline=r['offline']
        build=panels['state_single']['matches']['Grid']['Tensor']['rebuild']
        record('Width',c['width'])
        record('Position rank',c['x']**p)
        record('Velocity rank',c['m']**p)
        record('Tensor sites',c['b']**p)
        record('Sobol visits',r['width']['Sobol']['b'])
        record('Training cases',len(runs['wMore'+str(p)]['train']))
        record('Training values',runs['wMore'+str(p)]['values'])
        record('Tensor rebuild s',build)
        cost.append([d,val(offline['generation']),val(offline['training']),val(offline['assembly']['Tensor']),val(build),
                     val(panels['state_single']['matches']['Grid']['Sobol']['rebuild'])])
        for method in RULES:
            q=panels['state_single']
            z=panels['state_batch']
            a=q['points'][q['banks'][method]]
            b=z['points'][z['banks'][method]]
            runtime.append([d,method,pct(a['peak']),val(np.median(r['launch'])),val(proof['summary'][d]['cpu'][method]),
                            val(a['ms']),b['batch'],val(b['ms']),factor(b['ms'],a['ms'])])
        for key,q in panels.items():
            if key.endswith('pairs'):continue
            service,regime=key.split('_')
            title=LABEL[service]+' · '+UNIT[regime]
            a=q['points'][q['banks']['Tensor']]
            m=q['matches']['Grid']
            b=q['points'][m['key']]
            record(title+' · bank ms',a['ms'])
            record(title+' · grid ms',b['ms'] if m['passed'] else None)
            record(title+' · ratio',m['Tensor']['ratio'])
    lines+=['### What batching changes','',
            'The launch column times a single compiled addition to the input on the GPU. The CPU comparison is the same initialized bank march under JIT on the host of the allocated GPU. The samples agree. Wall time includes synchronization. A change with batching can reflect fixed costs or more effective use of the device. It cannot isolate dispatch by itself.','']
    table(lines,['Dimensions','Rule','Final worst','Launch ms','CPU ms','GPU single ms','Batch','GPU ms per query','Single / batched'],runtime)
    gains=[row[-1] for row in runtime[::2]]
    grids=[]
    for d,panels in doc['panels'].items():
        def grid_ms(regime):
            t=panels['state_'+regime]
            return t['points'][winner(t,'Grid')]['ms']
        grids.append(factor(grid_ms('batch'),grid_ms('single')))
    interpretation=(f"From {d1}D through {d3}D, batching improved tensor state throughput by {seq(gains)} and grid throughput by {seq(grids)}. "
                    f"Treat {d1}D single queries as overhead-bound. The CPU bank is faster there and batching removes most of the per-query cost. "
                    f"The {d2}D timings also depend strongly on amortizing fixed costs and using the GPU efficiently. The {d3}D march gains much less from batching and is dominated by work on large arrays. "
                    "The launch measurement is a scale check. We do not subtract it from any time.")
    lines.extend([interpretation,''])
    log.extend([interpretation,''])
    lines+=['### Upfront cost and payback','',
            'We regenerated the training fields and refit the frozen basis in the timing job. The covariance agrees with the archived fit. Rebuild includes those operations and static operator assembly. These are elapsed seconds, including first-use compilation where incurred. Online timing uses the originally frozen basis.','']
    columns=['Dimensions','Data s','Fit s','Tensor assembly s','Tensor rebuild s','Sobol rebuild s']
    table(lines,columns,cost)
    table(log,columns,cost)
    text=('Payback assumes repeated queries of the same kind. Divide offline cost by the measured per-query saving and round up. A dash means no positive saving at equal error. Search charges the full expanded development exercise, including reference checks, in place of the rebuild. This is a budget estimate from a separate allocation. Neither estimate includes earlier discarded architectures or deployment overhead.')
    lines.extend([text,''])
    panels=[q for series in doc['panels'].values() for q in series.values()]
    assert all(q['matches']['Grid'][rule]['pay'] is None for q in panels for rule in RULES)
    note=(f"Neither bank has a finite payback against the best eligible grid in any of the {len(panels)} primary and equal-batch comparisons. "
          "This applies only to the earlier untuned configuration. The double-only sensitivity above is a separate calculation.")
    lines.extend([note,''])
    log.extend([text,'',note,''])
    lines+=['### How much each quantity grew','',
            'The table follows the primary tensor configuration. Growth factors use the preceding eligible level or the lowest dimension as shown. The full menu also tabulates time growth separately by comparator.','']
    rows=[]
    for name,(a,b,c) in fields.items():
        rows.append([name,*['—' if v is None else (amount(v) if isinstance(v,int) else val(v)) for v in (a,b,c)],factor(a,b),factor(b,c),factor(a,c)])
    table(lines,['Quantity',d1+'D',d2+'D',d3+'D',d2+'D / '+d1+'D',d3+'D / '+d2+'D',d3+'D / '+d1+'D'],rows)


def conclusion(doc,runs):
    keys=list(doc['panels'])
    first=keys[0]
    last=keys[-1]
    data=runs['wBench']['bydim']
    n=runs['wBench']['mesh'][0]
    report=[]
    for rule in RULES:
        scores=[max(q['points'][q['banks'][rule]]['peak'] for q in panels.values()) for panels in doc['panels'].values()]
        report.append(rule+' '+seq(map(pct,scores)))
    text=(f"On the wider family over {data['1']['T']/(2*np.pi):.3g} plasma periods, the worst errors across all services were "
          f"{' and '.join(report)} in {seq(keys)} dimensions. "
          "None of the training-table baselines passed the development target.")
    def ratio(mode,b):
        return [q['matches']['Grid']['Tensor']['ratio'] for d,q in panel_rows(doc,mode,b)]
    def trend(a):
        if any(q is None for q in a):return 'has no complete matched series'
        if all(x<y for x,y in zip(a,a[1:])):return 'rises at each dimension'
        if all(x>y for x,y in zip(a,a[1:])):return 'falls at each dimension'
        return 'changes direction'
    answer=[]
    for mode in ('common','dense','state'):
        row=[]
        for regime in ('single','batch'):
            a=ratio(mode,regime)
            row.append(f"{UNIT[regime].lower()} {seq('—' if v is None else f'{v:.3f}×' for v in a)}")
        answer.append(f"**{LABEL[mode]}** — "+' and '.join(row)+'.')
    all_cells=[q for panels in doc['panels'].values() for q in panels.values()]
    assert all(q['matches']['Grid'][rule]['ratio']<1 for q in all_cells for rule in RULES)
    assert all(not q['matches'][arm]['passed'] for q in all_cells for arm in (*LOOK,'Lin'))
    results=[qualification(doc),'',explain(doc,runs,None),'',rename(text),'',
             f"At side {n}, grid time divided by product time favors the product solver above unity. The following series use the original maximum batch of each implementation and single queries.",'']
    results.extend('- '+v for v in answer)
    width=[r['width']['Tensor']['width'] for r in data.values()]
    training=[runs['wMore'+str(p)]['values'] for p in range(1,len(keys)+1)]
    costs=[q['matches']['Grid']['Tensor']['rebuild'] for d,q in panel_rows(doc,'state','single')]
    results.extend(['',f"The batched ratio {trend(ratio('common','batch'))} for charge and energy and {trend(ratio('dense','batch'))} for dense output. "
                    f"From {first}D to {last}D the bank width grew {factor(width[0],width[-1])} and training data grew {factor(training[0],training[-1])}. "
                    f"Rebuilding each frozen tensor model took {seq(map(val,costs))} seconds. The bank narrows the batched dense-output gap in the highest dimension. The first two dense intervals overlap. There is no demonstrated growth in a bank speed advantage for either output."])
    results[-1]=rename(results[-1])
    return results


def final_section(lines,log,proofs,runs,first):
    doc=read('checks/wide_matched.json')
    proof=proofs['wBench']
    answer=conclusion(doc,runs)


    timing_tables(lines,log,doc,proof,runs)
    costs(lines,log,doc,proof,runs)
    workload(lines,log,doc,proof,runs)
    gates=proof['gate']
    message=(f"Timing job {doc['job']} rejected all {gates['swap']['failed']:,} case swaps and {gates['shift']['failed']:,} time shifts. "
             f"The largest scaled replay gap was {gates['real']['max_gap']:.3g}. NumPy recomputed charge errors and field energy. "
             "SciPy and NumPy reconstructed bank samples from the position slices and velocity factors. Fixed-subset errors use raw reference samples. Full distribution norms rely on the job’s saved block sums.")
    nratios=sum(len(q['banks'])*sum(arm.startswith('Grid') for arm in q['matches']) for panels in doc['panels'].values() for q in panels.values())
    message+=f" A separate reduction of raw timing arrays and job errors reproduced {nratios} ratios and intervals across both bank rules, the full grid menu and each precision separately."
    message+=' The first replay stopped when the energy check tried to scale a decoded JSON list. Converting it to a NumPy array fixed the reader. No scores or tolerances changed.'
    lines.extend(['### Replay of the wider test','',message,''])
    log.extend(['',message,''])
    for dst,start in zip([lines,log],first):
        dst[start:]=[rename(s) for s in dst[start:]]
        dst[start+2:start+2]=['',qualification(doc),explain(doc,runs,proof),'']
        dst[2:2]=['## Earlier wide-family comparison','',*answer,'','## Original accuracy ladder','']



def precision(lines,log,doc,proof):
    rows=[]
    for mode in ('common','dense','state'):
        for regime in ('pairs','single','batch'):
            for d,q in panel_rows(doc,mode,regime):
                a=q['matches']['Grid64']
                key=a['key']
                z=q['points'][key]
                rows.append([LABEL[mode],UNIT[regime],d,cfg(proof['summary'][d]['entries'][key]),z['batch'],
                             val(z['ms']),pct(z['peak']),interval(a['Tensor']),amount(a['Tensor']['pay']),
                             amount(a['Tensor']['including_search'])])
    d=list(doc['panels'])[-1]
    panels=doc['panels'][d]
    def f64(k):return panels[k]['matches']['Grid64']['Tensor']
    text=(f"Allowing single precision matters. If the grids also have to use double precision, the {d}D batched ratio becomes {interval(f64('dense_batch'))} for dense output and {interval(f64('state_batch'))} for state. "
          f"The charge-and-energy ratio remains below unity at {interval(f64('common_batch'))}. At equal batch size the double-only dense ratio is {interval(f64('dense_pairs'))}. "
          "These are post hoc restrictions on the measured menu. The requested comparison permits both precisions wherever they pass.")
    lines.extend(['### Does precision change the conclusion?','',text,'',
                  'The last columns give tensor-bank payback queries against the double-only winner, using the two offline budgets defined below. A dash indicates no payback.'])
    table(lines,['Output','Run','Dimensions','Double grid / sides / steps','Batch','ms','Worst','Grid / Tensor','Rebuild','Search'],rows)
    log.extend(['',text,''])


def workload(lines,log,doc,proof,runs):
    lines+=['### Why a smaller state did not guarantee a speedup','']
    rows=[]
    for mode in ('common','dense'):
        for d,q in panel_rows(doc,mode,'batch'):
            p=int(d)//2
            a=runs['wBench']['bydim'][str(p)]['width']['Tensor']
            k=winner(q,'Grid')
            name,x,v,_=proof['summary'][d]['entries'][k]['spec']
            cells=(x*v)**p
            rows.append([LABEL[mode],d,amount(a['width']),name,amount(cells),factor(a['width'],cells)])
    table(lines,['Batched output','Dimensions','Bank coefficients','Grid solver','Grid cells','Cells / coefficients'],rows)
    text=('The bank compresses velocity, yet still evolves a full spatial grid times a product velocity basis. It applies dense matrices along each axis at every Runge–Kutta stage. The winning grids use local stencils or Fourier shifts and can run in single precision. The degree of compression alone does not predict elapsed time. '
          'A small fixed Sobol budget works here because the projected operators use marginal integrals. It gives no evidence that a general coupled phase-space quadrature would scale the same way. '
          'The test rejects the three specific interpolation baselines. It cannot exclude a better surrogate. The results describe a fixed output size and a short test cohort. They leave scaling with resolution, alternative time integration for the bank and late saturation open.')
    lines.extend([text,''])
    log.extend([text,''])


def rename(s):
    import re
    return re.sub(r'\bbank(s?)\b',r'product solver\1',s,flags=re.I).replace('product solver coefficients','Product coefficients')


def qualification(doc):
    a=doc['panels']['2']['state_single']
    steps=int(a['banks']['Tensor'].split('_')[4])*read('wide_config.json')['frames']
    return (f"**Historical comparison only.** Every ratio in this earlier study uses the product-basis Galerkin solver at an untuned {steps} RK4 steps in float64. The grids were tuned in float32 and float64 unless restricted to one precision. "
            "This solver advances a full position grid times a tensor product of per-axis learned velocity functions. It differs from the project’s small global bank. Both grid and product state counts can grow exponentially with dimension.")


def explain(doc,runs,proof):
    panels=doc['panels']['6']
    first=panels['state_batch']
    peak=first['points'][winner(first,'Grid')]['peak']
    margin=read('wide_config.json')['target']-peak
    gap=read('checks/wBench.json')['summary']['6']['quality']['space']
    def ratio(service):return interval(panels[service+'_pairs']['matches']['Grid']['Tensor'])
    count=[]
    for d,q in panel_rows(doc,'dense','batch'):
        v=winner(q,'Grid').split('_')
        count.append(int(v[1])**(int(d)//2)*int(v[2])**(int(d)//2))
    return (f"At equal batch size {panels['dense_pairs']['points'][winner(panels['dense_pairs'],'Grid')]['batch']} in 6D, grid time divided by product time was {ratio('common')} for charge and energy, {ratio('dense')} for dense output and {ratio('state')} for native state. "
            f"The dense winners had {seq(map(amount,count))} cells versus {seq(amount(v['width']['Tensor']['width']) for v in runs['wBench']['bydim'].values())} product unknowns. "
            f"The 6D maximum-batch native grid passed at {pct(peak)}, only {100*margin:.4g} percentage points below the threshold. The reference space gap of {pct(gap)} exceeds that margin. Eligibility is sensitive to reference uncertainty. "
            "Only the measured product configuration was slower throughout. No tuned-model conclusion follows.")
