"""Generated, paired nonlinear dimension comparison. All measurements from audited records."""
from pathlib import Path
from report import pct,table,read,emit
from match_warm import BANKS,COSTS,SCOPES

FITS={2:'sFit1',4:'sFit2',6:'sWide3'}
LABELS=dict(FFT='Spectral',Delta='Delta',Real='Real',Rank='Rank',RankHi='Higher rank',Lin='Linear')
TITLES=dict(solve='Final state',dense='Four dense outputs')


def join(values):
    return ' → '.join(map(str,values))


def ms(x): return f'{x:.4g}'


def interval(match,bank='Tensor'):
    z=match[bank]
    if z['ratio'] is None: return '—'
    lo,hi=z['ci']
    if f'{lo:.3g}'==f'{hi:.3g}':
        return f"{z['ratio']:.4g}× [{lo:.4g}, {hi:.4g}]"
    return f"{z['ratio']:.3g}× [{lo:.3g}, {hi:.3g}]"


def trajectory(panels,n,cost):
    rows=panels[n].values()
    ratio=[p['matches'][cost]['Any_all']['Tensor']['ratio'] for p in rows]
    if None in ratio: return 'an incomplete match'
    return join(f'{x:.3g}×' for x in ratio)


def answer(doc):
    panels=doc['panels']
    n=max(panels,key=int)
    groups=panels[n]
    ds=join(groups)
    all_panels=[p for panel in panels.values() for p in panel.values()]
    assert all(p['quality']['pass'] for p in all_panels)
    peak={name:max(p['cells'][p['banks'][name]]['worst'] for p in all_panels) for name in BANKS}
    return (('**Provisional until the largest side is replayed.** ' if int(n)<read('checks/sCap.json')['summary']['side'] else '')+f"For the {sum(p['cases'] for p in groups.values())} fresh nonlinear counterstream cases, each at {len(panels)} output sizes, worst errors were {pct(peak['Tensor'])} with tensor quadrature and {pct(peak['Sparse'])} with Sobol sampling. "
            f"At {n} points per axis, moving through {ds} dimensions, the cheapest qualifying grid solver took "
            f"{trajectory(panels,n,'solve')} the tensor bank time for the final state and {trajectory(panels,n,'dense')} for dense output. "
            f"The minimum final share in new nonzero modes was {pct(min(p['quality']['coupling'] for p in all_panels))}. "
            f"Even the most accurate linearized configuration had at least {pct(min(p['quality']['lin'] for p in all_panels))} worst-case error.")


def training(lines,log,proofs,runs):
    initial=proofs['sFit3']['summary']
    larger=proofs['sDeep3']['summary']
    a=runs['sFit3']
    q=initial['choice']['Tensor']
    cap=proofs['sCap']['summary']
    n=cap['side']
    next_n=min(int(i) for i in cap['peaks'] if int(i)>n)
    eq=runs['sPilot']
    box=read('report_config.json')['warm']
    lines+=['','## Coupled nonlinear counterstreams','',
            'The initial distribution has two warm beams along each velocity axis. The modulation contains each coordinate wave, a doubled first wave and sums of adjacent waves. The wave amplitudes $A_q$, phases and time horizon follow the same rule in each dimension. Adding directions spreads the fixed amplitude over more modes. Each test varies only amplitude and wave number. This is a narrow transient, with no claim about late saturation.','',
            r'$$ F(v)=\prod_i H(v_i),\qquad f(0,x,v)=F(v)\left[1+a\,\Re\sum_q A_q e^{i q\cdot x}\right]. $$','',
            f"The amplitude range is {box['a']}, the wave number range is {box['k']} and the horizon is {eq['T']}. "
            "The doubled wave has a different magnitude. Adjacent sums point across coordinates. The electric field acts on the evolving perturbation in the bank as well as the grid solvers. We retain the full quadratic term. Each dimension gets its own position and velocity factors, trained on fields from that dimension.",'',
            r'$$ \dot c = (K L + J/K)c + H_{\rm quad}(c,c)/K . $$','',
            'Here $c$ denotes the time-dependent coefficients, $K$ the wave number, $L$ streaming and $J$ the field force on the equilibrium. Tests integrate the equation against smooth learned products. All integration is offline. The forward solve evaluates the stored linear and quadratic coefficients.','',
            '### What had to grow','']
    verifier=read('narrow_verifier.json')
    old=read('checks/warm.json')['panels'][str(n)]
    rows=[]
    for i,(d,name) in enumerate(FITS.items()):
        z=proofs[name]['summary']
        info=z['training']
        r=runs[name]
        B,S=[z['choice'][k] for k in BANKS]
        rows.append([d,' × '.join(map(str,verifier['ranks'][i])),verifier['offline_seconds'][i],' × '.join(map(str,r['mesh'])),f"{info['values']:,}",f"{info['values']*8/1e9:.5g}",
            f"{info['codes']:,}",ms(info['data_seconds']),ms(info['fit_seconds']),ms(r['search_seconds']),
            f"{B['width']} / {S['width']}",f"{B['nodes']:,}",f"{S['nodes']:,}",f"{box['support']**(d//2):,}"])
    table(lines,['Dimensions','Factor ranks x, v','Offline s ≈','Train sides x, v','Training values','GB f64','Stored codes','Data s','Fit s','Search s','Widths tensor / Sobol','Tensor sites','Sobol visits','Field sites'],rows)
    v=verifier
    correction=(f"The independent verifier fitted an affine lookup in amplitude and wave number to {v['development']} development cases. It performs no time integration. "
                f"On the same sealed cases its worst errors were {join(format(x,'.3%') for x in v['lookup'])}, versus "
                f"{join(format(z['cells'][z['banks']['Tensor']]['worst'],'.3%') for z in old.values())} for the bank at side {n}. "
                "The table matches or beats the solver throughout. We withdraw the inference about algorithmic scaling from this family.")
    cost=(f"Approximate offline seconds include data, fitting and search. The verifier estimated payback in the highest dimension at about {v['payback']:,} native-state queries, "
          f"or {v['all_fits']:,} counting all three fits. These are approximate cross-hardware estimates, excluding dense outputs. "
          "There is no payback established against the lookup.")
    caution=(f"GPU dispatch dominates the roughly {old['2']['cells'][old['2']['banks']['Tensor']]['solve'][0]:.2f} ms bank solve and lower-dimensional grid calls. "
             f"The independent CPU JIT march took {v['cpu_ms']} ms. The lower-dimensional ratios are overhead measurements. The output sides are replicate allocations for solve-only because the side never enters the march at fixed source settings. The menu includes each native mesh. "
             f"The highest-dimensional result is about {v['menu'][0]}–{v['menu'][1]}× on this menu, about {v['estimate']}× with a {v['steps']}-step comparator, float32 untested. "
             f"The latter estimate uses the verifier’s final-only error of {pct(v['final_error'])}. The native states differ and no common downstream quantity was timed. "
             f"Nonlinearity weakens with dimension as the initial amplitude is spread over more waves. The lowest worst linear errors fall through {join(format(z['quality']['lin'],'.0%') for z in old.values())}. "
             "The [verifier’s supplied values](narrow_verifier.json) are external evidence, separate from the runs replayed here.")
    for line in (correction,cost,caution):
        lines.extend([line,''])
        log.extend(['',line])
    r=runs['sFit1']
    lines.extend([f"Each fit used {len(r['train'])} cases and {r['training']['frames']} full fields. Data counts the original scalar values before compression. "
                  "Data and fit times measure generation and learning in separate A100 jobs per dimension. Search seconds include assembling and testing the candidate equations, excluding development reference generation. These are individual training costs. We make no speed comparison across those allocations.",
                  f"At each architecture, choose the smallest passing even width and then the smallest passing rule at that width on {len(r['params'])} development cases. "
                  "The tensor rule integrates all position and velocity axes by products. Sobol visits count repeated draws, with importance weighting in velocity. "
                  f"The Sobol cap is {max(r['sparse']):,} visits at every dimension. The auxiliary field and velocity tables still have {box['support']} points per axis. "
                  "Sparse sampling of the integrals does not remove the exponential support tables, training fields or dense output."])
    s=proofs['sWide3']['summary']
    text=(f"The first {a['d']*2}D model failed on development. Its minimum projection error at width {max(a['width'])} was {pct(initial['floors'][str(max(a['width']))])}, "
          f"and its best tensor rollout gave {pct(q['peak'])}. Spatial compression discarded {pct(initial['spatial_loss'])} of normalized training energy versus "
          f"{pct(initial['velocity_loss'])} in subsequent velocity compression. Increasing spatial directions from {box['initial_cap']} to {runs['sWide3']['caps'][0]} "
          f"at fixed velocity rank {runs['sWide3']['caps'][1]} brought the selected tensor rollout to {pct(s['choice']['Tensor']['peak'])} at width {s['choice']['Tensor']['width']}. "
          f"The larger alternative with velocity rank {runs['sDeep3']['caps'][1]} also passed development with width {larger['choice']['Sparse']['width']} and {larger['choice']['Sparse']['nodes']:,} Sobol visits. "
          "The preregistered rule kept the smaller passing factor space. The width and site choices are conditional on this architecture.")
    log+=['',text]
    lines.extend(['',text,'','The development sweep and each measured solver setting are in the [nonlinear menu](WARM-MENU.md).',''])
    memory=(f"On the H200 the largest common even side was {n}. The four-frame protocol budgeted {cap['limit']/1e9:.2f} GB after reserving workspace. "
            f"XLA estimated {cap['peaks'][str(n)]/1e9:.2f} GB at side {n} and {cap['peaks'][str(next_n)]/1e9:.2f} GB at {next_n}. "
            f"All native planning arms ran at {n} on open cases. Streaming individual frames could change this limit.")
    lines.append(memory)
    log+=['',memory]


def menu(doc,proofs,runs):
    text=['# Nonlinear solver and development menus','',
          'All rows come from checked archived data. The training and development sweeps precede the sealed test runs. Blank selections mean that the tested menu has no passing configuration for this service.','',
          '## Architecture and node sensitivity','']
    rows=[]
    fits=['sFit1','sFit2','sFit3','sWide3','sDeep3']
    for tag in fits:
        r=runs[tag]
        z=proofs[tag]['summary']
        train=z['training']
        for arm in BANKS:
            best=z['choice'][arm]
            width=best['width']
            rows.append([tag,r['job_id'],r['d']*2,arm,ms(train['data_seconds']+train['fit_seconds']),ms(r['search_seconds']),
                         pct(z['floors'][str(max(r['width']))]),width,pct(z['floors'][str(width)]),f"{best['nodes']:,}",pct(best['peak']),
                         'selected' if tag in FITS.values() else 'superseded' if best['passed'] else 'failed'])
    table(text,['Run','Job','Dimensions','Rule','Data + fit s','Search s','Largest-width floor','Width','Floor','Sites','Dev worst','Status'],rows)
    text+=['Data generation, fit and search were shared across the rules in each row pair. The floor is the best possible projection within the learned basis at that width. The following rows give the best development error at each quadrature budget over the width menu. Width selection is lexicographic, first width then count.','']
    for tag in fits:
        r=runs[tag]
        z=proofs[tag]['summary']
        rows=[]
        for method,budgets in z['table'].items():
            for entry in budgets:
                b=entry['b']
                nodes=b**(2*r['d']) if method=='Tensor' else b
                scores=[(max(map(max,v)),int(k.split('_')[1])) for k,v in r['trials'].items()
                        if k.startswith(method+'_') and k.endswith('_'+str(b)) and v is not None]
                e,w=min(scores,default=(None,None))
                assert e is None or abs(e-entry['best'])<=1e-8*max(1,e)
                passing=[q for err,q in scores if err<=doc['target']]
                rows.append([method,b,f'{nodes:,}',w if w else '—',pct(e) if e else '—',min(passing,default='—')])
        text+=['### '+tag,'']
        table(text,['Rule','Side or visits','Sites','Best width','Best worst error','First passing width'],rows)
    text+=['## Sealed test comparisons','',
           'The key gives the method, position side, velocity side and steps. The linear method stores only driven spatial modes. Zero sides denote dimensions without a state mesh. Each method gets the same applicable step and grid choices. The main report defines eligibility, stage clocks and intervals.','']
    for n,panel in doc['panels'].items():
        for d,z in panel.items():
            text+=[f'### {d} dimensions at side {n}','']
            rows=[]
            for cost in COSTS:
                for arm in ['Any']+z['methods']:
                    for scope in SCOPES:
                        m=z['matches'][cost].get(arm+'_'+scope)
                        if m is None: continue
                        best=m['key']
                        c=z['cells'][best or m['least_error']]
                        rows.append([cost,arm,scope,best or '—',ms(c[cost][0]) if best else '—',pct(c['worst']),
                                    *[interval(m,k) for k in BANKS],*[(m[k]['misses']) for k in BANKS]])
            table(text,['Service','Arm','Scope','Winner','ms','Worst or lowest miss','Ratio vs tensor','Ratio vs Sobol','Invalid draws tensor','Invalid draws Sobol'],rows)
            rows=[]
            for key,c in z['cells'].items():
                rows.append([key,c['source'],pct(c['median']),pct(c['worst']),pct(c['full']),c['misses'],
                             *list(map(ms,c['solve'][:3])),*list(map(ms,c['dense'])),c['solveslow'],c['denseslow']])
            table(text,['Configuration','Source','Median','Worst','Full','Misses','Final ms','Init','Step','Dense ms','Init','Step','Output','Slow final','Slow dense'],rows)
    text+=['## Glossary','',
           'Final ends at the last coefficient vector or source state. Dense includes all requested output fields. Init, Step and Output are component medians in milliseconds. Slow counts repetitions over three times the case median. Full uses the full distribution as denominator. Misses count cases above threshold.',
           'Scope is all source grids, native only, coarse only, or the smallest passing coarse source with ties broken by time. A transfer source exceeds the requested side in at least one coordinate. Invalid draws count bootstrap samples without a match. See the [report](REPORT.md) for method names.']
    emit('WARM-MENU.md',text)


def detail(doc,lines,log,runs):
    panels=doc['panels']
    nmax=max(panels,key=int)
    first=next(iter(panels[nmax].values()))
    cfg=runs['sRace'+nmax]
    reg=read('report_config.json')['warm']
    lines+=['','### How much energy moves into new modes?','',
            r'Use the sum of squared perturbations over all positions and velocities. At final time subtract the energy at both signs of every driven spatial wavevector and the spatial mean. Divide the remainder by the total perturbation energy. The gate is '
            f"{pct(reg['min_coupling'])} in every case. Mixed tracks the sum of the first and last driven waves. "
            'The spatial mean is a separate nonlinear response. The linearized solver evolves the full velocity profile for each driven mode. It cannot generate the new frequencies.','']
    def bounds(vals):
        return f'{pct(min(vals))}–{pct(max(vals))}'
    rows=[]
    for d,z in panels[nmax].items():
        q=z['quality']
        ref=cfg['reference'][str(int(d)//2)]
        fine=cfg['fine'][str(int(d)//2)]
        rows.append([d,' × '.join(map(str,ref[:2])),' × '.join(map(str,fine)),pct(q['fine']),pct(q['time']),
                     *[bounds([x[i] for x in z['modes']]) for i in [2,1,3]],pct(q['lin'])])
    table(lines,['Dimensions','Reference x, v','Fine x, v','Space gap','Time estimate','New nonzero modes','Mean','Mixed','Best linear worst'],rows)
    lines+=[f"The table uses the side-{nmax} allocation. All allocations regenerate the same references. The space gap compares the reference with a finer solve. The time estimate uses the difference at half the step count divided by three. All checks were below {pct(reg['max_spatial'])} in space and {pct(reg['max_temporal'])} in time. The target is relative to the registered numerical reference. The uncertainty in that reference matters near the threshold.",
            '', '### Final state and dense output','',
            f"Each panel pairs {first['cases']} fresh cases with all methods on one H200 at fixed requested side. Sides reuse the cases. Choose the lowest median time subject to every case meeting {pct(doc['target'])} at each of the {cfg['frames']} positive times. Final-state error must also pass. "
            f"Each method gets the same applicable source grids and step counts {cfg['steps']}. The grid winner can differ across the two services. Output sides smaller than a source still count the transfer. "
            "All matches are within the measured menu. The raw clocks in different allocations are unsuitable for direct comparison. The target is a common ceiling. The achieved errors differ.",
            '', 'Final state includes initialization and evolution. It stops before any reconstruction. That invocation is decoded outside the timer to check accuracy. The dense service initializes and advances again, delivering all fields. The bank uses cached basis factors on the requested grid. Grid methods use cached transfer matrices. These are synchronized warm device timings. Init, Step and Decode or Transfer split the dense service in milliseconds. Separate stage medians can differ slightly in sum from the total median.',
            '', f"The primary ratio divides grid time by the tensor bank time. Brackets give paired case-bootstrap percentile intervals with reselection, {doc['B']:,} draws and seed {doc['seed']}. These small samples do not capture hardware variability. The [full menu](WARM-MENU.md) includes both rules, all source and step choices, native and coarse matches, missed draws, full-distribution errors and outliers.",'']
    rows=[]
    for n,panel in panels.items():
        for d,z in panel.items():
            for rule,key in z['banks'].items():
                c=z['cells'][key]
                rows.append([n,d,rule,pct(c['median']),pct(c['worst']),ms(c['solve'][0]),
                             *[ms(x) for x in c['dense'][1:]],ms(c['dense'][0]),
                             *[interval(z['matches'][cost]['Any_all'],rule) for cost in COSTS]])
    table(lines,['Side','Dimensions','Bank','Median','Worst','Final ms','Init','Step','Decode','Dense ms','Final ratio','Dense ratio'],rows)
    rows=[]
    for n,panel in panels.items():
        for d,z in panel.items():
            outputs=[n,d]
            for cost in COSTS:
                m=z['matches'][cost]['Any_all']
                k=m['key']
                c=z['cells'][k]
                outputs+=[k,ms(c[cost][0]),pct(c['worst'])]
                if cost=='dense': outputs+=[ms(x) for x in c[cost][1:]]
            rows.append(outputs)
    table(lines,['Side','Dimensions','Final winner','Final ms','Worst','Dense winner','Dense ms','Worst','Init','Step','Transfer'],rows)
    lines+=['Each key gives the method, position side, velocity side and number of steps. FFT is spectral Strang splitting, Delta evolves the perturbation with the equilibrium shift, and Real moves the distribution by a direct stencil. Rank projects the perturbation onto a separated position and velocity representation after each step. '
            f"It uses rank capped at {cfg['rank']}, with RankHi capped at {cfg['rank_hi']} on the largest dimension. Both reconstruct before each update. Their costs include dense transport and recompression. An optimized dynamical low-rank solver remains untested.",'']
    for n,panel in reversed(list(panels.items())):
        lines+=[f'#### {n} points per axis','',f'![Paired times and worst errors at side {n}](figures/warm-{n}.png)','']
        rows=[]
        for d,z in panel.items():
            for method in z['methods']:
                def cell(cost):
                    m=z['matches'][cost][method+'_all']
                    k=m['key']
                    c=z['cells'][k or m['least_error']]
                    return [k or 'miss',ms(c[cost][0]) if k else '—',pct(c['worst']),interval(m)]
                rows.append([d,method,*cell('solve'),*cell('dense')])
        table(lines,['Dimensions','Solver','Final choice','ms','Worst','Final ratio','Dense choice','ms','Worst','Dense ratio'],rows)
        lines+=['For a miss, the error column gives the smallest observed worst error. There is no equal-accuracy ratio for that arm.','']
    lines+=['### Does the ratio grow?','']
    lines+=['The following sequences hold the output side fixed and increase phase-space dimension. Each solver is allowed to use its own cheapest passing mesh.']
    for n,panel in panels.items():
        statement=f"At side {n}, final-state ratios were {trajectory(panels,n,'solve')} and dense ratios were {trajectory(panels,n,'dense')}."
        lines.extend(['',statement])
        log.extend(['',statement])
    g=panels[nmax]
    rows=[]
    for d,z in g.items():
        c=z['cells'][z['banks']['Tensor']]
        ff=z['cells'][z['matches']['solve']['Any_all']['key']]
        gg=z['cells'][z['matches']['dense']['Any_all']['key']]
        rows.append([d,ms(c['solve'][0]),ms(c['dense'][3]),ms(c['dense'][0]),ms(ff['solve'][0]),ms(gg['dense'][0])])
    lines+=['',f"At side {nmax} the primary tensor bank and the fastest qualifying grid took the following times in milliseconds. Errors for every entry appear in the paired tables above."]
    table(lines,['Dimensions','Bank final','Bank decode','Bank dense','Grid final','Grid dense'],rows)
    log+=['',f"Side {nmax}, tensor bank and fastest qualifying grid, in ms."]
    table(log,['Dimensions','Bank final','Bank decode','Bank dense','Grid final','Grid dense'],rows)


def section(lines,log,proofs,runs):
    training(lines,log,proofs,runs)
    if Path('checks/warm.json').exists():
        doc=read('checks/warm.json')
        menu(doc,proofs,runs)
        detail(doc,lines,log,runs)
        inference(doc,lines,log,proofs)
    else:
        menu(dict(panels={},target=read('report_config.json')['target']),proofs,runs)
        lines+=['','**Provisional.** Training and development are complete. Paired test measurements are pending.']


def inference(doc,lines,log,proofs):
    panels=doc['panels']
    n=max(panels,key=int)
    groups=panels[n]
    last=groups[max(groups,key=int)]
    census=read('checks/warm_selection.json')
    info=census[n][max(groups,key=int)]
    verified=sum(z['checks'] for q in census.values() for z in q.values())
    lines+=['','#### How sensitive is the trend to case selection?','',
            f"A second, descriptive check recomputed {verified:,} ratio and interval records from raw repetitions using scalar medians. "
            f"It enumerated {info['ordered']} ordered resamples ({info['multisets']} distinct case multisets) in each panel. "
            "The table shows the entire observed range over those draws for the primary ratio. It can flag sensitivity to individual cases. It cannot predict how new parameters or GPU allocations would behave.",'']
    rows=[]
    for side,series in census.items():
        for service in COSTS:
            bounds=[r['bounds'][service+'Tensor'] for r in series.values()]
            clear=all(a[1]<b[0] for a,b in zip(bounds,bounds[1:]))
            rr=[p['matches'][service]['Any_all']['Tensor']['ratio'] for p in panels[side].values()]
            rise=all(a<b for a,b in zip(rr,rr[1:]))
            rows.append([side,TITLES[service],*[f'{a:.3g}–{b:.3g}×' for a,b in bounds],
                         'yes' if rise else 'no','yes' if clear else 'no'])
    table(lines,['Side','Service',*[d+'D' for d in groups],'Medians rise throughout','Ordered even at extremes'],rows)
    def pattern(service):
        good=[row[0] for row in rows if row[1]==TITLES[service] and row[-2]=='yes']
        return 'every side' if len(good)==len(panels) else 'sides '+', '.join(good) if good else 'no side'
    b=last['cells'][last['banks']['Tensor']]
    q=last['matches']['dense']['Any_all']
    g=last['cells'][q['key']]
    claim=(f"With the shared {pct(doc['target'])} ceiling, the median grid-to-bank ratio rose at both dimension increases for the final state at {pattern('solve')} and for dense output at {pattern('dense')}. "
           f"At {n} points per axis in {max(groups,key=int)}D, the bank spent {ms(b['dense'][3])} of {ms(b['dense'][0])} ms on decoding. "
           f"The dense grid winner spent {ms(g['dense'][3])} of {ms(g['dense'][0])} ms transferring fields. "
           "A final-state comparison answers a different question from the cost to return every grid value.")
    prev=groups[sorted(groups,key=int)[-2]]
    dense4=prev['matches']['dense']['Any_all']['Tensor']
    dense6=q['Tensor']
    split=(f"At the largest side the dense median fell from {dense4['ratio']:.3g}× to {dense6['ratio']:.3g}× between the last two dimensions. "
           f"Resampling ranges overlap. The final-state ratio in the largest dimension was {interval(last['matches']['solve']['Any_all'])}, "
           f"compared with {interval(q)} for dense output. The grid evolved {g['points']:,} source values to deliver {int(n)**int(max(groups,key=int)):,} values per field. "
           "Spectral and Delta times were effectively tied there. The lower-dimensional final-state differences are fractions of a millisecond and include dispatch overhead.")
    trained=[proofs[tag]['summary'] for tag in FITS.values()]
    seq=lambda key:join(f"{v['choice'][key]['nodes']:,}" for v in trained)
    law=(f"Selected widths were {join(v['choice']['Tensor']['width'] for v in trained)}. "
         f"Offline integration used {seq('Tensor')} tensor sites or {seq('Sparse')} Sobol visits. "
         f"Training used {join(format(v['training']['values'],',') for v in trained)} scalar values. "
         "These timings cannot support a dimension claim or establish linear sample growth. "
         "Each rule was chosen once per dimension and reused at every output side. No sample count versus output resolution was fitted. "
         "The auxiliary tables and full training grids still grow by products. A native grid and a dense output each contain $n^d$ entries, but the winning grid may evolve many fewer entries. "
         "These short runs with fixed phases cannot determine an asymptotic law.")
    replay=(f"Each sealed job passed the reference and coupling gates. The replay rebuilt the nonlinear coefficient trajectory with NumPy, reconstructed raw samples, rescored the full fields using saved reference projections and norm blocks, checked the separate final-state invocations and rejected time shifts and case swaps. "
            "Grid transfer checks use a second sample of the timed source state produced on the job. The replay does not recompute the reference solution. "
            "Large archives have SHA256 entries and lossless XZ copies. The reproduction script verifies those copies and restores missing originals before checking the runs.")
    for text in (claim,split,law,replay):
        lines.extend(['',text])
        log.extend(['',text])
