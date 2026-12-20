"""Fresh-cohort summary and complete S1 audit tables."""
import numpy as np
from report import table,emit,read,pct
from report_three import num,ratio,sec,seq,L

def stage(p,q):
    _,u,v,l,_=q['spec']
    return 2*p*u*v*l**p,p*u*v*(u+2*v)

def clock(q):
    return f"{sec(q['ms'])} ({q['batch']})" if q else '—'

def interval(q):return ratio(dict(q,omitted=0)) if q and 'ratio' in q else '—'

def test_tag(label):
    return 'yRT'+label[1:] if label.startswith('R') else 'yT'+label

def output(lines,log,proofs,runs):
    doc=read('checks/sites_stats.json')
    cells=doc['cells']
    freeze=read('checks/sites_freeze.json')
    intro=['## Position sampling on fresh cases','']
    row=[];details=[];controls=[];sweep=[];failed=[]
    appendix=['# Position sampling records','',
              'These are the archived configuration records for the fresh-cohort experiment. The [report](REPORT.md) defines errors, methods and cost. The tables include settings that miss the ceiling.','']
    for label,services in cells.items():
        repeat=label.startswith('R')
        f=read('checks/sites_repeat.json')[label[1:]] if repeat else freeze[label]
        dev=runs[f['tag']]
        r=runs[test_tag(label)]
        z=services['dense']
        p,n=r['p'],r['n']
        x,v=r['mesh']
        dims=[f'{2*p}R' if repeat else 2*p,n]
        cap=z['0']
        peak=lambda d,k:max(max(a[k]) for a in d['quality'])
        controls.append([*dims,f"{x} × {v}",' × '.join(map(str,r['reference'])),pct(peak(r,'space')),pct(peak(r,'time')),
                          sec(dev['elapsed']),sec(r['cost']['full']),len(r['omitted'])])
        for kind in ('Grid','Full','Sample','POD'):
            a=z['1'].get(kind)
            b=cap.get(kind)
            if not b:
                if kind=='POD' and p==3:continue
                candidates=[t for t in r['times'].values() if t['spec'][0]==kind and t['mode']=='dense']
                if candidates:
                    failed.append([*dims,kind,'Test',pct(min(t['peak'] for t in candidates))])
                    b=min(candidates,key=lambda t:t['ms']).copy()
                    a=min((t for t in candidates if t['batch']==1),key=lambda t:t['ms'],default=None)
                    b['setup']=r['cost']['pod' if kind=='POD' else 'full']+r['build'][kind]
                else:
                    q=[t['peak'] for k,t in dev['screen'].items() if k.startswith(kind+'_') and t['peak']]
                    if q:failed.append([*dims,kind,'Development',pct(min(q))])
                    continue
            _,u,m,l,*_=b['spec']
            if kind=='Grid':
                cells0=(u*m)**p
                sz=num(cells0);sites='—';work='—';cost='—'
            else:
                w,h=stage(p,b)
                sz=f"{num(u*m)} ({u} × {m})" if kind!='POD' else num(r['pod_rank'])
                sites=f"{num(l**p)}/{num(x**p)}"
                if kind=='POD':h+=2*r['pod_rank']*u*m
                work=f"{num(w)} / {num(w+h)}"
                cost=sec(b['setup'])
            row.append([*dims,(kind if 'ratio' in b else kind+' MISS') if kind!='Grid' else b['spec'][0],sz,sites,work,
                        f"{pct(b['med'])} / {pct(b['peak'])}",clock(a),interval(a),clock(b),interval(b),cost,num(b['pay']) if b.get('pay') else '—'])
        for mode,sets in services.items():
            for kind in ['Grid','Full','Sample','POD','Real','FFT','Delta','FFT4','Delta4']:
                best=sets['0'].get(kind)
                if not best:continue
                single=sets['1'].get(kind)
                details.append([*dims,L[mode],kind,*[sec(sets[str(B)][kind]['ms']) if kind in sets[str(B)] else '—' for B in [1,2,8,64]],
                                best['batch'],pct(best['med']),pct(best['peak']),interval(single),interval(best),num(best['pay']) if best.get('pay') else '—'])
        for k in ['Full','Sample','POD']:
            result=[(spec,count) for spec,count in f['picks'] if spec[0]==k]
            if not result:continue
            s0=result[0][0]
            label0='_'.join(map(str,[*s0[:3],s0[3]-1,64,16]))
            screen=runs[freeze[label[1:]]['tag']]['screen'] if repeat and k=='POD' else dev['screen']
            before=screen.get(label0)
            passes=[screen['_'.join(map(str,[*a,c]))]['peak'] for a,c in result]
            sweep.append([*dims,k,' × '.join(map(str,s0[1:3])),s0[3],pct(before['peak']) if before and before['peak'] else '—',
                          ' / '.join(f"{a[-1]}b {c}" for a,c in result),pct(max(passes))])
        appendix.extend([f'## {dims[0]} dimensions at side {n}','',
                         f"Development job {dev['job_id']} and test job {r['job_id']}. The committed [selection](checks/sites_freeze.json) or [separate repeat](checks/sites_repeat.json) links the training and development record to the timed settings.",''])
        table(appendix,['Development setting','Cases reached','Worst observed','Pass'],
              [[k,t['count'],pct(t['peak']) if t['peak'] is not None else 'Nonfinite',t['ok']] for k,t in dev['screen'].items()])
        table(appendix,['Test setting','ms per query','Median','Worst','Above threshold','Slow calls'],
              [[k,sec(t['ms']),pct(t['med']),pct(t['peak']),t['misses'],int(np.sum(np.asarray(t['timing'])>3*np.median(t['timing'])))] for k,t in r['times'].items()])
        if r['omitted']:table(appendix,['Omission','Memory gate','Bytes'],[[k,*x] for k,x in r['omitted'].items()])
    intro.extend(answer(cells,runs))
    configs=sum(len(runs[test_tag(k)]['times']) for k in cells)
    comparisons=sum(int(name!='Grid' and 'ratio' in v) for services in cells.values() for z in services.values() for panel in z.values() for name,v in panel.items())
    intro.extend([f"The complete sweep contains {num(configs)} timed settings. An independent reduction of clock arrays reproduced {num(comparisons)} ratios and timing intervals. Every match uses a shared ceiling. Actual errors differ between methods.",''])
    intro+=['![Speed and position samples](figures/sites.png)','',
            '### Complete distribution at every output','',
            'R labels the separate replication. MISS gives the fastest observed failing time for context. It receives no matched speedup. The grid row names the fastest qualifying grid by throughput. Its size counts source cells. Reduced sizes give position × velocity ranks or the number of POD modes. Sites count online nonlinear quadrature points over all training positions. Work shows site contractions and then principal matrix products including those contractions, in multiply-accumulates per RK stage. POD work includes both basis transformations described below. Errors describe the throughput winner. Clocks are milliseconds per query with batch size in parentheses. Each speed ratio uses the fastest eligible grid in its own column. Above unity favors the row. A dash in payback means no positive savings or no fit.','']
    table(intro,['Dim','Side','Solver','Size','Sites','Site / total work','Median / worst','Latency','Grid / row','Throughput ms','Grid / row','Fit s','Payback'],row)
    intro.extend(['[All settings, missed targets and memory exclusions](SITES-MENU.md)',''])
    if failed:
        intro+=['For a failure the table shows the best observed maximum on the failed step of the study. Early development stops give only a lower bound.','']
        table(intro,['Dim','Side','Model','Stage','Observed miss'],failed)
    intro.extend(scaling({k:v for k,v in cells.items() if not k.startswith("R")},runs))
    intro.extend(methods(r,doc,runs,proofs))
    table(intro,['Dim','Side','Train','Reference','Space gap','Time gap','Development s','Fit s','Memory skips'],controls)
    intro+=['The previous side is the next smaller integer quadrature side at the screening step count. A blank means no smaller site rule was needed for this row. The last column gives the worst across selected precisions and outputs on development.','']
    table(intro,['Dim','Side','Method','Support','Site side','Previous error','Bits and steps per interval','Dev worst'],sweep)
    intro.extend(['### Query cost versus batch size','',
                  'The best eligible time per query in milliseconds is shown for each batch. Accuracy, throughput ratio and payback refer to the fastest batch. Single ratios use the fastest single-query configuration. Native state latency excludes decoding. Charge and energy and the distribution include output at every requested time.',''])
    table(intro,['Dim','Side','Output','Method','1','2','8','64','Best batch','Median','Worst','Single ratio','Throughput ratio','Payback'],details)
    glossary=['- Site means a position used to evaluate the force coupling. Full uses all training sites. Sample uses a uniform off-mesh rule. POD evolves one coefficient per full phase-space function.',
              '- A development identifier lists model, ranks or source sides, sampled side for reduced models, precision in bits and steps per interval. A timed identifier adds service and batch. Slow calls exceed three times the setting median. A memory exclusion records an estimate or compiled allocation size.',
              '- Common returns density and field energy. State returns the native final state. Dense returns the distribution. The error is a relative discrepancy over the output times. A miss is any case exceeding the target.']
    appendix.extend(['## Glossary','',*glossary])
    emit('SITES-MENU.md',appendix)
    lines[2:2]=intro
    log[2:2]=intro[:intro.index('### Query cost versus batch size')]

def methods(r,doc,runs,proofs):
    count=len(r['params'])
    z=[a for k,a in proofs.items() if k.startswith('y')]
    quality=max(max(max(v['space']),max(v['time'])) for k,b in runs.items() if k.startswith('y') for v in b['quality'])
    largest=max(b['n'] for k,b in runs.items() if k.startswith('y') and b['p']==3)
    return ['### What was frozen and checked','',
        f"In the primary study each dimension has {count} fresh cases. The same cases recur at every side. Training and development each used {count} cases for the factor models. We kept the earlier nonlinear beam family and horizon $T={r['T']}$. We froze ranks, quadrature sides, admissible grids and precision-specific steps before drawing the cohort. Only training data entered the fits. The largest refinement gap in the checked subset was {pct(quality)}. The refinement checks use the first {len(r['quality'])} cases per panel. They are sensitivity checks with no guaranteed error bound.",'',
        'For the primary study, a case passes development only when every distribution, charge and energy error meets the 0.8% ceiling. The grid search uses the same finite source list for each method, screening until two pass, testing their smaller neighbours and retaining the two smallest passes. Each reduced model takes the first passing rank pair in its registered menu. We scan every smaller quadrature side at that rank, then bisect steps for every method, including both precisions. These are discrete menu minima. Faster untested grids or rank pairs could exist. Each test service requires all cases at or below 1%. A failed service is excluded even if the median passes. Timings use the fastest passing frozen candidate separately for each service, with the same development protocol across services.','',
        r'The factor state is a matrix with $r$ position and $m$ velocity directions. The position functions $X$ and Poisson response $G$ are interpolated onto $S$ equally spaced sites in all $p$ position dimensions. We integrate the equilibrium forcing with precomputed $X^T G$. Only the nonlinear force needs samples. Its two tall matrix products cost $2pSrm$. Streaming and the velocity projection contribute $prm(r+2m)$ more. These are work proxies, excluding vector operations, projection of initial data and reconstruction. A tensor rule still multiplies its side count across axes.','',
        'In the separate 4D repeat, the two factor variants use the stricter margin and expanded development set recorded above. The grid and POD settings carry over unchanged from the primary development freeze and run again on the new cohort.',
        'The sampled POD surrogate also uses this nonlinear rule. It expands and projects the coefficient vector in the larger support at each stage. Multiply the number of POD modes by twice the support size for the extra work. The earlier failed trajectory and expensive fit motivated the registered exclusion in the highest dimension.','',
        f"All clocks use {r['gpu']}. Each comparison uses a single allocation. The reference solution uses fourth-order composition in double precision. For the largest 6D side ({largest}), cached transferred perturbations use single precision after a round-trip check. The score accumulates in double. Development timing includes references and search. Offline fit covers data generation, factorization, operators and first construction for that row. Payback divides this cost by the per-query throughput saving in that allocation, excluding selection. It is an estimate for repeat use.",'',
        f"Take the median synchronized time per query across repetitions and then groups. When a batch exceeds the cohort size, it cycles through the same cases. Hardware limits and conservative work-buffer allowances exclude some sizes. Intervals give central 95% ranges over {doc['B']:,} bootstrap draws with seed {doc['seed']}. Resample groups through shared case indices and resample timing repetitions, repeating the minimum over eligible settings and batches. With a single group the interval covers timing noise alone. Neither the accuracy cutoff nor its uncertainty is resampled.",'',
        f"CPU replay reconstructed {sum(q['summary']['traces'] for q in z)} sets of velocity samples from saved projected rows. The largest absolute discrepancy was {max(q['summary']['gap'] for q in z):.3g}. Full error replay uses archived GPU block sums and energy traces. Each job also tested a passing trajectory on a fixed sub-lattice. All {sum(q['gate']['swap']['failed'] for q in z)} swaps and {sum(q['gate']['shift']['failed'] for q in z)} shifts exceeded the error target. The checks do not recompute the entire reference.",'']

def scaling(cells,runs):
    """All performance changes below use only within-job speed ratios."""
    out=['### Resolution, dimension and the work inside a stage','',
         'Read across each row in the order shown. Grid cells count the source grid of the fastest eligible dense solver at its best batch. Requested values per frame count output points, including interpolated values. A changing source can reflect a different method, precision or batch. Only ratios measured inside a job enter the speed trends.','']
    grids=sorted({int(k[1:]) for k in cells})
    dimensions=sorted({int(k[0]) for k in cells})
    cols=['Comparison','Order','Values per frame','Source cells','Unknowns','Full sites','Sampled sites','Sampled work','Grid / full','Grid / sampled','Full / sampled']
    rows=[]
    for axis,levels in [('dimension',grids),('side',dimensions)]:
        for v in levels:
            labels=[k for k in sorted(cells) if (int(k[1:]) if axis=='dimension' else int(k[0]))==v]
            if len(labels)<2:continue
            seqs=[]
            for k in labels:
                p,n=int(k[0]),int(k[1:])
                r=runs['yT'+k]
                z=cells[k]['dense']['0']
                opts={s[0]:s for s,c in r['freeze']['picks']}
                spec=opts['Sample']
                g=z['Grid']['spec']
                a=z.get('Sample')
                b=z.get('Full')
                seqs.append([2*p if axis=='dimension' else n,num(n**(2*p)),num((g[1]*g[2])**p),
                            num(spec[1]*spec[2]),num(r['mesh'][0]**p),num(spec[3]**p),
                            num(sum(stage(p,{'spec':spec}))),
                            f"{b['ratio']:.3f}×" if b else 'Miss',f"{a['ratio']:.3f}×" if a else 'Miss',
                            f"{b['ms']/a['ms']:.3f}×" if a and b else '—'])
            rows.append([f'Side {v}' if axis=='dimension' else f'{2*v}D',*[seq(s) for s in zip(*seqs)]])
    table(out,cols,rows)
    out+=['Here full / sampled divides the time for the full-site factor method by the sampled time. A value below unity means the extra sampling step saved no elapsed time. Both models still project the equilibrium on the velocity grid, and dense reconstruction must touch every requested output. At fixed error, a larger requested side need not require a larger internal grid. The resolution experiment measures both quantities separately.','']
    return out


def answer(cells,runs):
    samples=read('checks/sites_freeze.json')
    fresh=read('checks/sites_repeat.json')
    two=sorted(k for k in cells if k[0]=='1')
    original=sorted(k for k in cells if k[0]=='2')
    repeat=sorted(k for k in cells if k[0]=='R')
    high=sorted(k for k in cells if k[0]=='3')
    count=len(runs[test_tag(two[0])]['params'])
    def series(keys,field='ratio',method='Sample',batch='0',service='dense',fmt=lambda x:f'{x:.3f}×'):
        return seq(fmt(cells[k][service][batch][method][field]) if method in cells[k][service][batch] else 'Miss' for k in keys)
    dev=runs[fresh[original[0]]['tag']]
    old=runs[samples[original[0]]['tag']]
    u0,v0=old['picks'][0][0][1:3]
    u,v=dev['picks'][0][0][1:3]
    def failures(method):
        return [min((t for t in runs[test_tag(k)]['times'].values() if t['mode']=='dense' and t['spec'][0]==method),key=lambda a:a['ms']) for k in original]
    worst=[]
    for k in original:
        label=test_tag(k)
        raw=runs[label]
        with np.load(f'runs/{label}/output/times.npz') as data:
            for name,t in raw['times'].items():
                if t['mode']=='dense' and t['spec'][0] in ('Full','Sample'):
                    B=data[name][:,:8*raw['n']].reshape(count,4,2,-1).sum(-1)
                    worst.append(np.unravel_index(np.argmax(B[:,:,0]/B[:,:,1]),(count,4)))
    assert len(set(worst))==1
    full=failures('Full')
    sampled=failures('Sample')
    part=[]
    if len(high)<2:
        part+=['**Interim report.** The largest dimension is still being timed. All rows shown below have passed replay.','']
    else:part+=main_result(cells,runs,high,two,series)
    part+=[f"**Why there are two four-dimensional cohorts.** In the original cohort the full factor model with {num(u0*v0)} coefficients reached {seq(pct(q['peak']) for q in full)} worst dense error at sides {seq(k[1:] for k in original)}. Sampling gave {seq(pct(q['peak']) for q in sampled)}. Both miss the target at every side. Case {worst[0][0]+1} has the largest error at output {worst[0][1]+1} in both methods across all batches and precisions. Removing samples alone cannot explain these failures. The sampled global POD surrogate passed but ran at {series(original,method='POD')} the grid throughput.",'',
           f"**Separate 4D repeat.** After those misses we expanded development from {len(old['params'])} to {len(dev['params'])} cases, tightened the factor ceiling to 0.5% and froze {num(u*v)} coefficients. We kept the original grid and POD menu. On another {count} fresh cases the sampled model reached {series(repeat,'peak',fmt=pct)} worst error and {series(repeat)} the grid throughput. Full-site throughput ratios were {series(repeat,method='Full')}. This changes the model and cohort together. The repeat does not repair the initial failure or isolate the effect of margin.",'',
           f"At sides {seq(k[1:] for k in two)}, the 2D sampled solver reached {series(two)} the grid throughput. The full-site solver reached {series(two,method='Full')}. On these short calls, saving site work has little effect. Many queries are needed for the fit to pay back.",'']
    return part


def main_result(cells,runs,high,two,series):
    top=[cells[k]['dense']['0'] for k in high]
    sides=[int(k[1:]) for k in high]
    p=int(high[0][0])
    out=[f"**The sampled factor model beat the grid in 2D and 6D. It missed the 1% target in the original 4D test.** Each dimension had {len(runs[test_tag(high[0])]['params'])} new cases, shared across output sizes. The separate 4D repeat below used a larger model and a new cohort.",'',
         f"In {p*2}D the sampled solver delivered {series(high)} the dense throughput of the fastest qualifying grid at sides {seq(sides)}. Worst errors were {series(high,'peak',fmt=pct)}. Full-site factors already reached {series(high,method='Full')}. Sampling alone improved dense throughput by {seq(f'{v:.3f}×' for v in (z['Full']['ms']/z['Sample']['ms'] for z in top))}.",'',
         f"**Dimension and resolution give different answers.** The high-dimensional advantage over the grid is much larger than in {2*int(two[0][0])}D at common sides. The original 4D miss prevents a full equal-error comparison across dimensions. Increasing resolution gives no consistent increase in the dense advantage. Both solvers have to write the larger distribution. The native-state throughput ratios at {2*p}D were {series(high,service='state')} and charge plus energy ratios were {series(high,service='common')}.",'']
    pair=[]
    for k,side in zip(high,sides):
        menu=cells[k]['dense']
        b=max((int(i) for i,z in menu.items() if 'Grid' in z and 'Sample' in z))
        z=menu['0']
        pair.append([side,interval(menu['1']['Sample']),b,interval(menu[str(b)]['Sample']),z['Grid']['batch'],z['Sample']['batch'],interval(z['Sample']),num(z['Sample']['pay'])])
    out+=[f"**{2*p}D dense output.** Compare equal batches before comparing the best throughput allowed by the memory gates. Each ratio divides grid time by sampled-model time.",'']
    table(out,['Side','Single','Common batch','Equal batch','Grid batch','Sample batch','Best throughput','Payback queries'],pair)
    prior=read('checks/three_matched.json')['panels'][str(p)]['2']['dense']['Grid']
    solver,x,v,*_=prior['key'].split('_')
    records=read('checks/sites_freeze.json')
    screen=[]
    for k in high:
        dev=runs[records[k]['tag']]
        t=next(t for key,t in dev['screen'].items() if key.startswith('_'.join([solver,x,v,'64',''])))
        screen.append(t)
    winner=top[0]['Grid']
    out.extend([f"**Why this differs from the earlier paired comparison.** The old dense winner used {x} position and {v} velocity points per axis. Under the new joint development rule this mesh already reached {seq(pct(s['peak']) for s in screen)} at the two resolutions by case {screen[0]['count']}. The screening runs stopped there. This excludes the smaller mesh at the development margin and leaves its fresh-cohort performance at the nominal target unknown. The current fastest dense source has {winner['spec'][1]} position and {winner['spec'][2]} velocity points per axis. These ratios apply to the frozen menu. The full-site versus sampled comparison holds rank and cohort fixed.",''])
    factors=[]
    for k in high:
        pair=[cells[g]['dense']['0'] for g in ('1'+k[1:],k)]
        def grid(p,z):
            s=z['Grid']['spec']
            return (s[1]*s[2])**p
        a,b=pair
        lo=stage(1,a['Sample']);hi=stage(p,b['Sample'])
        factors.append([k[1:],num(grid(1,a)),num(grid(p,b)),f"{grid(p,b)/grid(1,a):,.0f}×",
                        f"{hi[0]/lo[0]:,.0f}×",f"{sum(hi)/sum(lo):,.0f}×"])
    low,hi=[t['Sample']['spec'][3]**j for j,t in [(1,cells[two[0]]['dense']['0']),(p,top[0])]]
    out.extend([f"**Does work grow more slowly?** Between the lowest and highest dimensions, the sampled site count went from {num(low)} to {num(hi)}. Site contractions grew faster than the winning grid cell count. Including the rank-only matrix products changes that comparison because their share is greater in the lowest dimension. A count of grid cells cannot establish the actual operation count for a spectral time step. The measured speed ratios are stronger evidence for this hardware and menu than extrapolating these counts.",''])
    table(out,['Side','Lowest-D grid cells','Highest-D grid cells','Cell growth','Site work growth','Principal matrix work growth'],factors)
    n=top[0]['Sample']['spec'][3]
    out.extend([f"**The data do not establish linear sample growth.** Within {2*p}D the selected ranks and sampled side stayed fixed. Using {n} points along every position direction still gives a tensor product. At fixed target both a sampled model and a grid solver can solve on coarser internal meshes and interpolate. A fixed site count on this short ladder does not identify an asymptotic exponent. The remaining velocity projection uses the entire training velocity grid. The speedups do not imply a fully sampled online solver.",''])
    return out
