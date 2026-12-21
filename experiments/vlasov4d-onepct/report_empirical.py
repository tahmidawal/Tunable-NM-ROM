"""E1-E2 interpretation and matched comparison. All values come from audited JSON."""
from report import read,pct,table
from stats_empirical import BATCH,ROM,LEVELS
from empirical_appendix import append,count,num,ci
from verify_empirical import name
from decimal import Decimal, ROUND_HALF_UP

def seq(it):return ' → '.join(map(str,it))
def ratios(group,method):return seq(f"{cell[method]['ratio']:.3f}×" if method in cell and 'ratio' in cell[method] else '—' for cell in group)

def summary(doc,runs,b):
    rows=[]
    for pp,levels in doc['cells'].items():
        p=int(pp)
        test=runs['zT'+pp]
        for level,service in levels.items():
            pair=[service[mode][b] for mode in ['state','dense']]
            rules=doc['points'][pp][level]
            for tag in ('Grid',*ROM):
                if tag not in rules and tag!='Grid':continue
                q=rules.get(tag)
                r=pair[0].get(tag)
                if tag=='Grid':
                    support=' / '.join('×'.join(map(str,panel[tag]['spec'][1:3])) if tag in panel else '—' for panel in pair)
                    pts=count(r['cells']) if r else '—'
                    work='—'
                else:
                    support='×'.join(q['key'].split('_')[1:3])
                    pts=count(q['points'])
                    work=count(q['stage'])
                record=[2*p,pct(LEVELS[level]),tag,support,pts,work]
                for panel in pair:
                    if tag not in panel:
                        record+=['miss','—','—']
                        continue
                    a=panel[tag]
                    actual=a['spec']
                    match=tag=='Grid' or name(actual[:-1])==q['key']
                    label=num(a['ms'])
                    if tag=='Grid':label=actual[0]+' '+label
                    if not match:label+='*'
                    record.extend([pct(a['med'])+' / '+pct(a['peak']),label,ci(a)])
                rows.append(record+[num(r.get('setup')) if r else '—',count(r.get('pay')) if r else '—'])
    return rows

def previous_screen(run,selection,gate):
    """Neighbor on the recorded position menu at the same support, precision and step count."""
    prefix,budget=selection['key'].rsplit('_',1)
    trials={x['spec'][3]:x for x in run['screen'].values()
            if name(x['spec'][:3])==prefix and x['spec'][-1]==64 and x['steps']==16}
    prev=max(i for i in trials if i<int(budget))
    assert trials[prev]['peak']>gate>=trials[int(budget)]['peak']
    return prev,trials[prev]['peak']


def position_evidence(doc,factors,level,b):
    target=LEVELS[level]
    gate=.8*target
    rows=[]
    for run in factors:
        p=run['p']
        x=run['mesh'][0]
        selected=doc['points'][str(p)][level]
        state=doc['cells'][str(p)][level]['state'][b]
        r=state['DEIM']['spec'][1]
        a=selected['DEIM']['positions']
        e=selected['EQ']['positions']
        assert all(name(state[k]['spec'][:-1])==selected[k]['key'] for k in ('EQ','DEIM'))
        assert r==state['EQ']['spec'][1] and selected['Full']['positions']==x**p
        fraction=Decimal(str(a**(1/p)/x)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
        rows.append(dict(d=2*p,p=p,x=x,r=r,a=a,e=e,fraction=fraction,
                         tensor=selected['Tensor']['positions'],grid=state['Grid']['spec'][1]**p,
                         cells=state['Grid']['cells']))
    lo,mid,hi=rows
    scale=lo['r']
    assert all(t['r']==scale*t['p']**2 for t in rows)
    result=[f"**Which positions were sampled at {pct(target)}?** The grid columns refer to the fastest final-state solver at batch {b}. The training side counts positions per axis. The rules count positions across all axes. The last column counts the grid’s position and velocity cells together."]
    table(result,['Phase dimension','Training side','Position rank $r$','Tensor','EQ','Q-DEIM','Grid positions','Grid phase cells'],
          [[f"{t['d']}D",t['x'],t['r'],count(t['tensor']),t['e'],t['a'],count(t['grid']),count(t['cells'])] for t in rows])
    deim=[t['a']/t['r'] for t in rows]
    eq=[t['e']/t['r'] for t in rows]
    result.extend([
        f"With $p$ position axes the selected ranks follow $r={scale}p^2$ on this ladder. Q-DEIM used about {min(deim):.0f}–{max(deim):.0f} times the position rank ({deim[0]:.2f} → {deim[1]:.1f} → {deim[2]:.1f}). EQ used {min(eq):.1f}–{max(eq):.1f} times the rank.",'',
        f"The equivalent fraction of each training side used by Q-DEIM, $a^{{1/p}}/x$ for $a$ positions and training side $x$, stayed roughly flat at {seq(t['fraction'] for t in rows)}. These {len(rows)} observations cannot distinguish rank dependence from geometric growth. They rule out a law linear in dimension on this ladder, since direct proportionality would give only a {hi['d']/lo['d']:.0f}× increase.",''])
    prev,err=previous_screen(factors[-1],doc['points'][str(hi['p'])][level]['DEIM'],gate)
    other,err_mid=previous_screen(factors[1],doc['points'][str(mid['p'])][level]['DEIM'],gate)
    small=doc['points'][str(lo['p'])][level]['EQ']
    weights=factors[0]['rules'][small['key']]['rule']['x']['w']
    assert len(weights)==lo['e']==lo['x'] and all(abs(w-1)<1e-8 for w in weights)
    short,err_lo=previous_screen(factors[0],small,gate)
    result.extend([
        f"**The menu limits precision.** In {hi['d']}D, {prev} Q-DEIM positions reached {err:.4%}, just {100*(err-gate):.3f} percentage points above the {pct(gate)} development gate. The next entry, {hi['a']}, passed. Relative to {lo['a']} positions in {lo['d']}D, this brackets the tested transition at about {prev/lo['a']:.0f}–{hi['a']/lo['a']:.0f}×. Intermediate counts were untested. In {mid['d']}D, {other} sites reached {err_mid:.3%} and {mid['a']} passed.",'',
        f"**The training mesh capped EQ in {lo['d']}D.** The {short}-point rule failed at {err_lo:.1%}. The passing rule kept every position with weights all equal to {weights[0]:.1f} to rounding. That endpoint cannot anchor a growth estimate for sparse EQ. EQ used more positions than the grid in both {lo['d']}D ({lo['e']} versus {lo['grid']}) and {mid['d']}D ({mid['e']} versus {mid['grid']}).",''])
    return result


def solve_context(doc,level,b):
    panels=doc['cells']
    states=[v[level]['state'][b] for v in panels.values()]
    small,mid,large=states
    dims=[int(p)*2 for p in panels]
    p=int(max(panels))
    deim=large['DEIM']
    _,r,m,sites,_=deim['spec']
    fixed=p*r*m*(r+2*m)
    assert fixed+2*p*r*m*sites==deim['stage']
    grid=large['Grid']
    vel=grid['spec'][2]**p
    speed=large['Full']['ms']/deim['ms']
    out=[f"**Velocity compression and fewer steps explain most of the gain.** At the {pct(LEVELS[level])} target in {dims[-1]}D, the model advances {m} velocity modes in {deim['steps']} Runge–Kutta steps per output interval. The grid solver uses {count(vel)} velocity cells and {grid['steps']} steps. At batch {b}, the factor model already beats the grid by {large['Full']['ratio']:.1f}× while visiting every training position. Sampling positions by pivoted interpolation (Q-DEIM) adds a factor of {speed:.1f}×.",'',
         f"Velocity and streaming terms independent of position sampling account for {fixed/1e6:.1f} million of {deim['stage']/1e6:.1f} million principal multiply-accumulates per stage. Even eliminating all remaining position work could reduce this count by at most another {deim['stage']/fixed:.2f}× at these ranks. That ceiling applies to arithmetic, with no guarantee of the same speedup in elapsed time.",'']
    batches=(BATCH[0],int(b),BATCH[-1])
    by_batch=panels[str(p)][level]['state']
    out.append(f"**{dims[-1]}D final state at {pct(LEVELS[level])}.** Each ratio divides the fastest eligible grid time by model time at the same batch. The clock stops at the native state. Each setting had to pass the development trajectory test.")
    table(out,['Position rule',*[f'Batch {j}' for j in batches]],
          [[label,*[f"{by_batch[str(j)][tag]['ratio']:.1f}×" for j in batches]]
           for tag,label in [('Full','Full sum'),('EQ','Empirical quadrature (EQ)'),('DEIM','Pivoted interpolation (Q-DEIM)')]])
    clocks=[small[k]['ms'] for k in ('Full','Tensor','EQ','DEIM')]
    time=mid['Full']['ms']/mid['DEIM']['ms']
    work=mid['Full']['stage']/mid['DEIM']['stage']
    # Per-interval counts. The common number of output intervals cancels.
    rk_stages=4
    proxies=[v['Grid']['cells']*v['Grid']['steps']/(v['DEIM']['stage']*rk_stages*v['DEIM']['steps']) for v in states]
    out.extend([
        f"**Evidence for a growing advantage rests on one jump, from {dims[1]}D to {dims[-1]}D.** GPU launch overhead dominates the lower-dimensional measurements through batch {b}. In {dims[0]}D the full sum, tensor, EQ and Q-DEIM calls took {min(clocks):.3f}–{max(clocks):.3f} ms per query despite different site counts. In {dims[1]}D the full sum took {time:.2f}× the Q-DEIM time for {work:.2f}× the principal work. Only in {dims[-1]}D does grid computation clearly dominate the launch cost.",'',
        f"The ratio of grid cell updates to model multiply-accumulates dips before rising ({seq(f'{x:.3f}' for x in proxies)}). We multiply grid cells by grid steps and divide by Q-DEIM work per stage times {rk_stages} stages per Runge–Kutta step times model steps. The two operations cost different amounts, so this ratio cannot predict elapsed time.",'',
        f"At batch {b}, grid / EQ was {ratios(states,'EQ')} and grid / Q-DEIM was {ratios(states,'DEIM')}. The full sums gave {ratios(states,'Full')} and the tensor rules {ratios(states,'Tensor')}.",''])
    return out


def build(lines,log,proofs,runs):
    doc=read('checks/empirical_stats.json')
    cells=doc['cells']
    assert set(cells)==set('123')
    tests=[runs['zT'+p] for p in cells]
    factors=[runs['zE'+p] for p in cells]
    src=next(iter(tests))
    counts=doc['points']
    totals=append(doc,runs)
    batch=BATCH[2]
    b=str(batch)
    levels=list(LEVELS)
    loose,_,tight=levels
    dims=list(cells)
    sizes=seq(str(int(p)*2)+'D' for p in dims)
    n=len(src['params'])
    def series(tag,level=loose,what='points'):
        return [counts[p][level][tag][what] for p in dims]
    def shown(a):return seq(map(count,a))
    def grow(a):return f'{a[-1]/a[0]:,.2f}×'
    s=[cells[p][loose]['state'][b] for p in dims]
    je,jd=map(series,('JointEQ','JointDEIM'))
    title='## Empirical quadrature with accuracy-driven grid refinement'
    body=[title,'',
          f"We tested {n} fresh trajectories per dimension ({sizes}) with {src['n']} output points per axis. Each method chooses an internal discretization to meet a common perturbation-error ceiling.",'']
    body+=solve_context(doc,loose,b)
    body+=position_evidence(doc,factors,loose,b)
    body+=[
          f"**Sampling velocity as well.** Joint EQ needed {shown(je)} phase pairs ({grow(je)}) and joint Q-DEIM {shown(jd)} ({grow(jd)}). The corresponding final-state ratios were {ratios(s,'JointEQ')} and {ratios(s,'JointDEIM')}. In the highest dimension the principal stage work went from {count(series('EQ',what='stage')[-1])} to {count(series('JointEQ',what='stage')[-1])} for EQ. Sharing the position contraction across velocities still leaves a costly velocity projection. The initial condition also sees the entire training velocity mesh.",'']
    body+=['**What changes when the grid refines?** '+seq(pct(v) for v in LEVELS.values())+' are the successive ceilings. The following comparisons use final states at the same batch. A dash means there was no qualified match.','']
    for p in dims:
        v=[cells[p][level]['state'][b] for level in levels]
        body+=[f"- In {int(p)*2}D the winning grids used {shown([a['Grid']['cells'] for a in v])} cells and took {seq(num(a['Grid']['ms']) for a in v)} ms. EQ used {shown([counts[p][level].get('EQ',{}).get('points') for level in levels])} positions. Its times were {seq(num(a.get('EQ',{}).get('ms')) for a in v)} ms. Grid / EQ was {ratios(v,'EQ')}, grid / Q-DEIM {ratios(v,'DEIM')}."]
    body.append('')
    # The interpretation following these rows is checked against the generated comparisons.
    body+=interpret(doc,runs,b)
    body+=['![Position samples, conditional pairs and winning grid cells](figures/empirical.png)','',
           f"**How fast at the same error ceiling?** Each service uses batch {batch}, with per-query milliseconds, median / worst sealed error and grid time divided by row time. Brackets give paired timing intervals. A value above unity favors the row. Grid mesh lists position × velocity side for state / dense. Grid counts refer to the final-state winner. For a model the table gives the screened factor ranks, first passing point count and estimated matrix multiply-accumulates per stage. POD shows its surrounding support. Joint points count position–velocity pairs. A star marks a timing winner with a different support or budget from the screening row. Setup and fit-only payback in queries use the final-state winner.",'']
    table(body,['D','Ceiling','Method','Mesh or ranks','Cells or points','Stage work','State error','State ms','State ratio','Dense error','Dense ms','Dense ratio','Fit s','Fit-only payback'],summary(doc,runs,b))
    fits=doc['fits'][loose]
    def errors(tag):
        return ' / '.join(f"{fits[tag][name]['loo']:.2f}×" for name in ('dimension','rank','geometric'))
    last=factors[-1]
    final=min(last['floors'],key=last['floors'].get)
    assert last['screen'][final+'_64_16']['spec'][1:3]==[max(t['spec'][i] for t in last['screen'].values()
            if t['spec'][0]=='Full') for i in (1,2)]
    err=last['screen'][final+'_64_16']['peak']
    threshold=LEVELS[tight]
    original=read('checks/sites_stats.json')['cells']
    previous=original[dims[-1]+str(src['n'])]['state'][b]['Sample']
    old=[original[('R' if p=='2' else '')+p+str(src['n'])]['state']['0']['Sample']['spec'][3]**int(p) for p in dims]
    grid_limit=cells[dims[-1]][tight]['state'][b]['Grid']
    current=s[-1]['Tensor']
    fails=[(k,t) for r in factors for k,t in r['screen'].items() if t['unstable']]
    decomp=[]
    for r in factors:
        for k,a in r['rules'].items():
            if 'v' in a['rule']:
                x,y=a['rule']['v']
                if set(x['ids'])==set(y['ids']):decomp.append(k)
    omissions=sum(len(r['omitted']) for r in tests)
    assert omissions==totals['omitted']
    body+=['### What the point counts can tell us','',
           f"Fit counts in log space to proportional dimension, proportional rank and geometric growth, in that order. At {pct(LEVELS[loose])} the multiplicative prediction errors when leaving one dimension out were {errors('EQ')} for EQ, {errors('DEIM')} for Q-DEIM, {errors('JointEQ')} for joint EQ and {errors('JointDEIM')} for joint Q-DEIM. Position rules use position rank. Joint rules use the product of ranks. Rank has the smallest observed Q-DEIM error. The coarse site menu and the full-mesh EQ endpoint limit what these fits can establish. Varying tolerance here cannot identify a power of per-axis resolution at fixed accuracy.",'',
           f"**Which result was about {previous['ratio']:.0f}×?** The previous {last['p']*2}D final-state ratio at batch {batch} was {previous['ratio']:.1f}× for the tensor sub-grid at ranks {previous['spec'][1]} × {previous['spec'][2]}. The comparable tensor result here is {current['ratio']:.1f}× at ranks {current['spec'][1]} × {current['spec'][2]}. The earlier site counts were {shown(old)}, including the separate post hoc repeat in the middle dimension. The ranks and cases changed between rounds.",'',
           f"**The basis and closure limit the tightest target.** At {pct(threshold)} in {last['p']*2}D, the largest stored ranks ({' × '.join(final.split('_')[1:3])}) gave a {err:.3%} full-position rollout error against a {.8*threshold:.2%} development gate. Even the best projection into that span left {pct(last['floors'][final])} error. The additional rollout error can include closure and time integration. Position sampling alone cannot clear this gate. The grid reached the target with {grid_limit['cells']/1e6:.1f} million cells and {grid_limit['ms']:.0f} ms per final state at batch {batch} (worst error {pct(grid_limit['peak'])}).",'',
           f"**Stability.** Of the screened factor configurations, {len(fails)} crossed unit relative error or became nonfinite. "
           +', '.join(f"{k} ({'nonfinite' if t['peak']==1.e99 else pct(t['peak'])})" for k,t in fails)+
           f". The conditional rule uses alternating groups of positions. The velocity supports coincided for {', '.join(decomp) or 'none'}. Those cases do not demonstrate a non-Cartesian pair set.",'',
           '### What was measured','']
    body+=audit_text(doc,runs,proofs,totals,b)
    lines[2:2]=body
    log[2:2]=body[:body.index('![Position samples, conditional pairs and winning grid cells](figures/empirical.png)')]+body[body.index('### What the point counts can tell us'):body.index('### What was measured')]+body[-2:]

def audit_text(doc,runs,proofs,totals,b):
    tests=[runs['zT'+p] for p in doc['cells']]
    first=tests[0]
    dev=[k for k in proofs if k.startswith('z') and not k.startswith('zT')]
    nominal=next(iter(LEVELS.values()))
    pr=[proofs[t['attempt']]['summary'] for t in tests]
    probes=[max(max(x[what]) for x in t['quality']) for t in tests for what in ['space','time']]
    base=[runs['zE'+k] for k in doc['cells']]
    grid=runs['zG3']
    ns=len(first['quality'][0]['space'])
    return [f"The family is the wide nonlinear counterstream test below. Initial amplitudes, wavenumber, beam speed, temperature, relative mode weights and phases vary. Each trajectory runs to {first['T']} in plasma units. The error at each of {ns} outputs is $\\|f-f_{{ref}}\\|_2/\\|f_{{ref}}-F\\|_2$, normalized by the reference perturbation away from equilibrium $F$. Dense uses the largest error across times. State uses the last error, with the timed native state decoded afterwards. We held both services to the same trajectory-qualified menu in development. A solver optimized solely for the last frame could be faster.",'',
         f"Factor models used {base[0]['base_runs']} training cases and {base[0]['base_runs']*ns} snapshots per dimension. The development cohorts had {seq(len(r['params']) for r in base)} cases. Each setting had to stay below {pct(.8*nominal)} at the loosest ceiling and the same relative margin at tighter ceilings. After seeing development failures, E2 continued the menus through all positions in the lower dimensions and enlarged the velocity budgets. Every original selected setting survived. [The freeze](checks/empirical_freeze.json) at commit {first['commit'][:10]} predates the fresh draws. Each new cohort has {len(first['params'])} distinct cases disjoint from earlier tests, training and development.",'',
         'The screened counts are the smallest passing tested supports in the registered search order. Neither greedy NNLS nor pivoted interpolation guarantees a global minimum. EQ fits nonnegative weights on the projected nonlinear force of the training snapshots. Q-DEIM chooses rows by pivoted QR on a singular basis and interpolates the force. Joint rules sample physical velocity derivatives conditionally on position. The equilibrium forcing remains exact. The comparison uses the same factor supports for all sampling arms at a given target.', '',
         r'For $p$ position axes, factor ranks $r,m$, position count $a$ and phase-pair count $J$, the position term costs about $2parm+prm^2$ matrix multiply-accumulates per stage. The grouped joint term costs $2arm+(p+1)Jm$. Both include streaming work $prm(r+m)$ in the table. The global POD surrogate also maps into and out of its factor support at cost $2Rrm$ for global rank $R$. These estimates omit lower-order field and vector operations. A grid cell has a different cost.', '',
         f"The grid search includes spectral splitting and its perturbation formulation at both orders, plus the real-space stencil. The last is capped in {2*grid['p']}D and qualified only at {pct(nominal)} on development. Meshes, step counts, precisions and point budgets form finite menus. A faster method outside these menus is possible. We bisected steps to an adjacent failure. The highest dimension uses single precision first for grids and double on high-count failure. Lower dimensions try both. Models try both. Test qualification requires every case to pass at the reported batch for the service. We minimize the measured cost over all qualifying frozen choices. Selection on these clocks can favor noisy winners.",'',
         f"We ran batches {', '.join(map(str,BATCH))}. Batches larger than the cohort cycle through the same inputs. The interval resamples timed groups and repetitions together across methods ({doc['B']:,} draws, seed {doc['seed']}). It recomputes the minima each draw. With a single group it describes clock variability only. It does not cover fresh training sets, tolerance uncertainty, model selection or hardware variation. The lower-dimensional small calls are launch-sensitive. H200 ratios use one allocation per dimension. Elapsed times across dimensions are descriptive. Setup uses development training, the extra force library when used and cumulative fitting of the selected rule. Payback divides setup by savings per query. It excludes reference production and search. Development jobs including repeats took {sum(proofs[k]['job']['seconds'] for k in dev):,} GPU-seconds.",'',
         f"**Checks and evidence.** [All settings, timings, error pairs, speed intervals, fit coefficients and failures](EMPIRICAL-MENU.md) cover {totals['calls']:,} timed configurations and {totals['omitted']} memory exclusions. A second calculation verified {totals['matches']:,} ratios and intervals. Full-grid replay sums job-computed norm blocks. It also re-decodes {sum(q['traces'] for q in pr)} coefficient traces on saved velocity samples, with maximum absolute gap {max(q['gap'] for q in pr):.3g}. Swapping cases and shifting time failed the probe check. The largest test reference change across space and time refinement on the first {len(first['quality'])} cases of each dimension was {pct(max(probes))}. This is a spot check, so near-threshold judgments remain sensitive to the reference.",'']

def interpret(doc,runs,b):
    levels=list(LEVELS)
    a,z,_=levels
    t=doc['cells']
    dim=max(t)
    n=int(dim)*2
    hi=t[dim]
    series=[c[a]['state'][b] for c in t.values()]
    def dense_ratios(meth):
        return ratios([c[a]['dense'][b] for c in t.values()],meth)
    qs=hi[a]['state'][b]
    ds=hi[a]['dense'][b]
    tighter=hi[z]['state']
    test=runs['zT'+dim]
    assert not any(len(v['spec'])==4 and v['batch']==BATCH[-1] and v['mode']=='state'
                   and test['freeze']['dev'][key.rsplit('_',2)[0]]<=.8*LEVELS[z]
                   for key,v in test['times'].items())
    deim=qs['DEIM']
    elapsed=runs['zE'+dim]['elapsed']
    search_queries=elapsed*1000/(qs['Grid']['ms']-deim['ms'])
    def growth(k):
        u=[v[a][k]['stage'] for v in doc['points'].values()]
        return f'{u[-1]/u[0]:,.0f}×'
    def token(v):return f"{v['ratio']:.3f}×"
    def gains(tag):
        return seq(f"{q['Full']['ms']/q[tag]['ms']:.3f}×" for q in series)
    def miss(level):
        prefix=doc['points'][dim][level]['Tensor']['key']+'_'
        return min(v['peak'] for k,v in runs['zT'+dim]['times'].items() if k.startswith(prefix) and v['mode']=='dense')
    pod=[runs[k] for k in ['zQ1','zP2']]
    # Recover the global ranks from the explicit projection cost term.
    ranks=[]
    for r in pod:
        key=next(k for k in r['rules'] if k.startswith('POD_'))
        _,u,v,x=key.split('_')
        u,v,x,p=int(u),int(v),int(x),r['p']
        ranks.append((r['rules'][key]['stage']//(u*v)-p*(2*x**p+u+2*v))//2)
    pod_pairs=[next(v for v in f['rules'].values() if 'x' in v['rule']) for f in pod]
    # Global compression and expansion touch both factor ranks in every stage.
    pod_work=series[-2]['PodEQ']
    maps=2*ranks[-1]*pod_work['spec'][1]*pod_work['spec'][2]
    def calls(p):
        key=t[p][a]['state'][b]['Grid']['key'].rsplit('_',1)[0]
        return seq(num(runs['zT'+p]['times'][key+'_'+str(j)]['ms']*j) for j in BATCH)
    return [f"**Refinement gave a mixed result.** In the middle dimension the advantage first rose and then fell. In {n}D at {pct(LEVELS[z])}, the final-state Q-DEIM ratio was {tighter[str(BATCH[0])]['DEIM']['ratio']:.1f}× at batch {BATCH[0]} and {tighter[b]['DEIM']['ratio']:.1f}× at batch {b}. There was no grid measurement at batch {BATCH[-1]} for this target. The EQ ratio changed little at batch {b}. For dense output at the same batch, tightening the ceiling from {pct(LEVELS[a])} to {pct(LEVELS[z])} changed grid / EQ from {token(ds['EQ'])} to {token(hi[z]['dense'][b]['EQ'])} and grid / Q-DEIM from {token(ds['DEIM'])} to {token(hi[z]['dense'][b]['DEIM'])}.",'',
            f"**Position sampling alone.** Dividing full-factor time by sampled time at {pct(LEVELS[a])} and batch {b} gives {gains('EQ')} for EQ and {gains('DEIM')} for Q-DEIM. The principal per-stage work grew {growth('EQ')} for position EQ and {growth('DEIM')} for Q-DEIM. Joint sampling raised these growth factors to {growth('JointEQ')} and {growth('JointDEIM')}.",'',
            f"**Call time and output.** Holding each batch-{b} grid winner fixed across batches {seq(BATCH)}, a whole call took {calls(min(t))} ms in the lowest dimension and {calls(dim)} ms in {n}D. At {pct(LEVELS[a])} and batch {b}, dense grid / EQ ratios were {dense_ratios('EQ')} and grid / Q-DEIM ratios were {dense_ratios('DEIM')}. Memory limits excluded the largest dense grid batch in {n}D.",'',
            f"**Fit-only payback.** At {pct(LEVELS[a])} in {n}D the Q-DEIM fit cost {deim['setup']:.2f} seconds, equivalent to {count(deim['pay'])} queries at the batch-{b} final-state saving. One {n}D factor-model development search took {elapsed:.0f} seconds. Recovering that cost at the same saving takes about {round(search_queries,-2):,.0f} queries. The two payback estimates overlap because the search includes fitting.",'',
            f"**Tensor misses on fresh cases.** The {count(qs['Tensor']['points'])}-site {n}D tensor setting reached {pct(qs['Tensor']['peak'])} on the final frame but at least {pct(miss(a))} over the trajectory. Its final-only ratio is sensitive to the ceiling. The denser {count(ds['Tensor']['points'])}-site setting met {pct(LEVELS[a])} over time but missed {pct(LEVELS[z])} at {pct(miss(z))}. The chart shows the development counts. All development-selected empirical and Q-DEIM supports passed at their own ceilings on the fresh trajectories.",'',
            f"**Global POD.** The ordered surrogate used ranks {seq(map(count,ranks))} and {seq(r['base_runs'] for r in pod)} training runs in the lower dimensions. EQ retained {seq(u['points'] for u in pod_pairs)} positions there. At {pct(LEVELS[a])} the grid / POD-with-EQ ratios were {ratios(series[:-1],'PodEQ')} for the final state and {ratios([c[a]['dense'][b] for c in list(t.values())[:-1]],'PodEQ')} for dense output. In {2*pod[-1]['p']}D, mapping {count(ranks[-1])} global modes into the factor basis and back costs about {maps/1e6:.0f} million of {pod_work['stage']/1e6:.0f} million multiply-accumulates per stage. Quadrature leaves both dense maps untouched. This explains why the global method stays slower there. It was near a tie with the lowest-dimensional grid. The factor solver was faster in both.",'']
