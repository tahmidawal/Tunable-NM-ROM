"""E1-E2 interpretation and matched comparison. All values come from audited JSON."""
from report import read,pct,table
from stats_empirical import BATCH,ROM,LEVELS
from empirical_appendix import append,count,num,ci
from verify_empirical import name
import numpy as np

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
    loose,mid,tight=levels
    dims=list(cells)
    sizes=seq(str(int(p)*2)+'D' for p in dims)
    n=len(src['params'])
    def series(tag,level=loose,what='points'):
        return [counts[p][level][tag][what] for p in dims]
    def shown(a):return seq(map(count,a))
    def grow(a):return f'{a[-1]/a[0]:,.2f}×'
    def at(level,mode='state',bb=b):return [cells[p][level][mode][bb] for p in dims]
    s=at(loose)
    grid=[v['Grid']['cells'] for v in s]
    t,eq,dq=map(series,('Tensor','EQ','DEIM'))
    je,jd=map(series,('JointEQ','JointDEIM'))
    title='## Empirical quadrature with accuracy-driven grid refinement'
    body=[title,'',
          f"We tested {n} fresh trajectories per dimension ({sizes}) with {src['n']} output points per axis. Each method chooses an internal discretization to meet a common perturbation-error ceiling.",'',
          f"**Final state at equal batch {batch}.** At {pct(LEVELS[loose])}, grid time divided by model time was {ratios(s,'EQ')} for positive empirical quadrature (EQ), {ratios(s,'DEIM')} for pivoted interpolation (Q-DEIM) and {ratios(s,'Tensor')} for the regular position sub-grid. These are speed ratios in dimension order. The clock stops at the native final state. Each setting also had to pass the development trajectory test.",'',
          f"**Point growth.** At that ceiling the first passing EQ rules used {shown(eq)} positions ({grow(eq)} end to end). Q-DEIM used {shown(dq)} ({grow(dq)}), the tensor rule {shown(t)} ({grow(t)}) and the fastest eligible final-state grids {shown(grid)} phase cells ({grow(grid)}). EQ grew more slowly over these endpoints, starting from every training position in the lowest dimension. In the middle dimension it used more sites than the tensor rule. The counts compare different operations. The joint rules below grow faster than the position tensor and more slowly than the grid. These data give no general linear sampling law.",'',
          f"**Sampling velocity as well.** Joint EQ needed {shown(je)} phase pairs ({grow(je)}) and joint Q-DEIM {shown(jd)} ({grow(jd)}). The corresponding final-state ratios were {ratios(s,'JointEQ')} and {ratios(s,'JointDEIM')}. In the highest dimension the principal stage work went from {count(series('EQ',what='stage')[-1])} to {count(series('JointEQ',what='stage')[-1])} for EQ. Sharing the position contraction across velocities still leaves a costly velocity projection. The initial condition also sees the entire training velocity mesh.",'']
    body+=['**What changes when the grid refines?** '+seq(pct(v) for v in LEVELS.values())+' are the successive ceilings. The following comparisons use final states at the same batch. A dash means there was no qualified match.','']
    for p in dims:
        v=[cells[p][level]['state'][b] for level in levels]
        body+=[f"- In {int(p)*2}D the winning grids used {shown([a['Grid']['cells'] for a in v])} cells and took {seq(num(a['Grid']['ms']) for a in v)} ms. EQ used {shown([counts[p][level].get('EQ',{}).get('points') for level in levels])} positions. Its times were {seq(num(a.get('EQ',{}).get('ms')) for a in v)} ms. Grid / EQ was {ratios(v,'EQ')}, grid / Q-DEIM {ratios(v,'DEIM')}."]
    body.append('')
    # The interpretation following these rows is checked against the generated comparisons.
    body+=interpret(doc,runs,b)
    body+=['![Position samples, conditional pairs and winning grid cells](figures/empirical.png)','',
           f"**How fast at the same error ceiling?** Each service uses batch {batch}, with per-query milliseconds, median / worst sealed error and grid time divided by row time. Brackets give paired timing intervals. A value above unity favors the row. Grid mesh lists position × velocity side for state / dense. Grid counts refer to the final-state winner. For a model the table gives the screened factor ranks, first passing point count and estimated matrix multiply-accumulates per stage. POD shows its surrounding support. Joint points count position–velocity pairs. A star marks a timing winner with a different support or budget from the screening row. Setup and payback in queries use the final-state winner.",'']
    table(body,['D','Ceiling','Method','Mesh or ranks','Cells or points','Stage work','State error','State ms','State ratio','Dense error','Dense ms','Dense ratio','Fit s','Payback'],summary(doc,runs,b))
    fits=doc['fits'][loose]
    def errors(tag):
        return ' / '.join(f"{fits[tag][name]['loo']:.2f}×" for name in ('dimension','rank','geometric'))
    last=factors[-1]
    final=min(last['floors'],key=last['floors'].get)
    err=last['screen'][final+'_64_16']['peak']
    threshold=LEVELS[tight]
    original=read('checks/sites_stats.json')['cells']
    old=[original[('R' if p=='2' else '')+p+str(src['n'])]['state']['0']['Sample']['spec'][3]**int(p) for p in dims]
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
           f"Fit counts in log space to proportional dimension, proportional rank and geometric growth, in that order. At {pct(LEVELS[loose])} the multiplicative prediction errors when leaving one dimension out were {errors('EQ')} for EQ, {errors('DEIM')} for Q-DEIM, {errors('JointEQ')} for joint EQ and {errors('JointDEIM')} for joint Q-DEIM. Position rules use position rank. Joint rules use the product of ranks. These short series favor geometric growth for EQ and rank for Q-DEIM. Neither identifies an asymptotic law. They give little evidence for points proportional to dimension. This ladder changes tolerance, so it cannot identify a power of per-axis resolution at fixed accuracy.",'',
           f"The old uniform sub-grid counts at the same output side were {shown(old)} using the separate post hoc repeat for the middle dimension. The new experiment reselects ranks, leaves more room for sampling when possible, and scores different cases. Only the within-experiment controls isolate the sampling rule.",'',
           f"**Limits.** In {last['p']*2}D the best available span ({' × '.join(final.split('_')[1:3])}) had a development projection floor of {pct(last['floors'][final])}. This exceeds the {pct(.8*threshold)} development margin for {pct(threshold)}. Its full-position rollout reached {pct(err)}. The additional rollout error can include dynamics and time integration. The floor alone does not exclude the nominal ceiling. No test timing is inferred for a failed development arm.",'',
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
    a,z,y=levels
    t=doc['cells']
    dim=max(t)
    n=int(dim)*2
    hi=t[dim]
    series=[c[a]['state'][b] for c in t.values()]
    def ratio_at(meth,mode,bb,level=a):
        return ratios([c[level][mode][bb] for c in t.values()],meth)
    def winners(mode,level):
        return hi[level][mode][b]
    qs=winners('state',a)
    ds=winners('dense',a)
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
    def calls(p):
        key=t[p][a]['state'][b]['Grid']['key'].rsplit('_',1)[0]
        return seq(num(runs['zT'+p]['times'][key+'_'+str(j)]['ms']*j) for j in BATCH)
    return [f"**The advantage grew with dimension at the common ceiling. Refinement gave a mixed result.** The smallest cases are launch-bound. Holding each grid winner fixed across batches {seq(BATCH)}, the lowest-dimensional time per call was {calls(min(t))} ms, compared with {calls(dim)} ms in {n}D. The middle dimension gained at first and then lost some of that gain. In {n}D the EQ ratio changed little at the next target. Q-DEIM went from {token(qs['DEIM'])} to {token(winners('state',z)['DEIM'])}. For dense output in {n}D, grid / EQ went from {token(ds['EQ'])} to {token(winners('dense',z)['EQ'])} and grid / Q-DEIM from {token(ds['DEIM'])} to {token(winners('dense',z)['DEIM'])}. No registered reduced support reached the tightest development gate in that dimension.",'',
            f"**How much came from position sampling?** The full factor model already achieved {ratios(series,'Full')} against the grid. Dividing full-factor time by sampled time gives {gains('EQ')} for EQ and {gains('DEIM')} for Q-DEIM. The principal per-stage work grew {growth('EQ')} for position EQ and {growth('DEIM')} for Q-DEIM. Joint sampling raised these growth factors to {growth('JointEQ')} and {growth('JointDEIM')}. Velocity compression and the large cost of the refined grid account for much of the speedup.",'',
            f"**Batch sensitivity.** At {pct(LEVELS[a])}, EQ final-state ratios at batch {BATCH[0]} were {ratio_at('EQ','state',str(BATCH[0]))} and at batch {BATCH[-1]} were {ratio_at('EQ','state',str(BATCH[-1]))}. Q-DEIM gave {ratio_at('DEIM','state',str(BATCH[0]))} and {ratio_at('DEIM','state',str(BATCH[-1]))} respectively. At batch {b}, dense ratios were {ratio_at('EQ','dense',b)} and {ratio_at('DEIM','dense',b)}. Memory limits exclude the largest dense grid batch in {n}D.",'',
            f"**Tensor misses on fresh cases.** The {count(qs['Tensor']['points'])}-site {n}D tensor setting reached {pct(qs['Tensor']['peak'])} on the final frame but at least {pct(miss(a))} over the trajectory. Its final-only ratio is sensitive to the ceiling. The denser {count(ds['Tensor']['points'])}-site setting met {pct(LEVELS[a])} over time but missed {pct(LEVELS[z])} at {pct(miss(z))}. The chart shows the development counts. All development-selected empirical and Q-DEIM supports passed at their own ceilings on the fresh trajectories.",'',
            f"**Global POD.** The ordered surrogate used ranks {seq(map(count,ranks))} and {seq(r['base_runs'] for r in pod)} training runs in the lower dimensions. EQ retained {seq(u['points'] for u in pod_pairs)} positions there. At {pct(LEVELS[a])} the grid / POD-with-EQ ratios were {ratios(series[:-1],'PodEQ')} for the final state and {ratios([c[a]['dense'][b] for c in list(t.values())[:-1]],'PodEQ')} for dense output. Sampling the nonlinear force leaves the full factor transforms in every stage. The global method was near a tie with the lowest-dimensional grid and slower in the middle dimension. The factor solver was faster in both.",'']
