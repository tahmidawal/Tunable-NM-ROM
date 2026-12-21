"""Configuration-level E1 tables, from checked job and statistics records only."""
from report import table,emit,pct
from stats_empirical import GRIDS,ROM,LEVELS,expense,source
from verify_empirical import name
import numpy as np

def num(x):return f'{x:,.4g}' if x is not None else '—'
def count(x):return f'{x:,}' if x is not None else '—'
def ci(q):
    if 'ratio' not in q:return '—'
    return f"{q['ratio']:.3f} [{q['ci'][0]:.3f}, {q['ci'][1]:.3f}]"

def append(doc,runs):
    intro=['# Empirical quadrature records','',
           'The [report](REPORT.md) gives the conclusions. The tables here cover the frozen search, including missed targets and slower settings. '
           'Each timing is the per-query median in milliseconds from a synchronized batch. Each comparison stays within one H200 allocation. The final state is scored after decoding outside the timer. Dense scores use all outputs.','']
    base=[]; floor=[]; rule=[]; tries=[]; summary=[]; fail=[]; clocks=[]; missing=[]; growth=[]
    totals={'calls':0,'omitted':0,'matches':0}
    for pp,panels in doc['cells'].items():
        p=int(pp);d=2*p
        dev={a:runs[source(a,p)] for a in ('FG' if p==3 else 'FGP')}
        test=runs[f'zT{p}']
        for job,r in [*dev.items(),('T',test)]:
            q=r['quality']
            base.append([d,r['attempt'],r['job_id'],r['commit'][:10],len(r['params']),', '.join(map(str,r['seeds'])),
                         name(r['mesh']),name(r['reference']),name(r['fine']),*[pct(max(max(x[k]) for x in q)) for k in ['space','time']],
                         num(r['elapsed']),*[num(r['cost'].get(k)) for k in ['full','pod','snapshots']]])
        reg=test['freeze']
        for a,r in dev.items():
            for key,b in r['floors'].items():
                floor.append([d,key,pct(b),pct(r['screen'][key+'_64_16']['peak'])])
            for ident,t in r.get('attempts',{}).items():
                scr=r['screen'][ident+'_64_16']
                tries.append([d,ident,count(t['positions']),count(t['points']),count(t['stage']),scr['cases'],
                              pct(scr['peak']) if scr['peak']!=1.e99 else 'nonfinite', 'yes' if scr['unstable'] else 'no'])
            for key,t in r['rules'].items():
                rec=t['rule']
                v=rec.get('v',[])
                same='—' if not v else ('same' if set(v[0]['ids'])==set(v[1]['ids']) else 'distinct')
                weights=[w for q in ([rec['x']] if rec else [])+v for w in q.get('w',[])]
                rule.append([d,key,count(t['positions']),'/'.join(str(len(z['ids'])) for z in v) or '—',same,count(t['points']),
                            count(t['stage']),num(min(weights,default=None)),num(max(weights,default=None)),num(t['fit_seconds']),
                            num(expense([*key.split('_'),64],test,dev))])
        for label,views in panels.items():
            threshold=LEVELS[label]
            for mode,groups in views.items():
                for batch,methods in groups.items():
                    for meth,q in methods.items():
                        totals['matches']+=int('ratio' in q)
                        summary.append([d,pct(threshold),mode,batch if batch!='0' else 'best',meth,q['key'],num(q['ms']),
                                    pct(q['med']),pct(q['peak']),ci(q),num(q.get('setup')),count(q.get('pay'))])
            for tag,u in doc['points'][pp][label].items():
                id=u['key']
                settings=[v for k,v in test['times'].items() if k.startswith(id+'_') and v['mode']=='dense'
                          and reg['dev'][k.rsplit('_',2)[0]]<=.8*threshold]
                worst=[v['peak'] for v in settings]
                fail.append([d,pct(threshold),id,count(u['points']),pct(u['dev']),len(settings),
                             sum(x>threshold for x in worst),pct(min(worst)),pct(max(worst))])
        for k,t in test['times'].items():
            totals['calls']+=1
            gate=reg['dev'][k.rsplit('_',2)[0]]
            met=[pct(level) for level in LEVELS.values() if gate<=.8*level and t['peak']<=level]
            a=np.asarray(t['timing'])
            clocks.append([d,k,pct(gate),pct(t['med']),pct(t['peak']),', '.join(met) or 'none',num(t['ms']),
                           int((a>3*np.median(a,axis=0)).sum()),num(t['bytes']/1e9)])
        for k,(cause,size) in test['omitted'].items():
            totals['omitted']+=1
            missing.append([d,k,cause,num(size/1e9)])
    for label,fits in doc['fits'].items():
        for tag,models in fits.items():
            for what,b in models.items():
                growth.append([pct(LEVELS[label]),tag,what,' / '.join(map(num,b['coeff'])),num(b['residual']),num(b['loo'])])
    intro+=['## Sources and controls','',
            'Training and reference meshes give position then velocity side. Space and time gaps are the largest differences on the refinement probes. '
            'Elapsed includes search or timing. Full is basis and operator construction with training data. POD includes full and only counts as a POD cost in the POD jobs. Library is the extra snapshot projection for data-driven rules. All durations here are seconds.','']
    table(intro,['D','Tag','Job','Commit','Cases','Seeds','Train','Reference','Fine','Space','Time','Elapsed','Full','POD','Library'],base)
    intro+=['## Projection and rollout','',
            'Floor is the worst least-squares error in the indicated factor span. Rollout uses every training position at the screening time step. The two maxima can occur on different cases.']
    table(intro,['D','Support','Floor','Rollout'],floor)
    intro+=['## Sample construction','',
            'The solver name is followed by position rank, velocity rank and side or pivot budget. The joint code packs the position budget times ten thousand plus the largest velocity budget. '
            'Positions and velocity counts are actual retained indices. Joint points count distinct phase pairs. Weight extrema refer to individual nonnegative factors. Fit excludes the library, total includes the library where used and the base model.']
    table(intro,['D','Rule','Positions','Velocities','Supports','Points','Stage work','Min weight','Max weight','Fit s','Total s'],rule)
    intro+=['## Accuracy of the smallest passing rules','',
            'Dev is the development maximum at screening. Each test entry covers all dense settings using the selected support that passed the development gate, including alternate precisions, steps and batches. Misses count settings with at least one test failure.']
    table(intro,['D','Target','Rule','Points','Dev','Test settings','Misses','Best maximum','Worst maximum'],fail)
    intro+=['## Sample searches','',
            'Screens can stop on the first miss. A partial peak gives a lower bound. Unstable denotes a nonfinite result or error above unity.']
    table(intro,['D','Trial','Positions','Points','Stage work','Cases','Peak','Unstable'],tries)
    intro+=['## Log fits','',
            'Dimension and rank have one multiplier. Geometric lists prefactor then base per phase dimension. Errors are exponentiated root mean square log errors. Leave out one dimension at a time for the last column.']
    table(intro,['Target','Rule','Predictor','Parameters','Fit factor','Held-out factor'],growth)
    intro+=['## Fastest eligible configurations','',
            'Best permits different batches for each method. The ratio is the minimum grid time divided by the row time, with the paired percentile interval. Payback is in queries, excluding search. A dash means no positive savings or no eligible grid.']
    table(intro,['D','Target','Service','Batch','Method','Setting','ms','Median','Worst','Grid / row','Setup s','Payback'],summary)
    if missing:
        intro+=['## Memory exclusions','']
        table(intro,['D','Setting','Gate','GB'],missing)
    intro+=['## Every timed setting','',
            'For a grid the first two numbers are the native position and velocity sides. The suffix gives precision in bits, steps per output interval, service and batch. Slow counts repetitions exceeding three times the group median. Memory is the compiled live estimate in decimal gigabytes.']
    table(intro,['D','Setting','Dev','Median','Worst','Targets met','ms','Slow','GB'],clocks)
    intro+=['## Glossary','',
            'D counts phase dimensions. Dev is the development cohort. EQ fits positive quadrature weights. DEIM uses interpolation from pivoted points. POD is the global proper orthogonal decomposition surrogate. A site is one physical location. A stage is one evaluation of the time derivative. A pivot is a selected column of the training matrix. A support is a set of selected indices. A batch shares one timed invocation.']
    emit('EMPIRICAL-MENU.md',intro)
    return totals
