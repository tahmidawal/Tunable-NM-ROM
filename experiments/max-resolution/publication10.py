"""Regenerate the prospective comparison and isolate older deliveries in a supplement."""
from collections import Counter,defaultdict
import argparse
import json
import re
from pathlib import Path
from statistics import median
import tempfile
from sealedstats import (A10,BATCHES,SELECTIONS,PLAN,load,exports,entries,ms,spread,worst,
                         brief,score,share,grid_errors,counts,eligible)
from tables import table,number,status
from analyze import seq,valid_split
import history7 as h
from legacy10 import factor,pc,margin
from sealedstats import Panel
from verify import digest,manifest
from verify10 import raw
import legacy10 as old
import figures10 as fig

SELECT={'blind':'Blind','oracle':'Oracle'}


def outcome(v):
    return v.verdict+(' '+factor(v.q) if v.q else '')


def duo(values,fmt=number):
    return ' / '.join(fmt(x) for x in values)


def headline(ps,rule,selection):
    pairs=[p.compare(k,rule,selection) for p,k in entries(ps)]
    groups=defaultdict(list)
    for B in BATCHES:
        a=[v.p.compare(v.name,rule,selection,B) for v in pairs]
        groups[tuple(v.verdict for v in a)].append(B)
    text=[]
    for verdicts,batches in groups.items():
        n=sum(v in ('model','standard','tie') for v in verdicts)
        which=' and '.join('single requests' if b==1 else f'batches of {b}' for b in batches)
        text.append(f"For {which}, both methods qualified in **{n} of {len(pairs)}** comparisons.")
        for verdict,label in [('model','The model led on '),('standard','The standard solver led on '),('tie','The methods tied on ')]:
            names=[v.label.lower() if v.p.tag in ('easy','shear','stream') else v.label for v,w in zip(pairs,verdicts) if w==verdict]
            if names:
                text.append(label+(' and '.join(names) if len(names)<3 else ', '.join(names[:-1])+', and '+names[-1])+'.')
    return ' '.join(text)


def main_table(ps,rule,selection):
    lines=[]
    for p,k in entries(ps):
        v=p.compare(k,rule,selection)
        row=[v.label,score(v.a),score(v.b),duo([ms(r,'output') for r in v.rows])]
        for B in BATCHES:
            q=p.compare(k,rule,selection,B)
            times,verdict=duo(q.t),outcome(q)
            if slower_batched_standard(q):
                times+=f"<br>S min {number(core(q.singles[1]))}"
                if q.q:
                    assert eligible(q.singles[1],rule)
                    verdict+=f"<br>S min {core(q.singles[1])/q.t[0]:.2f}×"
            row.extend([times,verdict])
        lines.append(row)
    return table(['Comparison','Model error','Standard error','Output ms M / S',
                  *[s for b in BATCHES for s in (f'B{b} ms M / S',f'B{b} verdict')]],lines)


def slower_batched_standard(v):
    return v.batch>1 and v.b and core(v.singles[1])<v.t[1]


def landau_batch(ps):
    p=next(p for p in ps if p.tag=='landau')
    v=p.compare('Model',batch=BATCHES[1])
    assert v.q and slower_batched_standard(v)
    best=min(v.t[1],core(v.singles[1]))
    return (f"On Landau the model’s advantage grew from {factor(p.compare('Model').q)} for single requests "
            f"to **{best/v.t[0]:.2f}×** at batch {v.batch}. The model took {number(v.t[0])} ms per request. "
            f"The standard solver was faster running one request at a time ({number(best)} ms) "
            f"than in batches ({number(v.t[1])} ms). Batching both gives {factor(v.q)}.")


def transitions(ps,rule,selection):
    rows=[]
    for p,k in entries(ps):
        one=p.compare(k,rule,selection)
        for b in BATCHES[1:]:
            many=p.compare(k,rule,selection,b)
            if one.verdict==many.verdict:
                continue
            rows.append([one.label,b,outcome(one),outcome(many),score(many.a),score(many.b)])
    if not rows:
        return 'The timing and qualification verdicts agree across all measured batch sizes.'
    return table(['Changed comparison','Batch size','Single','At batch size','Batch model error','Batch standard error'],rows)


def delivery(ps):
    rows=[]
    for p,k in entries(ps):
        v=p.compare(k)
        rows.append([v.label,p.K,p.label(p.n),duo(v.t),duo([ms(x,'output') for x in v.rows]),
                     duo([ms(x) for x in v.rows]),duo([share(x) for x in v.rows],pc)])
    return table(['Comparison','K','n','Before output ms M / S','Output ms M / S','Total ms M / S','Output share M / S'],rows)


def overhead(ps,rule,selection):
    rows=[]
    for p in ps:
        for k in [*p.models,'Standard']:
            v=p.compare(k if k!='Standard' else p.models[0],rule,selection)
            i=int(k=='Standard')
            one=v.rows[i]
            if not one:
                continue
            row=[p.name_for(k) if i==0 else p.name,brief(one),number(v.t[i])]
            for B in BATCHES[1:]:
                b=p.rows.get((v.keys[i],B))
                if b and b['accepted'] and one['accepted']:
                    gain=v.t[i]/ms(b,'core')
                    row+=[number(ms(b,'core')),factor(gain)+(' ↑' if gain>=2 else '')]
                else:
                    row+=['—','—']
            rows.append(row)
    return table(['Problem','Setting','Single ms',*[x for b in BATCHES[1:] for x in (f'B{b} ms','Gain')]],rows)


def sensitivity(ps):
    weak=[]
    strong=[]
    B=BATCHES[1]
    for p in ps:
        for k in [*p.models,'Standard']:
            i=int(k=='Standard')
            a=p.compare(k if i==0 else p.models[0])
            b=p.rows.get((a.keys[i],B))
            if a.rows[i] and a.rows[i]['accepted'] and b and b['accepted']:
                name=(p.name_for(k) if not i else p.name.split(' · ')[-1]+' standard')
                (strong if a.t[i]>=2*ms(b,'core') else weak).append(name)
    return (f"Batch {B} at least doubled throughput on {len(strong)} of {len(strong)+len(weak)} measured blind paths. "
            "These single-query timings are sensitive to dispatch overhead or low GPU utilization. A batch also changes kernel efficiency and iterative work, so the test cannot isolate dispatch time. "
            "The table marks these paths with ↑. The common three-dimensional flow comparator is counted once. Accuracy misses are included in this engineering check.")


def traversal(ps):
    rows=[]
    for p in ps:
        for k,g in p.rank.items():
            data=[r for r in p.ids.values() if r['dev'] and (r['method'] if r['model'] else 'Standard')==k]
            tests=[p.rows[x,1] for x in g['order']]
            def pick(x):
                return (x+' · '+brief(p.ids[x])) if x else '—'
            rows.append([p.name,k,len(data),len(g['order']),len(tests),sum(eligible(r,'strict') for r in tests),
                         sum(eligible(r,'median') for r in tests),pick(g['blind']),pick(g['strict']),pick(g['median'])])
    return table(['Family','Side','Screened','Dev passes','Evaluated','Both pass','Median passes','Blind','Strict oracle','Guarded median oracle'],rows)


def settings(p):
    rows=[]
    for k,g in p.rank.items():
        chosen={x for x in (g['blind'],g['strict'],g['median']) if x}
        for source in g['order']:
            if source not in chosen:
                continue
            dev=p.ids[source]
            labels=seq(name for key,name in [('blind','blind'),('strict','strict oracle'),('median','guarded median oracle')] if g[key]==source)
            r=p.rows[source,1]
            a=grid_errors(r)
            rows.append([k,source,labels,brief(r),r['rule'] or '—',r['work'] or 'parameters',
                         number(ms(dev,'core')),score(dev),number(ms(r,'core')),score(r),
                         duo(a,pc) if len(a) else '—',counts(r)])
    return table(['Side','ID','Selection','Setting','Quadrature','Input','Dev ms','Dev error','Eval ms','Eval error',
                  'Aligned / displaced','Iterations per step'],rows)


def detail(p):
    rows=[]
    split=[]
    for name,g in p.rank.items():
        for source in g['order']:
            if source not in [g['blind'],g['strict'],g['median']]:
                continue
            for B in BATCHES:
                r=p.rows.get((source,B))
                if not r:
                    continue
                rows.append([name,source,r['id'],B,number(ms(r,'native')),number(ms(r,'convert')),number(ms(r,'core')),
                             pc(spread(r,'core')),score(r),number(ms(r,'output')) if B==1 else '—',
                             number(ms(r)) if B==1 else '—',pc(share(r)),counts(r)])
                if B==1 and r['model']:
                    vals=[number(ms(r,k)) for k in ('encode','solve','bank')] if valid_split(r) else ['—']*3
                    split.append([source,brief(r),*vals,number(ms(r,'native')),pc(r.get('gap'))])
    result=[table(['Side','ID','Cell','Batch','Native','Convert','Core','Spread','Error','Output','Total','Share','Iterations per step'],rows)]
    if split:
        result.append(table(['ID','Model','Encode','Solve','Evaluate bank','Native','Full-query split gap'],split))
    return '\n\n'.join(result) if rows else 'No side passed development.'


def allocations(ps,stats):
    rows=[]
    for p in ps:
        d=p.data
        dev,ev=[d['cohorts'][k] for k in ('dev','eval')]
        t=[a['minimum'] for group in [dev,ev] for a in group['training']]
        rows.append([p.name,f"[{d['job']}]({p.path})",p.K,p.label(p.n),p.cfg['score'],duo(p.cfg['ref'],str),dev['seed'],ev['seed'],
                     seq(p.cfg['train']),f"{min(t):.4g}",f"{d['separation']:.4g}",pc(p.gap('dev')),pc(p.gap('eval'))])
    return table(['Family','Job','K','n','Aligned side','Reference side / steps','Dev seed','Eval seed','Training seeds',
                  'Min training distance','Min cohort distance','Dev reference gap','Eval reference gap'],rows)


def rejects(ps):
    rows=[]
    for p in ps:
        for dev in (True,False):
            trials=[r for r in p.ids.values() if r['dev']==dev]
            bad=Counter(status(r) for r in trials if not r['accepted'])
            phase='development' if dev else 'evaluation and batching'
            rows.append([p.name,phase,len(trials),sum(bad.values()),seq(k+' ('+str(v)+')' for k,v in bad.items()),
                         seq(r['id'] for r in trials if r.get('gap',0)>PLAN['additivity'])])
    return table(['Family','Block','Cells','Rejected','Reason','Splits above tolerance'],rows)


def audit(stats,ps):
    z=[s for s in stats if 'accepted' in s]
    gaps=[r['gap'] for p in ps for r in p.ids.values() if r.get('gap') is not None and r['accepted']]
    return (f"Numerical checks admitted {sum(s['accepted'] for s in z):,} cells and rejected {sum(s['rejected'] for s in z):,}. "
            f"On {sum(s['replays'] for s in z):,} saved returns, the largest reconstruction discrepancy was {max(s['job_max'] for s in z):.3g}. "
            f"Independent local scoring differed by at most {max(s['local_max'] for s in z):.3g}. "
            f"Deliberately swapping cases or shifting times changed scores by at least {min(s['swap_min'] for s in z):.3g} and {min(s['shift_min'] for s in z):.3g}, "
            f"respectively, above the required {PLAN['negative']:g}. The maximum accepted stage-sum gap was {pc(max(gaps,default=None))}.")


def memory(ps):
    rows=[[p.name,x['source'],brief(p.ids[x['source']]),x['batch'],number(x['GB'])] for p in ps for x in p.data['skipped']]
    if rows:
        return table(['Family','ID','Setting','Omitted batch','Estimated GB'],rows)
    return 'Every selected setting fit both vectorized batches.'


def path_cases(p):
    text=[f"## {p.name}",
          f"Job [{p.data['job']}]({p.path}) used {A10['dev']} development and {A10['test']} evaluation cases. "
          f"The common side was {p.K} and the requested side was {p.label(p.n)}. "
          "All times are milliseconds per request. IDs link the selected settings to development cells.",
          *([settings(p),detail(p)] if any(g['blind'] for g in p.rank.values()) else
            [f"No setting passed on {A10['dev']} development cases. The evaluation draw was generated and no solver ran on it."])]
    if p.study=='A10':
        for k in p.models:
            text.append(h.plot('a10-'+p.tag+'-'+k.lower(),p.name_for(k)+' timing and accuracy'))
    return '\n\n'.join(text)


def development(p,k):
    return [r for r in p.ids.values() if r['dev'] and r['accepted'] and
            (r['method'] if r['model'] else 'Standard')==k]


def core(r):
    return ms(r,'core')


def misses(r):
    return [i for i,x in enumerate(r['peaks']) if x>A10['target']]


def viscosity(p,r,i):
    params=p.data['cohorts']['dev' if r['dev'] else 'eval']['parameters']
    return params['nu'][i] if p.tag=='b3' else params[i][-1]


def miss_note(v,i):
    """Describe the actual blind miss or the closest observed worst if no choice exists."""
    if v.ok[i]:
        return 'pass'
    p=v.p
    r=v.rows[i]
    if r is None:
        if not v.groups[i]['order']:
            pool=development(p,v.name if i==0 else 'Standard')
        else:
            pool=[p.rows[x,1] for x in v.groups[i]['order'] if p.rows[x,1]['accepted']]
        r=min(pool,key=worst)
    j,=misses(r)
    phase='development' if r['dev'] else 'sealed'
    return (f"{v.reason(i)} · {brief(r)} · {phase} case {j} "
            f"($\\nu={viscosity(p,r,j):.5g}$) · {pc(worst(r))} "
            f"(+{100*(worst(r)-A10['target']):.3f} pp)")


def why(ps,rule,sel):
    blocked=[]
    for p,k in entries(ps):
        v=p.compare(k,rule,sel)
        if v.q is None:
            blocked.append([v.label,miss_note(v,0),miss_note(v,1)])
    if not blocked:
        return f"All pairs qualified after the {A10['dev']}-case development screen."
    return (f"**One case out of {A10['dev']} exceeded {pc(A10['target'])} for each failed setting below.** "
            f"Development and sealed cohorts each have {A10['dev']} cases. Case indices start at zero within each cohort. "
            "If a side had no pass, its row shows the smallest worst error in the failed phase for diagnosis. "
            "The excess is in percentage points (pp). $\\nu$ is viscosity.\n\n"+
            table(['No paired time at target','Model','Standard'],blocked))


def initial_error(r,i):
    return max(z['errors'][0] for z in r['runs'] if z['case']==i and z['part']=='total')


def miss_details(ps,extra):
    hard=next(p for p in ps if p.tag=='hard')
    span,standard=hard.compare('Span').rows
    head=hard.compare('Head').a
    j,=misses(span)
    assert misses(head)==misses(standard)==[j]
    nu=viscosity(hard,span,j)
    assert nu==min(a[-1] for a in hard.data['cohorts']['eval']['parameters'])
    large=min((hard.rows[x,1] for x in hard.rank['Span']['order']),key=worst)
    burger=[min(development(next(p for p in panels if p.tag==tag),'Model'),key=worst)
            for panels,tag in [(extra,'b2'),(ps,'b3')]]
    models=burger+[large]
    fits=[initial_error(r,misses(r)[0]) for r in models]
    errors=[worst(r or min(development(p,name),key=worst))-A10['target']
            for p,k in entries(ps) if p.compare(k).verdict=='neither'
            for name,r in zip((k,'Standard'),p.compare(k).rows)]
    value,exponent=f'{nu:.1e}'.split('e')
    return (f"The primary misses were {100*min(errors):.3f}–{100*max(errors):.3f} pp over the limit. "
            f"In NS 3D, sealed case {j} had the lowest drawn viscosity, $\\nu\\approx {value}\\times 10^{{{int(exponent)}}}$, near the family minimum. "
            f"Bank-only, learned head and spectral errors on that same case were {duo([worst(r) for r in (span,head,standard)],pc)}. "
            f"The blind bank-only and head fits at time zero were {pc(initial_error(span,j))} and {pc(initial_error(head,j))}. "
            f"On the difficult draws, initial errors for the full-width Burgers square, primary Burgers cube and widest NS span "
            f"were {duo(fits,lambda x:f'{100*x:.2f}%')}, respectively. The bank already fit the initial fields well below the target. "
            "The misses arose at later times. These measurements cannot separate the growth of initial error from error introduced during evolution.")


def strict_oracle(ps):
    h=next(p for p in ps if p.tag=='hard')
    v=h.compare('Span','strict','oracle')
    pool=[h.rows[x,1] for x in h.rank['Span']['order']]
    best=min(pool,key=worst)
    first=h.compare('Span').a
    limits=development(h,'Span')
    assert best['width']==max(r['width'] for r in limits) and best['steps']==max(r['steps'] for r in limits)
    assert v.verdict==h.compare('Head','strict','oracle').verdict=='standard only'
    n=sum(len(g['order']) for p in ps for g in p.rank.values())
    return (f"**NS 3D’s “standard only” result depends on where the model menu ended.** "
            f"The oracle searched only the {n} primary development passes across all families. "
            f"{brief(v.b)} passed at {core(v.b):.1f} ms. "
            f"The sealed worst for the bank-only model fell from {pc(worst(first))} at width {first['width']} and {first['steps']} steps "
            f"to {pc(worst(best))} at the upper limits of width {best['width']} and {best['steps']} steps. "
            "The search ended while that error was still falling. Performance beyond those limits is unknown.")


def dev_median(ps):
    lines=[]
    for p,k in entries(ps):
        a,b=[min((r for r in development(p,name) if r['error']<=A10['target']),key=core)
             for name in (k,'Standard')]
        lines.append([p.name_for(k),brief(a),number(core(a)),score(a),brief(b),number(core(b)),score(b),
                      f"{core(b)/core(a):.2f}×"])
    return '\n\n'.join([
        '## Median-only selection and scoring',
        f"**In-sample on the {A10['dev']} development cases, not run on sealed cases.** "
        f"On each side choose the fastest numerically accepted setting with development median ≤ {pc(A10['target'])}. "
        f"Drop both the {pc(A10['margin'])} margin and the worst-case guard. "
        "These single-query times through the common grid and errors come from the same development runs. "
        "The selection rule has no sealed test, even where a setting also appeared in the guarded study.",
        table(['Problem','Model','Model ms','Median / worst','Standard','Standard ms','Median / worst','Standard / model'],lines)])


def guarded_note(ps):
    hard=next(p for p in ps if p.tag=='hard')
    choices=development(hard,'Standard')
    loose,buffered=[min((r for r in choices if r['error']<=t),key=core) for t in (A10['target'],A10['margin'])]
    span=hard.compare('Span','median')
    head=hard.compare('Head','median')
    batch=hard.compare('Span','median',batch=BATCHES[1])
    return (f"Both sides still had to pass the {A10['dev']}-case development screen "
            f"(median ≤ {pc(A10['margin'])} and worst ≤ {pc(A10['target'])}). Only the sealed scoring rule changes. "
            f"The NS 3D single-query ratios of {span.q:.2f}× for bank-only and {head.q:.2f}× for the head, "
            f"and the raw batch-{batch.batch} bank-only ratio of {batch.q:.1f}×, use {brief(span.b)}. "
            f"Keeping the median margin alone would have selected {brief(buffered)}. "
            f"With just the {pc(A10['target'])} median target, {brief(loose)} took {core(loose):.1f} ms on development "
            f"but reached {pc(worst(loose))} on its worst draw. The worst-case guard forced the more expensive comparator.")


def previous_matches():
    # The earlier v2 study pools repetitions of the timed cases and scores all cases.
    ratios=[]
    for path in sorted(Path('../conv-ns3d/v2/runs').glob('pair*_1/archive/output/result.json')):
        d=json.loads(path.read_text())
        assert digest(path)==path.with_name('COMPLETE').read_text().strip()
        key=min(d['panels'],key=lambda x:int(x.split('_')[1]))
        panel=d['panels'][key]
        model=panel['rows']['r128_head']
        def error(row):
            return median(s['e'] for s in row['scores'])
        def runtime(row):
            return median(t for case in row['timed'].values() for t in case['ms'])
        standard=min(runtime(r) for name,r in panel['rows'].items()
                     if name not in panel['settings'] and all(not s.get('failed') and s['e']<=1 for s in r['scores'])
                     and error(r)<=error(model))
        ratios.append(standard/runtime(model))
        width=panel['settings']['r128_head']['rank']
        spacing=d['config']['T']/int(key.split('_')[1])
    return width,spacing,ratios


def matched_note(ps):
    hard=next(p for p in ps if p.tag=='hard')
    def bounds(k):
        best=float('inf')
        ratios=[]
        for r in sorted(development(hard,k),key=lambda x:(core(x),x['error'])):
            if r['error']>=best:
                continue
            best=r['error']
            t=min(core(s) for s in development(hard,'Standard') if s['error']<=best)
            ratios.append(t/core(r))
        return ratios
    def interval(vals):
        return f'{min(vals):.1f}–{max(vals):.1f}×'
    width,spacing,prior=previous_matches()
    return (f"**Why the earlier NS 3D results differ.** For each model, keep development settings that improve median error "
            "over every faster setting. For each one, find the fastest spectral solver with the same or lower median error. "
            f"Across this full range, including medians above {pc(A10['target'])}, the bank-only model was {interval(bounds('Span'))} "
            f"faster and the head {interval(bounds('Head'))} faster before shared output. "
            f"This is consistent in scale with the [earlier NS 3D study](../conv-ns3d/v2/MATCHES.md), "
            f"which reported a provisional {interval(prior)} for the accurate width-{width} head at output spacing {spacing:g}, including delivery. "
            f"Matching typical errors asks a different question from requiring every case to stay within {pc(A10['target'])}.")


def diagnostics(ps):
    rows=[]
    for p in ps:
        for k,g in p.rank.items():
            candidates=[r for r in p.ids.values() if r['dev'] and
                        (r['method'] if r['model'] else 'Standard')==k and r['accepted']]
            if not candidates:
                rows.append([p.name,k,A10['dev'],'none accepted',*['—']*5])
                continue
            near=min(candidates,key=lambda r:max(r['error']/A10['margin'],worst(r)/A10['target']))
            chosen=p.ids.get(g['blind'])
            r=chosen or near
            data=[x for x in p.ids.values() if x['dev'] and x['method']==r['method']]
            limits=[]
            for f in ('width','mesh','steps'):
                if not r[f]:
                    continue
                values={x[f] for x in data}
                if r[f] in {min(values),max(values)}:
                    limits.append(f+' '+('fixed' if len(values)==1 else 'min' if r[f]==min(values) else 'max'))
            e=p.rows.get((r['id'],1))
            rows.append([p.name,k,A10['dev'],'blind' if chosen else 'dev only',brief(r),score(r),
                         seq(limits) if limits else 'inside',score(e),
                         factor(e['error']/r['error']) if e and e['error'] is not None and r['error'] else '—'])
    return table(['Problem','Side','Dev cases','Use','Setting','Dev error','Menu limits','Eval error','Eval / dev median'],rows)


def difficult_cases(ps):
    rows=[]
    for p in ps:
        for k,g in p.rank.items():
            core=[r for r in p.ids.values() if r['dev'] and r['accepted'] and
                  (r['method'] if r['model'] else 'Standard')==k and r['error']<=A10['margin']]
            misses=[r for r in core if worst(r)>A10['target']]
            assert len(core)-len(misses)==len(g['order'])
            def failures(r):
                return [i for i,a in enumerate(r['peaks']) if a>A10['target']]
            counts=Counter(i for r in misses for i in failures(r))
            ev=p.rows.get((g['blind'],1))
            rows.append([p.name,k,len(core),len(misses),seq(f"{i} ({n})" for i,n in counts.most_common(3)),
                         len(failures(ev)) if ev and ev['accepted'] else '—'])
    return '\n\n'.join([
        f"Among settings meeting the {pc(A10['margin'])} median limit, the worst-case guard can reject many settings because of the same draw. "
        "The development column lists the most frequent case indices and the number of settings they ruled out. "
        "A setting can miss multiple cases. Indices start at zero and refer to the local cohort. No case was dropped.",
        table(['Problem','Side','Dev median passes','Rejected by worst','Dev case (settings)','Blind eval cases over target'],rows)])


def spectral_gap(ps):
    p=next(p for p in ps if p.tag=='hard')
    grouped=defaultdict(list)
    for r in p.ids.values():
        if r['dev'] and not r['model']:
            grouped[r['mesh']].append(r)
    lines=[]
    for m,group in sorted(grouped.items()):
        eligible=[r for r in group if r['screen']]
        accepted=[r for r in group if r['accepted']]
        safest=min(accepted,key=worst,default=None)
        fastest=min(eligible,key=lambda r:ms(r,'core'),default=None)
        lines.append([m,len(group),len(group)-len(accepted),safest['steps'] if safest else '—',
                      score(safest),len(eligible),brief(fastest),number(ms(fastest,'core'))])
    choice=p.ids[p.rank['Standard']['blind']]
    first=min(m for m,g in grouped.items() if any(r['screen'] for r in g))
    smaller=max(m for m in grouped if m<first)
    return '\n\n'.join([
        "### What happened in the spectral gap?",
        f"The original timing gap mattered because a cheaper passing solver could have changed both flow comparisons. "
        f"On the {A10['dev']} new development cases, no spectral grid through side {smaller} qualified. "
        f"The first qualifying side was {first}. The fastest guarded choice was {brief(choice)}. "
        "Each row gives the errors at the smallest observed worst case and the fastest passing development setting, if any. "
        "Numerical rejections stay in the number tested.",
        table(['Side','Tested','Rejected','Steps minimizing worst','Median / worst','Dev passes','Fastest pass','Core ms'],lines)])


def timing_stats(ps,rule,sel):
    lines=[]
    for p,k in entries(ps):
        v=p.compare(k,rule,sel)
        line=[v.label]
        for B in BATCHES:
            q=p.compare(k,rule,sel,B)
            line.extend([duo(q.s,pc),pc(q.band),margin(q.margin)])
        lines.append(line)
    return table(['Comparison',*[f'B{b} '+x for b in BATCHES for x in ('spread M / S','band','margin')]],lines)


def protocol(ps):
    cube=next(p for p in ps if p.tag=='b3')
    hard=next(p for p in ps if p.tag=='hard')
    W=sorted({r['width'] for r in cube.ids.values() if r['dev'] and r['width']})
    grid=sorted({r['mesh'] for r in hard.ids.values() if r['dev'] and not r['model']})
    schedule=defaultdict(set)
    for r in hard.ids.values():
        if r['dev'] and not r['model']:
            schedule[r['mesh']].add(r['steps'])
    side=max(schedule,key=lambda m:len(schedule[m]))
    return '\n\n'.join([
        f"The [registered amendment](DESIGN.md) and [search menu](selection10.json) fix the cases, methods and timing rules. "
        f"The Burgers cube uses widths {seq(W)}. Spectral flow in the cube uses sides {seq(grid)}. "
        f"At side {side} it tests {seq(sorted(schedule[side]))} nominal steps. Off-schedule output times incur linear interpolation. "
        "The bank is frozen. The narrow gaps in its stored Burgers coefficient spreads use adjacent-width averages for the trust radius. "
        "Both sides start with inputs on their own working grids or, for the kinetic problems, with parameters.",
        f"Each family runs in one isolated H200 job. Every setting runs on the same {A10['dev']} development cases. "
        f"Require numerical acceptance, median error ≤ {pc(A10['margin'])} and worst error ≤ {pc(A10['target'])}. "
        "Rank by the single-request median through the common grid, pooling standard methods for that problem. Exact ties follow menu order. "
        "Record the ordered lists and first choices in `frozen.json` and log its hash before generating any evaluation references. "
        f"Run all development passes once, in development time order, on {A10['test']} fresh paired cases. "
        "Each setting gets its own clock repetitions within that run. No cases are discarded. The two flow models in the cube share the exact same standard run.",
        r"""~~~mermaid
flowchart LR
    A[Screen both sides on development cases] --> B[Freeze order and first choices]
    B --> C[Generate fresh evaluation cases]
    C --> D[Run every eligible setting once]
    D --> E[Report frozen choices including misses]
    D --> F[Find the fastest observed passes]
    E --> G[Measure fixed choices in batches]
    F --> G
    classDef blind fill:#d6f0ef,stroke:#16635f
    classDef optimistic fill:#fff0d6,stroke:#9a5f0c
    class B,E blind
    class F optimistic
~~~""",
        "Each method pays to convert its computed field to the same intermediate grid of side $K$. "
        "Output measures exactly the same interpolation from that grid to the requested side $n$, separately for each method. "
        "Burgers uses cubic interpolation with one-sided wall stencils. Other problems use periodic Fourier interpolation with the Nyquist mode split. "
        "The single-query total includes both parts. Medians of components can differ from the median total.",
        f"Compile and warm up each shape. Burn for {PLAN['burn']} seconds before each timed block. "
        f"Use float64, highest matrix multiplication precision and {A10['reps']} synchronized repetitions. "
        "Take the median over repetitions then cases. Check the sum of encode, solve and decode through delivery against the independent total clock. "
        f"Suppress stage splits if the discrepancy exceeds {pc(PLAN['additivity'])}. "
        "Exclude initialization of fixed geometry, compilation, score checks and copies to the host.",
        f"Batch {BATCHES[1]} processes the full evaluation cohort. Batch {BATCHES[2]} repeats those inputs {BATCHES[2]//A10['test']} times, adding no independent cases. "
        "Divide synchronized vectorized time by the batch count. Each member undergoes the same delivery and scoring outside this clock. "
        f"Skip a larger batch if the [workspace estimate](menu10.py) exceeds {A10['memory_limit_gb']} decimal GB.",
        memory(ps),
        r"Spread is the median over cases of $(\max t-\min t)/\mathrm{median}(t)$ across repetitions. "
        f"The tie factor is one plus the larger of {pc(A10['floor'])} and {A10['spread_factor']} times the higher of the two spreads. "
        "Times within that factor in either direction are tied. A batch shares one clock across its members. "
        "The band describes observed timing variation. It does not quantify population uncertainty."])


def scoring(ps,stats):
    kin=[p for p in ps if p.d==4]
    kinetic=kin[0].cfg
    largest=max(p.gap('eval') for p in kin)
    return '\n\n'.join([
        f"Every job regenerated its cases from recorded seeds. Training seeds differ from both new seeds in all {len(ps)} families. "
        "Regenerating training parameters found no common draw. The development and evaluation cohorts are also disjoint from each other and the previous A7 cases. "
        "Distances are minimum pairwise maximum coordinate differences. The training column takes the minimum across both new cohorts. "
        "Seeds are public for reproducibility. Program order enforces the separation.",
        allocations(ps,stats),
        r"""For each case take the maximum over positive output times $j$ and both sampled lattices $\ell$.
$$e=\max_{j,\ell}\frac{\|y_{j,\ell}-r_{j,\ell}\|_2}{D_{j,\ell}}.$$
Here $y$ is the delivered field and $r$ is the numerical reference. For fluids $D_{j,\ell}=\|r_{0,\ell}\|_2$. For Vlasov–Poisson $D_{j,\ell}=\|r_{j,\ell}-F_\ell\|_2$ uses the analytic equilibrium $F$. The aligned lattice includes both wall endpoints for Burgers. The displaced lattice has half the nominal side, shifted along each axis to sample between source nodes. Aligned and displaced columns show separate medians. The combined score takes the larger error within each case before aggregating.""",
        f"† marks a delivery with no finer spatial reference. A kinetic reference of side {kinetic['ref'][0]} is checked against side {kinetic['second']} at the same step count. "
        f"The largest evaluation discrepancy is {pc(largest)}. An exclamation mark flags disagreement above {pc(A10['ref_warning'])}. "
        "These checks cannot exclude shared time-step bias. Prior Landau scores above the earlier reference side could not resolve an accuracy claim there. "
        "We withdraw the first study’s aligned-only coarse-source kinetic errors as evidence about the interpolated field. "
        "Sampling a finite reference shows consistency at those nodes. It cannot certify the entire larger grid."])


def progress(stats,prior):
    now=sum(s['seconds'] for s in stats)
    used=now+sum(s['seconds'] for s in prior)
    assert used<=PLAN['budget']
    return (f"The new study used {len(stats)} Tufts H200 allocations ({seq(s['job'] for s in stats)}) "
            f"for {now/3600:.4f} GPU-hours. All {len(stats)+len(prior)} attempts together used {used/3600:.4f} of "
            f"{PLAN['budget']/3600:g} GPU-hours, leaving {(PLAN['budget']-used)/3600:.4f}. "
            "Times come from Slurm elapsed seconds, including failed attempts. "
            "Each job ran under `/cluster/tufts/paralab/tawal01/max-resolution/`. Checksums and deletion receipts are archived.")


def restart(stats,ps):
    failure=next(s for s in stats if s.get('failed_shape'))
    retry=next(p for p in ps if p.cfg.get('retry'))
    shape=' × '.join(map(str,failure['failed_shape']))
    return (f"Landau job {failure['job']} exhausted memory during warm-up of the vectorized conversion. "
            f"Autotuning a float64 transpose of shape {shape} needed another {failure['failed_bytes']/1e9:.5f} GB. "
            "We excluded the entire allocation, including its completed single requests. "
            f"Amendment A11 reserves {retry.cfg['retry']['buffers']} common-grid buffers for that conversion. "
            f"Job {retry.data['job']} repeated the full study with new disjoint development and evaluation draws. "
            "Only that job contributes to the primary Landau comparisons.")


def landau_check(stats,ps):
    """Corroboration from completed singles in the excluded attempt, never a selectable row."""
    s=next(s for s in stats if s.get('failed_shape'))
    root=Path('runs')/s['attempt']/'archive'
    f=root/'output/result.json'
    frozen=f.with_name('frozen.json')
    hashes=manifest(root/'ARCHIVE.sha256')
    assert digest(f)==hashes['output/result.json'] and digest(frozen)==hashes['output/frozen.json']
    p=Panel(json.loads(f.read_text()),f)
    assert s['status']=='FAILED' and p.data['job']==s['job'] and p.data['frozen_sha']==digest(frozen)
    lock=json.loads(frozen.read_text())['rank']
    v=p.compare('Model')
    replacement=next(x for x in ps if x.tag=='landau').compare('Model')
    assert v.q and v.keys==[lock[k]['blind'] for k in ('Model','Standard')]
    for a,b in zip(v.rows,replacement.rows):
        assert a['batch']==1 and not a['dev'] and brief(a)==brief(b)
        assert len(a['peaks'])==A10['test'] and abs(raw(a)[0]-core(a))<1e-10
    return (f"**Corroboration only.** Before the memory failure, [job {s['job']}]({f}) completed its sealed single requests "
            f"with the same blind choices as the replacement. {brief(v.a)} took {number(v.t[0])} ms "
            f"({score(v.a)} median / worst) and {brief(v.b)} took {number(v.t[1])} ms "
            f"({score(v.b)}), a **{v.q:.3f}×** model advantage. The jobs used different draws. "
            "These earlier times are excluded from the rankings, paired results and verification totals.")


def screening_count(ps):
    data=[r for p in ps for r in p.ids.values()]
    screened=sum(r['dev'] for r in data)
    passes=sum(len(g['order']) for p in ps for g in p.rank.values())
    tested=sum(not r['dev'] and r['batch']==1 for r in data)
    batches=len(data)-tested-screened
    assert tested==passes
    return (f"Of {screened} development settings, {passes} passed. All {tested} were evaluated, followed by "
            f"{batches} batch timings of selected settings. The oracle uses the fastest qualifying measured single-query time on the evaluation cases, "
            "even if a different setting passed earlier. It only searches the development passes.")


def boundary_result(ps,extra):
    by_tag={p.tag:p for p in extra}
    square=by_tag['b2']
    sq=square.compare('Model')
    cube=by_tag['b3'].compare('Model')
    shear=by_tag['shear'].compare('Model',batch=BATCHES[-1])
    assert sq.verdict=='standard only' and all(by_tag['b3'].compare('Model',batch=b).verdict=='standard' for b in BATCHES)
    assert shear.verdict=='model'
    original={p.tag:p for p in ps}
    sq_rows=development(original['b2'],'Model')+development(square,'Model')
    best=min(sq_rows,key=worst)
    assert best['width']==max(r['width'] for r in sq_rows) and worst(best)>A10['target']
    j,=misses(best)
    widths=[r['width'] for p in (original['b3'],cube.p) for r in development(p,'Model') if r['screen']]
    assert min(widths)==cube.a['width']
    batch=cube.p.compare('Model',batch=BATCHES[1])
    dev_model,dev_cc=[cube.p.ids[x] for x in cube.keys]
    primary=original['b3']
    delays=[core(primary.rows[x,1])/core(primary.ids[x])-1 for x in primary.rank['Standard']['order']]
    return '\n\n'.join([
        f"**Burgers 2D.** The frozen bank missed the strict rule at every tested width. Even at full width {best['width']}, "
        f"development case {j} reached {pc(worst(best))}. The other {A10['dev']-1} cases at this setting passed. "
        f"Only {brief(sq.b)} among the blind choices passed on the new evaluation draw.",
        f"**Burgers 3D.** The first tested width to clear development was {min(widths)}. "
        f"{brief(cube.a)} and {brief(cube.b)} both passed on the sealed draw. "
        f"The model took {1/cube.q:.2f}× as long as CC for single requests and {1/batch.q:.2f}× as long per query at batch {batch.batch}.",
        f"The CC slowdown between phases is unexplained. Across the {len(delays)} primary cube schedules retested, "
        f"evaluation times were {min(delays):.0%}–{max(delays):.0%} higher than development times. "
        f"In the separate boundary job, {brief(dev_cc)} rose from {number(core(dev_cc))} to {number(core(cube.b))} ms "
        f"({core(cube.b)/core(dev_cc)-1:.1%}). On development clocks for both methods, the model took "
        f"{core(dev_model)/core(dev_cc):.1f}× as long as CC. The phases used different draws, so timing drift and case difficulty are confounded.",
        f"**Double shear.** The model led at batch {shear.batch} by {factor(shear.q)} with the new grid and evaluation draw. "
        "The primary comparison tied there. Several settings still touch a tested limit."])


GLOSSARY=r"""## Glossary

- **Model, M, bank and R** mean the learned solver, its table abbreviation, its fixed set of basis functions and the number retained. Span fits coefficients from the equations. Head uses a learned coefficient map. Encode prepares the starting coefficients. Solve advances them. Bank evaluation turns coefficients into field values.
- **Standard, S and NS** mean the grid solver, its table abbreviation and Navier–Stokes flow. CC uses centered differences and Crank–Nicolson stepping, with shorter startup steps. Spectral or CN/AB2 evolves Fourier modes. Strip uses the repeated part of a shear flow. FD-FFT uses finite differences and a Fourier transform. Strang alternates particle transport and field updates.
- **Setting, mesh, quadrature and input** identify the method, width when applicable, source side / nominal steps, integration rule and initial grid side. Source means where the answer first becomes a grid. Iterations count solver updates per actual advance. Direct means no iterative linear solve.
- **Native, convert, core and output** measure producing the source field, converting to the common grid, their combined time and the final common interpolation. Share divides output by total. Total times the full delivery. Gap measures disagreement between the separate stage sum and the independently timed full call.
- **Dev, eval and blind** refer to choosing settings on development cases, testing on fresh evaluation cases and retaining the first choices even if they miss. The oracle picks the fastest evaluation pass among the development passes. Strict requires both median and maximum to qualify. Guarded median keeps the worst-case screen during development and scores only the median on evaluation. Median-only selection drops the guard and uses development data throughout. Both pass counts strict successes for a single side.
- **S min** uses the faster of single and batched standard time per request at the same setting. Its ratio uses the batched model time. The paired plots show the original measurements with both sides batched.
- **B, ms, spread and gain** specify requests per batch, milliseconds per request, relative repeat range and single time divided by batch time per query. ↑ flags at least a doubling of throughput. The band is the fractional tolerance used for a timing tie. Ratio divides standard time by model time. Margin divides the time saved by the model by standard time.
- **Error, median, worst and pp** denote relative discrepancy, the middle of the case scores, the largest case score and percentage points. Reference gap compares independent spatial resolutions. A dash marks missing or inapplicable data. A fidelity gate checks whether saved coefficients reconstruct the computed field.
- **ID, cell, job and commit** locate the development choice, a timed setting, the isolated allocation and the source revision. A seed generates the input cases. Admitted and rejected count numerical checks, independent of the accuracy target. Samples count distinct saved returns. Replay and local maxima measure discrepancies upon reconstruction and rescoring. Swap and shift minima measure effects of wrong case and time assignments. An affinity warning concerns CPU thread placement. GB uses decimal bytes."""



def build(ps,stats,earlier,nfig,extra_ps):
    previous,a4,original,prior,extra=earlier
    csv=exports(ps)
    csv.update({'boundary-'+k:v for k,v in exports(extra_ps).items()})
    all_panels=ps+extra_ps
    intro=(f"The blind test requires median and worst sampled error at or below {pc(A10['target'])}. "
           f"Each family has {A10['dev']} development cases and {A10['test']} fresh evaluation cases. "
           "Accuracy results are provisional because they use finite references.")
    scope=(f"These are {len(entries(ps))} comparisons across {len(ps)} families. "
           "The two Navier–Stokes models in the cube share their cases and standard solver. "
           "Changing the requested size on a ladder repeats the same choice. "
           "This pass uses one requested grid per family. The [earlier size ladders](DELIVERY.md) show how the common output cost grows.")
    read=("Times are milliseconds per query. Read **M / S** as model / standard. Read each **error** as median / worst on sealed single queries. "
          "B gives the number processed together. Each verdict compares time through the common grid, including each method’s conversion. "
          "Output is the remaining identical operation, timed separately on single queries. "
          "Each batch is scored after that operation. The family tables give its own error. "
          "Where the standard solver is slower in a batch, **S min** also gives the cheaper single-request time and the resulting ratio if both sides qualify. "
          "The first line and figures keep the measured batch comparison. "
          "Ratios divide standard time by model time. A ratio above one favors the model outside the timing band. "
          "“Only” identifies the sole qualifying method. A dash means no value is available.")
    locked=(f"Only settings with development median ≤ {pc(A10['margin'])} and worst ≤ {pc(A10['target'])} entered the test. "
            "The blind choice is the fastest of these on development. There is no replacement. "
            "The same model and standard settings are used at every batch size.")
    b=BATCHES[1]
    stream=next(p for p in ps if p.tag=='stream')
    changes_batch=(landau_batch(ps)+f" Landau exceeded the batch-{BATCHES[-1]} memory budget. "
                   f"On two-stream, batching both sides in groups of {b} increased the model’s advantage "
                   f"from {factor(stream.compare('Model').q)} to {factor(stream.compare('Model',batch=b).q)}.\n\n"
                   "Neither Burgers model cleared the development screen. "
                   "In three-dimensional Navier–Stokes flow both models and the standard choice missed the worst-case limit on evaluation. "
                   "The separate search over evaluation results found qualifying standard settings for both three-dimensional problems.")
    oracle=("**Optimistic.** This table selects again using the evaluation measurements. "+screening_count(ps)+
            " Timing noise can also favor a chosen minimum. Batched results retain the selected single-query settings.")
    limits=(f"With {A10['test']} evaluation cases, a single difficult draw can remove a strict comparison. "
            "An empty development pool leaves that side untested on the sealed cohort. "
            "The finite search does not establish the global optimum. "
            "The batch experiment holds settings fixed, so optimal throughput and the isolated dispatch cost remain open. "
            "Larger grids still lack independent finer truth.")
    changes=("A7’s replacement search could skip cheaper passes. Its large three-dimensional flow ratios depended on an incomplete spectral search. "
             "The new protocol expands the menus, increases both cohorts, requires headroom during development and tests every development pass. "
             "The oracle is separate from the locked choices. We also separate reconstruction fidelity from reference accuracy in the earlier float32 probes.")
    evidence=(f"[All {len(csv['points.csv'].splitlines())-1} timed settings](points.csv) and "
              f"[all {len(csv['comparisons.csv'].splitlines())-1} paired rows](comparisons.csv) give the numbers behind the comparisons. "
              "Use job and cell to join them. Each job link below opens its JSON with settings, inputs and synchronized repetitions. "
              f"The [reproduction instructions](README.md) cover both reports and all {nfig} figures.")
    lead=[headline(ps,'strict','blind'),intro,changes_batch,read,main_table(ps,'strict','blind'),why(ps,'strict','blind'),
          miss_details(ps,extra_ps),locked,scope]
    median_heading='## Worst-guarded selection, median-scored'
    typical=dev_median(ps)+'\n\n'+matched_note(ps)
    oracle_limit=strict_oracle(ps)
    corroboration=landau_check(stats,ps)
    edge_results=boundary_result(ps,extra_ps)
    lines=['# Which method reaches the accuracy target sooner?',*lead,
           '### What changes when requests are batched?',transitions(ps,'strict','blind'),
           '### How much does returning the requested grid add?',
           "The blind single-request times below include misses for diagnosis. Each method produces a small grid, pays to reach the common side $K$, "
           "then pays for the same final interpolation to side $n$. A larger requested side mainly adds common work. "
           "Read the sampled errors in the blind table above.",delivery(ps),
           '## Oracle on the same evaluation cases',oracle,oracle_limit,headline(ps,'strict','oracle'),
           main_table(ps,'strict','oracle'),why(ps,'strict','oracle'),transitions(ps,'strict','oracle'),
           h.plot('a10-strict','Blind and oracle timing ratios, median and worst rule'),
           median_heading,guarded_note(ps)]
    for sel in SELECTIONS:
        lines.extend(['### '+SELECT[sel]+(' · optimistic' if sel=='oracle' else ''),
                      headline(ps,'median',sel),main_table(ps,'median',sel),why(ps,'median',sel)])
    lines.extend([h.plot('a10-median','Worst-guarded selection, median-scored'),typical,
                  '## How much of single-request time can batching recover?',sensitivity(ps),
                  '### Blind choices',overhead(ps,'strict','blind'),'### Strict oracle choices',overhead(ps,'strict','oracle'),
                  '## Timing uncertainty in the strict comparisons',
                  "Spread gives the typical range of repeats. Band gives the tolerance for calling a tie. "
                  "Margin is the fraction of standard time saved by the model, including negative values when the model takes longer.",
                  '### Blind',timing_stats(ps,'strict','blind'),'### Oracle',timing_stats(ps,'strict','oracle'),
                  '## Selection record',screening_count(ps),traversal(ps),
                  "The next table checks the change in error between cohorts. When no development setting passed, “dev only” identifies the closest numerical pass "
                  "by the larger of median / median limit and worst / worst limit. It stays outside evaluation. Menu limits refer to each method’s tested range along each axis. "
                  "Interior coordinates do not guarantee that every combination was tested.",diagnostics(ps),
                  '### Which draws drove the worst-case exclusions?',difficult_cases(ps),
                  spectral_gap(ps),
                  '## Measurement protocol',protocol(ps),'## Cases and reference limits',scoring(ps,stats),
                  '## How to read the family measurements',evidence,
                  "R is the retained bank width. A setting ends with source side / nominal steps. The first table lists distinct selections. "
                  "The next separates source production and conversion, then reports the combined core clock and the single-query return. "
                  "The last table divides model work into encoding, solving and evaluating the bank. All errors apply to delivered fields."])
    lines.extend(path_cases(p) for p in ps)
    boundary=(f"**Post-data sensitivity.** A12 keeps the {A10['dev']} difficult development draws from each of these families. "
              f"It uses {A10['test']} new sealed evaluation cases per family. The Burgers menus extend to the full frozen bank widths. "
              "The shear menu reaches beyond the original strip choice. Each new job retests every previous development pass and includes larger sources. "
              "Every setting now pays a nonzero conversion to its common grid. "
              "The menus respond to the first screens and the grid conversion cost has changed. "
              "Use these as separate comparisons. They cannot replace a blank in the primary table. "
              "See the [registered schedules](edge12.json), [measurements](boundary-points.csv) and [paired rows](boundary-comparisons.csv).")
    lines.extend(['## Do the newly exposed menu limits matter?',boundary,edge_results,screening_count(extra_ps),
                  '### A12 blind, median and worst',main_table(extra_ps,'strict','blind'),why(extra_ps,'strict','blind'),
                  '### A12 oracle, median and worst',main_table(extra_ps,'strict','oracle'),why(extra_ps,'strict','oracle'),
                  traversal(extra_ps),diagnostics(extra_ps),difficult_cases(extra_ps),allocations(extra_ps,stats),memory(extra_ps)])
    lines.extend(path_cases(p).replace('## ','### A12 · ',1) for p in extra_ps)
    lines.extend(['## What changed from the previous report',changes,old.corrections(previous,extra),
                  '### Direct float32 probes',old.precision(previous,extra),
                  '## Provenance and checks',progress(stats,prior),restart(stats,ps),corroboration,h.attempts(stats),audit(stats,all_panels),h.verification(stats),
                  "Reconstruct the model from saved coefficients and independently score every distinct stored return on the local CPU. "
                  "For the negative controls, assign a different case or rotate the output times. Each must change the measured error. "
                  "Numerical rejection and exceeding the accuracy target are recorded separately. A failed split suppresses the component times only.",
                  '### Primary jobs',rejects(ps),'### Boundary checks',rejects(extra_ps),'## What remains open',limits,GLOSSARY])
    lab=[f"### {A10['date']} · Maximum resolution, guarded development and sealed evaluation",
         'The lane is `experiments/max-resolution/`. '+progress(stats,prior),intro,headline(ps,'strict','blind'),read,locked,
         main_table(ps,'strict','blind'),why(ps,'strict','blind'),miss_details(ps,extra_ps),landau_batch(ps),
         oracle,oracle_limit,headline(ps,'strict','oracle'),main_table(ps,'strict','oracle'),why(ps,'strict','oracle'),
         '##'+median_heading,guarded_note(ps),'##'+typical,'#### Earlier results and boundary checks',changes,old.precision(previous,extra),
         boundary,edge_results,'#### A12 blind',main_table(extra_ps,'strict','blind'),'#### A12 oracle',main_table(extra_ps,'strict','oracle'),
         restart(stats,ps),corroboration,audit(stats,all_panels),scoring(ps,stats),limits]
    return {**csv,'REPORT.md':'\n\n'.join(lines).strip()+'\n','LAB-LOG-ENTRY.md':'\n\n'.join(lab).strip()+'\n',
            'DELIVERY.md':old.supplement(previous,a4,original,prior)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--text-only',action='store_true',
                    help='Update or check only REPORT.md and LAB-LOG-ENTRY.md without rendering figures.')
    args=ap.parse_args()
    panels,stats,extra=load()
    earlier=old.previous()
    if args.text_only:
        pngs=set(Path('figures').glob('*.png'))
        contents=build(panels,stats,earlier,len(pngs),extra)
        docs={'REPORT.md','LAB-LOG-ENTRY.md'}
        # A wording revision must fail if the original data exports or plot links changed.
        links={Path(x) for k in ('REPORT.md','DELIVERY.md')
               for x in re.findall(r'!\[.*?\]\((figures/[^/)]+\.png)\)',contents[k])}
        assert pngs==links
        for name,s in contents.items():
            if args.check or name not in docs:
                assert Path(name).read_bytes()==s.encode(),name
        if not args.check:
            for name in docs:
                Path(name).write_text(contents[name])
        print('Byte-identical' if args.check else 'Generated',', '.join(sorted(docs)))
        return
    with tempfile.TemporaryDirectory(dir='.tmp') as work:
        dest=Path(work)
        fig.render(panels,dest/'figures')
        old.render(earlier[0],earlier[2],dest/'figures')
        pngs={p.relative_to(dest) for p in (dest/'figures').glob('*.png')}
        artifacts=build(panels,stats,earlier,len(pngs),extra)
        reports=['REPORT.md','DELIVERY.md']
        links=lambda s:{Path(x) for x in re.findall(r'!\[.*?\]\((figures/[^/)]+\.png)\)',s)}
        assert pngs==set.union(*(links(artifacts[f]) for f in reports))
        for name,contents in artifacts.items():
            (dest/name).write_text(contents)
        files=sorted(p.relative_to(dest) for p in dest.rglob('*') if p.is_file())
        if not args.check:
            # Retire only generated files linked from the preceding version.
            for f in map(Path,reports):
                if f.exists():
                    for path in links(f.read_text())-pngs:
                        path.unlink(missing_ok=True)
        for p in files:
            if args.check:
                assert p.read_bytes()==(dest/p).read_bytes(),p
            else:
                p.parent.mkdir(exist_ok=True)
                (dest/p).replace(p)
        assert set(Path('figures').glob('*.png'))==pngs
        print('Byte-identical' if args.check else 'Generated',len(files),'files')
    print(headline(panels,'strict','blind'))
