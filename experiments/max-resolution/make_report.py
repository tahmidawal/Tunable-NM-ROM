"""Build A7 from verified single-job panels. --check also regenerates each PNG."""
import argparse
from collections import Counter
from pathlib import Path
import re
import tempfile
import numpy as np
from freshstats import (load,entries,exports,brief,outcome,score,share,spread,ranges,worst,
                        RULE,RULES,A7,PLAN,LABEL,ms,pct,number,seq,fit,counts,status,passes)
from tables import table
from analyze import valid_split
from audit4 import grids
import history7 as h
import figures as priorfig
import figures7 as fig


def pc(x):
    return pct(x) if x is not None else '—'


def factor(x):
    return f'{x:.5g}×' if x is not None else '—'


def margin(x):
    return f'{x*100:+.4g}%' if x is not None else '—'


def headline(ps,rule='median',fb=False):
    results=[p.pair(k,rule,fb) for p,k in entries(ps)]
    passed=sum(v.a_ok and v.b_ok for v in results)
    text=[f"**Both methods qualified in {passed} of {len(results)} comparisons** at the selection grid."]
    for key,start in [('model','The model was faster before output for '),('standard','The standard solver was faster for '),
                      ('tie','The timings tied for ')]:
        names=[{'easy':'the vortex pair','shear':'double shear','stream':'two-stream',
                'hard':'the bank-only flow' if v.name=='Span' else 'the learned-head flow'}.get(v.p.tag,v.p.name_for(v.name))
               for v in results if v.result==key]
        if names:
            text.append(start+(', '.join(names[:-1])+' and ' if len(names)>1 else '')+names[-1]+'.')
    if passed<len(results):
        text.append('The other comparisons have no speed verdict at the target.')
    return ' '.join(text)


def pairs(ps,rule,fb):
    lines=[]
    for p,k in entries(ps):
        v=p.pair(k,rule,fb)
        lab=lambda i:brief([v.a,v.b][i])+(' ‡' if v.replaced[i] else '')
        lines.append([v.label,p.K,lab(0),number(v.times[0]),pc(v.spreads[0]),score(v.a),
                      lab(1),number(v.times[1]),pc(v.spreads[1]),score(v.b),
                      pc(v.band),factor(v.q),v.result])
    return table(['Comparison','K','Model','ms','Spread','Median / worst','Standard','ms','Spread','Median / worst',
                  'Tie band','Ratio','Outcome'],lines)


def biggest(ps,rule,fb):
    lines=[]
    for p,k in entries(ps):
        v=p.ladder(k,rule,fb)[-1]
        line=[v.label,p.label(v.n)]
        for r in (v.a,v.b):
            line.extend([number(ms(r,'output')),pc(share(r)),number(ms(r)),score(r)])
        lines.append(line+[factor(v.q),margin(v.margin),v.result])
    return table(['Comparison','n','Model output','Share','Total','Median / worst',
                  'Standard output','Share','Total','Median / worst','Ratio','Margin','Outcome'],lines)


def return_cost(ps):
    a=[share(r) for p,k in entries(ps) for v in [p.ladder(k,'median',False)[-1]] for r in (v.a,v.b)
       if r and r['accepted']]
    return (f"At the largest returned grids, the identical final interpolation accounts for {pct(min(a))} to {pct(max(a))} "
            "of measured total time across the blind median choices. Differences in grid conversion before that step remain charged to each method.")


def sampling_note(ps):
    from a4stats import grid_errors
    p=next(p for p in ps if p.tag=='landau')
    v=p.pair('Model')
    ladder=p.ladder('Model','median',False)
    misses=[a.n for a in ladder if not a.a_ok]
    i=max((a for a in ladder if len(grid_errors(a.a))==2),key=lambda a:np.diff(grid_errors(a.a)).item())
    x,y=grid_errors(i.a)
    assert v.a_ok and v.b_ok and all(a.b_ok for a in ladder) and misses
    return (f"**A timing lead at the selection grid does not guarantee accuracy at every output.** "
            f"On Landau, both sides pass at $n={p.anchor}$. The same model misses the median target at $n={seq(misses)}$. "
            f"Strang passes throughout. At $n={i.n}$ the model median is {pct(x)} on the original nodes and {pct(y)} on the displaced nodes. "
            "The displaced nodes change with the requested grid. Variation across those samples limits any claim about the entire field.")


def sizes(p,k,rule,fb):
    rows=[]
    for v in p.ladder(k,rule,fb):
        line=[p.label(v.n)]
        for r in (v.a,v.b):
            line.extend([number(ms(r,'core')),number(ms(r,'output')),pc(share(r)),number(ms(r)),score(r)])
        rows.append(line+[pc(v.band),factor(v.q),margin(v.margin),v.result])
    return table(['n','Model before','Output','Share','Total','Median / worst','Standard before','Output','Share',
                  'Total','Median / worst','Band','Ratio','Margin','Outcome'],rows)


def stage_rows(ps,rule,fb):
    rows=[]
    for p,k in entries(ps):
        v=p.pair(k,rule,fb)
        a,b=v.a,v.b
        stage=[number(ms(a,x)) for x in ['encode','solve','bank']] if a and valid_split(a) else ['—']*3
        rows.append([v.label,p.anchor,*stage,number(ms(a,'native')),pc(spread(a,'native')),number(ms(a,'convert')),
                     pc(a.get('gap') if a else None),counts(a) if a else '—',number(ms(b,'native')),pc(spread(b,'native')),
                     number(ms(b,'convert')),counts(b) if b else '—'])
    return table(['Comparison','Anchor','Encode','Solve','Bank','Model native','Spread','Convert','Split gap','Iterations/step',
                  'Standard solve','Spread','Convert','Iterations/step'],rows)


def batch_table(ps,rule,fb):
    rows=[]
    for p,k in entries(ps):
        a=p.pair(k,rule,fb)
        v=p.pair(k,rule,fb,series='batch')
        row=[v.label]
        for one,many in [(a.a,v.a),(a.b,v.b)]:
            gain=ms(one,'core')/ms(many,'core') if one and many and one['accepted'] and many['accepted'] else None
            row.extend([number(ms(one,'core')),number(ms(many,'core')),factor(gain)+(' ↑' if gain and gain>=2 else ''),score(many)])
        rows.append(row+[pc(v.band),factor(v.q),v.result])
    return table(['Comparison','Model single','Batched','Gain','Batch median / worst','Standard single','Batched','Gain',
                  'Batch median / worst','Band','Ratio','Batch outcome'],rows)


def batch_note(ps):
    strong,weak={},{}
    for p,k in entries(ps):
        for name in (k,'Standard'):
            a,b=[p.row(name,'median',False,p.anchor,mode) for mode in ('single','batch')]
            if not (a and b and a['accepted'] and b['accepted']):
                continue
            gain=ms(a,'core')/ms(b,'core')
            label=(p.name_for(name) if name!='Standard' else h.LABEL[b['method']]+' on '+p.name)
            (strong if gain>=2 else weak)[label]=gain
    return (f"On the blind median choices, {len(strong)} of {len(strong)+len(weak)} distinct paths show this sensitivity, "
            "counting the shared flow comparator once. The paths below the threshold are "+
            (seq(f'{s} ({factor(v)})' for s,v in weak.items()) if weak else 'none')+'.')


def square_menu(p):
    dev=[r for r in p.data['rows'] if r['dev'] and r['method']=='CC']
    used=[p.chosen('Standard',rule,False) for rule in RULES]
    candidates=[r for r in dev if r['id'] in used or (r['mesh'],r['steps']) in [(48,35),(56,25)]]
    return table(['CC grid / steps','Time through K (ms)','Development median / worst','Median gate','Strict gate','Selected for'],
                 [[brief(r),number(ms(r,'core')),score(r),status(r),'met' if passes(r,'strict') else 'miss',
                   seq(RULE[t] for t,k in zip(RULES,used) if k==r['id'])]
                  for r in sorted(candidates,key=lambda t:ms(t,'core'))])


def study_label(p):
    return p.study+' · '+p.name


def menus(p):
    lines=[]
    for name,levels in p.rank.items():
        for rule,g in levels.items():
            for key in g['tested']:
                r=p.ids[key]
                x=p.index[key,p.anchor,'single']
                decision=('diagnostic' if not g['order'] else 'blind' if key==g['blind'] else
                          'replacement ‡' if key==g['fallback'] else 'attempt')
                lines.append([name,RULE[rule],g['n'],key,brief(r),r['work'] or 'parameters',r['rule'] or '—',number(ms(r,'core')),
                              score(r),number(ms(x,'core')),score(x),decision,'pass' if passes(x,rule) else 'miss'])
    return table(['Side','Rule','Dev passes','ID','Setting','Input n','Quadrature','Dev ms','Dev median / worst',
                  'Evaluation ms','Evaluation median / worst','Use','Evaluation'],lines)


def growth(p,k,rule,fb):
    draws=np.random.default_rng(PLAN['seed']).integers(0,A7['test'],(PLAN['bootstrap'],A7['test']))
    lines=[]
    for side in [k,'Standard']:
        selected=[p.row(side,rule,fb,n) for n in p.sides]
        for label in (['below 192','192 and up'] if p.d==4 else ['all']):
            valid=[r for r in selected if r and r['accepted'] and (label=='all' or (r['side']<192)==(label=='below 192'))]
            for field in ('native','core','output','total'):
                group=[r for r in valid if ms(r,field)>0]
                f=fit(group,field,p.d,draws)
                lines.append([f"{LABEL.get(side,side)} {field} · {label}",seq(r['side'] for r in group),
                              f"{f['alpha']:.4f}" if f else '—',
                              ' to '.join(f'{x:.4f}' for x in f['interval']) if f else 'too few sides'])
    return table(['Clock','Fitted n',r'$\alpha$','Case interval'],lines)


def precision(ps):
    rows=[]
    for p in ps:
        probe=[r for r in p.data['rows'] if r['mode']=='float32']
        if not probe:
            continue
        a,b=probe
        assert a['series']=='highest' and b['series']=='default' and a['source']==b['source']
        ratio=ms(a)/ms(b) if a['accepted'] and b['accepted'] else None
        for r in probe:
            rows.append([study_label(p),p.data['job'],p.label(r['side']),r['width'],r['steps'],r['series'],
                         number(ms(r)),pc(spread(r,'total')),score(r),f"{r['audit']['worst']:.4g}",status(r),
                         factor(ratio) if r==b else '—'])
    return table(['Family','Job','n','Width','Steps','Float32 matmul','Total ms','Spread','Median / worst',
                  'Replay gap','Gate','Highest / default'],rows)


def kinetic(ps):
    rows=[]
    for p in ps:
        if p.d!=4:
            continue
        for n in p.sides:
            v=p.pair('Model',n=n)
            rows.append([p.name,p.label(n),p.cfg['ref'][0],p.cfg['second'],pc(p.refgap(n)),score(v.a),score(v.b),
                         'flag' if p.refgap(n)>A7['ref_warning'] else 'below warning'])
    return table(['Family','Output n','Reference n','Check n','Max disagreement','Model median / worst',
                  'Standard median / worst','Sensitivity'],rows)


def lats(p):
    rows=[]
    from a4stats import grid_errors
    used=set()
    for r in p.index.values():
        if r['series']!='single' or not r['accepted']:
            continue
        k=r['source']
        if k in used:
            continue
        used.add(k)
        group=[x for x in p.index.values() if x['source']==k and x['series']=='single' and x['accepted']]
        diffs=[(x,grid_errors(x)) for x in group]
        paired=[(x,e) for x,e in diffs if len(e)==2]
        if paired:
            x,e=max(paired,key=lambda pair:pair[1][1]-pair[1][0])
            rows.append([k,brief(r),p.label(x['side']),pc(e[0]),pc(e[1]),score(x)])
    return table(['Dev ID','Setting','n','Aligned median','Shifted median','Combined median / worst'],rows)


def chapter(p):
    c=p.cfg
    n=p.sides[-1]
    sizes0=[k for start,stride,k in grids(c,n)]
    frac=sum(k**p.d for k in sizes0)/(n+int(p.tag.startswith('b')))**p.d
    ref='CC' if p.tag.startswith('b') else 'spectral Strang' if p.d==4 else 'spectral strip' if p.tag=='shear' else 'spectral CN/AB2'
    out=['## '+p.name,
         f"Job [{p.data['job']}]({p.path}) uses side {p.K} for the common grid and side {p.anchor} for selection. "
         f"The {ref} reference uses side {c['ref'][0]} and {c['ref'][1]} nominal steps. "
         f"All {c['outputs']} positive times through $T={c['T']}$ count. At $n={n}$ the two sample sides are {seq(sizes0)}, covering {pct(frac)} of the nodes.",
         '### Selections and attempted replacements',menus(p),
         '### Where the shifted sample changed the score most',
         'For each evaluated setting, this shows the largest shifted minus aligned median across the tested sizes. '
         'The combined error takes the worse sample within each case before aggregating.',lats(p),
         h.plot(p.tag+'-snapshots',p.name+' · blind fixed-size returns')]
    for fb in (False,True):
        for rule in RULES:
            for k in p.models:
                if fb and not p.distinguish(k,rule,True):
                    continue
                v=p.pair(k,rule,fb)
                title=v.label+' · '+RULE[rule]+' · '+('optimistic' if fb else 'blind')
                text=f"{brief(v.a)} versus {brief(v.b)}. "
                first=[q.n for q in p.ladder(k,rule,fb) if q.a and ms(q.a,'output')>ms(q.a,'core')]
                text+=('The common return first costs more than the entire model computation at '+f'$n={min(first)}$.' if first
                       else 'The common return never overtakes the model computation on this ladder.')
                out.extend(['### '+title,text,h.plot(fig.tag(p,k,rule,fb),title),sizes(p,k,rule,fb),growth(p,k,rule,fb)])
    return '\n\n'.join(out)

GLOSSARY=h.GLOSSARY+r'''
- **Before output, core or non-shared time** covers the work specific to one method, ending on the agreed grid of side $K$. Native time in the new split ends at that method's own source $m$. Convert changes $m$ to $K$. Shared output changes $K$ to the requested $n$. Both methods execute that last operation separately.
- **Setting** lists the method, optional bank width prefixed by R, then source side / nominal steps. Bank is a linear span of learned fields. Span uses no learned coefficient map. Head uses the learned map. Strip exploits a repeating piece of the shear layer.
- **Blind and optimistic** distinguish a choice locked before evaluation from one that can be replaced after seeing an evaluation miss. A double dagger marks a replacement. A diagnostic is the minimum-error development miss and cannot win.
- **Spread and band** give the typical range of repeated measurements relative to their median and the tolerance for calling two timings a tie. A verdict of “only” means only that method met the error rule. A timing ratio then has no interpretation at the target.
- **Batch, gain and ↑** describe simultaneous requests, single latency divided by per-request batch time, and sensitivity to overhead or low device utilization. “Same” in a stage chart means an identity conversion.
- **Reference disagreement and !** mean maximum relative difference from a second reference, and a warning where this exceeds the registered threshold. A shifted sample includes nodes displaced in each coordinate. Combined error takes a maximum across the two sample sets.
- **A4, A7, A8 and A9** identify the previous protocol, primary fresh comparison, wider Burgers square search and larger three-dimensional flow search. Their clocks stay separate. **Kinetic** refers to the Vlasov–Poisson problems. **Nyquist** is the highest frequency represented on an even grid.
'''


def output_verdicts(ps,rule,fb):
    rows=[]
    for p,k in entries(ps):
        groups={}
        for a in p.ladder(k,rule,fb):
            groups.setdefault(a.result,[]).append(a.n)
        rows.append([a.label,*[seq(groups.get(v,[])) for v in ('model','standard','tie','model only','standard only','neither')]])
    return table(['Comparison','Model faster','Standard faster','Tie','Model only','Standard only','Neither passes'],rows)


def repeat_note(ps):
    data=[]
    for p,k in entries(ps):
        pair=p.pair(k)
        for r in (pair.a,pair.b):
            if r and r['accepted']:
                data.extend(ranges(r,'core'))
    return (f"Before output the blind median choices have {pct(np.median(data))} median repeat spread and {pct(np.percentile(data,90))} at the 90th percentile. "
            "These summaries count each side of each comparison. The two three-dimensional flow models share the same standard measurements.")


def gates(ps):
    lines=[]
    for p in ps:
        bad=Counter(status(r) for r in p.data['rows'] if not r['accepted'])
        missing=[r['id'] for r in p.data['rows'] if r.get('gap',0)>PLAN['additivity']]
        lines.append([study_label(p),sum(r['dev'] for r in p.data['rows']),sum(not r['dev'] for r in p.data['rows']),
                      sum(bad.values()),seq(f'{k} ({v})' for k,v in bad.items()),seq(missing)])
    return table(['Family','Dev cells','Evaluation cells','Numerical rejects','Reasons','Excluded stage splits'],lines)


def focus(ps):
    lines=[]
    for p,k in entries(ps):
        if p.tag=='shear' or k=='Span':
            for rule in RULES:
                q=p.pair(k,rule)
                out=p.ladder(k,rule,False)[-1]
                lines.append([q.label,RULE[rule],q.result,p.label(out.n),number(ms(out.a)),score(out.a),
                              number(ms(out.b)),score(out.b),pc(out.band),margin(out.margin),out.result])
    return table(['Blind comparison','Rule','Before output','n','Model total','Median / worst',
                  'Standard total','Median / worst','Band','Margin','Delivered outcome'],lines)


def reissued(ps):
    notes=[]
    for p,k in entries(ps):
        if p.tag!='shear' and k!='Span':
            continue
        q=p.pair(k)
        a=p.ladder(k,'median',False)[-1]
        label='Double shear' if k!='Span' else 'The bank-only flow'
        words={'model':'the model is faster','standard':'the standard solver is faster','tie':'the timings tie',
               'model only':'only the model qualifies','standard only':'only the standard solver qualifies',
               'neither':'both methods miss the target'}
        notes.append(f"{label} uses a common grid of side {p.K}. Under the blind median rule, {words[q.result]} before output. "
                     f"At $n={a.n}$, {words[a.result]} after output. The same return operation took "
                     f"{number(ms(a.a,'output'))} ms for the model and {number(ms(a.b,'output'))} ms for the standard solver.")
    return ' '.join(notes)


def cube_note(ps):
    p=next(p for p in ps if p.tag=='b3')
    blind=p.pair('Model')
    strict=p.pair('Model','strict')
    tied=[a.n for a in p.ladder('Model','median',True) if a.result=='tie']
    assert blind.result=='neither' and strict.result=='standard' and tied==p.sides
    return (f"In the fresh Burgers cube test, the two blind median choices miss with errors of {pct(blind.a['error'])} and {pct(blind.b['error'])}. "
            f"Requiring a worst-case pass changes the choices. CC takes {number(strict.times[1])} ms before output and the model takes {number(strict.times[0])} ms. "
            f"The optimistic median replacements tie at every delivered size ($n={seq(tied)}$).")


def extended_flow(ps,wide):
    p=next(p for p in ps if p.tag=='hard')
    def best(a):
        return min((r for r in a.data['rows'] if r['dev'] and not r['model'] and r['accepted']),key=worst)
    a,b=map(best,(p,wide))
    g=wide.rank['Standard']['strict']
    assert not p.rank['Standard']['strict']['order']
    return (f"In A7 the smallest development maximum for the spectral solver was {pc(worst(a))} at {brief(a)}. "
            "With no strict pass, its minimum-error setting is shown only as a diagnostic. "
            f"After seeing that boundary we added larger sources for both sides in A9 and increased K from {p.K} to {wide.K}. "
            f"The larger menu had {g['n']} strict spectral development passes and a lowest maximum of {pc(worst(b))} at {brief(b)}. "
            "This is a post-data sensitivity on the same cases. Within it, blind means the wider search selects on development alone. "
            "Its timings stay in their own allocation and its results do not change the primary counts.")


def extra_result(p):
    a=p.pair('Head','strict')
    b=p.pair('Span','strict')
    eligibility=lambda passed:'passes' if passed else 'misses'
    return (f"In the post-data flow check, {brief(a.b)} {eligibility(a.b_ok)} the stricter rule on evaluation with median / worst error {score(a.b)}. "
            f"The learned head {eligibility(a.a_ok)} at {score(a.a)}. Its time through K is {number(a.times[0])} ms against {number(a.times[1])} ms "
            f"for the spectral solver ({factor(a.q)}). The bank-only choice {eligibility(b.a_ok)} at {score(b.a)}. "
            "These results reuse the original evaluation cases.")


def wider_tables(p,title,note):
    lines=['## '+title,note,f"Job [{p.data['job']}]({p.path}) uses K = {p.K}.",menus(p)]
    for fb in (False,True):
        for rule in RULES:
            if fb and not any(p.distinguish(k,rule,True) for k in p.models):
                continue
            lines+=['### '+RULE[rule]+' · wider search · '+('optimistic' if fb else 'blind'),
                    pairs([p],rule,fb),stage_rows([p],rule,fb),batch_table([p],rule,fb)]
            for k in p.models:
                if not fb or p.distinguish(k,rule,True):
                    lines+=['#### '+p.name_for(k),h.plot(fig.tag(p,k,rule,fb),p.study+' · '+p.name_for(k)+' · '+RULE[rule]),
                            sizes(p,k,rule,fb)]
    return lines


def render(panels,old,extra,folder):
    fig.render7(panels,folder)
    for p,k in entries(extra):
        for rule in RULES:
            fig.scale(p,k,rule,False,folder)
            if p.distinguish(k,rule,True):
                fig.scale(p,k,rule,True,folder)
    for p in old:
        if p.cfg.get('replication'):
            continue
        for mode in ('native','continuity'):
            priorfig.scale(p,mode,None,folder)
            priorfig.snapshots(p,mode,folder)


def build(ps,stats,a4,old,prior,nfig,extra):
    all_jobs=prior+stats
    seconds=sum(s['seconds'] for s in all_jobs)
    assert seconds<=PLAN['budget']
    cost=(f"The new study used {len(stats)} H200 jobs and {sum(s['seconds'] for s in stats)/3600:.4f} GPU-hours. "
          f"Together with all previous attempts, {len(all_jobs)} jobs used {seconds/3600:.4f} of {PLAN['budget']/3600:g} GPU-hours. "
          f"The report links {nfig} figures.")
    caveat=(f"**Blind evaluation on {A7['test']} fresh cases per family.** The primary rule uses median error ≤ {pc(A7['target'])}. "
            "A second selection requires every case to pass. All errors are provisional, measured at sampled locations. "
            "A failure on either side prevents a speed claim. The same settings recur across output sizes.")
    intro=(f"At the {pc(A7['target'])} target every problem uses small working grids. "
           "Most of the extra cost at large sizes comes from returning the fields. "
           "We count one comparison for each family and model. The two models for the same flow share cases and a comparator.")
    read=("The model advances coefficients of a fixed set of learned fields, the bank. The standard solver advances fields on a grid. "
          "Times are milliseconds per query. A setting shows bank width R when applicable, then source grid side / nominal steps. "
          "Each side pays for its own computation and conversion to the common grid K. Spread is the typical range of repeats as a percentage of their median. "
          "Accuracy for this clock is measured after delivering the selection grid. Each requested size is scored again. "
          "The ratio is standard time divided by model time. Above one favors the model, subject to the timing band. "
          "Error pairs give median / worst. “Only” reports accuracy eligibility, without a speed verdict.")
    references=("† marks outputs with no finer reference. Above the reference side the aligned nodes repeat. The displaced nodes use the interpolated finite reference. "
                "These scores measure consistency with that reference. They cannot establish that all scales on the larger grid are resolved.")
    selection=(f"Generate {A7['dev']} development and {A7['test']} evaluation cases from each new seed, with no rejection. "
               "Regenerate the training draws and check seed and parameter overlap. Both sides receive their initial condition on their own working grid. "
               "Kinetic methods receive parameters. Keep the learned banks frozen. "
               "Evaluate every registered combination. For each accuracy rule separately, pick the fastest passing median time to the common grid on development. "
               "Rank the standards across both grids and methods. Lock choices before any evaluation query. The evaluation cases are shared across methods.")
    measure=(f"Warm up and burn for {PLAN['burn']} seconds before timing. Run in float64 with highest matmul precision except for the stated decoder probe. "
             f"Use {A7['reps']} synchronized repetitions per case and {A7['anchor_reps']} for single evaluation queries on the selection grid. "
             "Take the median over repetitions then over cases. Full calls synchronize the native result, conversion and dense output. "
             "Separate calls at the anchor synchronize model encoding, coefficient evolution and bank evaluation. "
             f"Omit stage bars if the component sum differs from the independent total by more than {pc(PLAN['additivity'])}. "
             "Compilation, fixed geometry, validation and host copies are outside the clock. Iterations are per actual advance.")
    noise=(r'For each case use $(\max t-\min t)/\mathrm{median}(t)$ over repeats. '
           f"The multiplicative tie band is one plus the larger of {pc(A7['floor'])} and {A7['spread_factor']} times the higher of the two median spreads. "
           "Spreads are computed separately for each clock and size. Tie bands describe repeatability on this GPU. They are not population confidence intervals.")
    fallback=(f"After an evaluation miss at the anchor, try up to the next {A7['retries']} fastest development passes, followed by the lowest-error pass. "
              "Stop at the first evaluation success. Reuse that choice for the ladder. A double dagger (‡) marks a change. "
              "Without a successful replacement the original choice remains visible. If development had no pass, display the minimum-error diagnostic and deny it eligibility. "
              "These optimistic results reuse evaluation outcomes. Unchanged plots are shown only once.")
    batch=(f"Time a vectorized batch of {A7['batch']} requests containing two copies of the {A7['test']} cases. Divide by batch size. "
           "The repeated cases add no statistical information. Each returned field is separately interpolated and scored outside this batch clock. "
           "An upward arrow marks at least a doubling of throughput, evidence that dispatch overhead or low utilization matters for the single-query latency. "
           "It does not measure how much of that time is dispatch. Batching also changes kernel efficiency and iterative work. The choices were selected for single queries.")
    max_gap=max(p.refgap(n) for p in ps if p.d==4 for n in p.sides)
    refnote=(f"The kinetic reference uses {next(p.cfg['ref'][0] for p in ps if p.d==4)} points per axis, checked against "
             f"{next(p.cfg['second'] for p in ps if p.d==4)} at the same step count. "
             "The discrepancy is the largest over evaluation cases, lattices and times, relative to the finer perturbation norm. "
             f"The largest observed difference is {pct(max_gap)}. An exclamation mark flags disagreement above {pc(A7['ref_warning'])}. The gate uses the finer reference. "
             "Neither reference checks time-step bias independently.")
    wider=('The first development screen reached its cheapest bank width and smallest CC grid. '
           'A separate allocation repeated the search on the same cases with narrower banks, smaller grids and shorter schedules. '
           'This sensitivity is outside the primary comparison. Its times are paired only within its own job.')
    square,flow=sorted(extra,key=lambda p:p.study)
    flow_note=extended_flow(ps,flow)
    audit=h.audits(stats,ps+extra)
    prior_text,old_band,source,withdrawal=h.reassess(a4)
    lines=['# How long does each solver take before returning the requested grid?',
           intro,headline(ps),caveat,
           '## Blind comparison before the shared output step',read,pairs(ps,'median',False),sampling_note(ps),repeat_note(ps),noise,
           '### What each method pays to reach the common grid',
           'Model native time includes encoding, solving and evaluating the bank on its own source grid. Standard solve stops on the standard source. '
           'Here each spread refers to that time before conversion. Convert is the extra time each method pays to reach K. '
           'The anchor is the requested side used for selection. Stage medians can differ from the median of full calls.',
           stage_rows(ps,'median',False),
           '## What the common output step costs',return_cost(ps),
           'Both methods now return the same shape to the final interpolation. Each executes exactly the same operation from that grid to the requested side. '
           'Using a fixed intermediate grid isolates the final cost. A direct transfer from a smaller source could be cheaper. '
           'Share is median interpolation time divided by median full-query time. Margin is the percentage of standard time saved by the model. '
           'A negative margin means the model took longer.',references,
           biggest(ps,'median',False),h.plot('overview','Blind comparison before output and full times by size'),
           output_verdicts(ps,'median',False),
           '## Blind selection with both median and worst at target',headline(ps,'strict'),
           'Neither flow cube comparison has a qualifying spectral setting on the primary development menu. '
           'Its displayed time is diagnostic. The separate larger-source check tests this limit.',
           pairs(ps,'strict',False),biggest(ps,'strict',False),h.plot('strict-overview','Blind worst-case selection'),
           output_verdicts(ps,'strict',False),'### Double shear and the bank-only flow',reissued(ps),focus(ps),
           '## What happens when queries are batched?',batch,batch_note(ps)]
    for rule in RULES:
        lines.extend(['### '+RULE[rule]+' · blind',batch_table(ps,rule,False)])
    lines+=['## What changed from the preceding report',prior_text,old_band,source,withdrawal,
            '## Accuracy on the finer kinetic references',refnote,kinetic(ps),
            '## Burgers direct float32 diagnostic',
            'The earlier float32 direct runs were at highest matmul precision. This probe changes the precision setting only inside the float32 coordinate decoder. '
            'The casts and float64 output are timed. Each pair uses identical settings on the same device. '
            'Default requests the backend default and makes no assumption about the exact hardware instruction. '
            'Results with a failed replay are shown as rejected diagnostics and cannot support a latency claim.',precision(ps+extra),
            '## How the blind comparison works',selection,
            'The [amendment](DESIGN.md) and [exact menus](delivery7.json) define the search. These finite menus focus on standard methods that were competitive in the previous study. '
            'The upwind, iterative finite-difference and centered Strang measurements remain historical. A pass is specific to this menu and cohort.',
            'The earlier grid-first rule could skip a faster passing schedule. Here are the two disputed Burgers square schedules and the new development choices, all timed in the primary square job.',
            square_menu(next(p for p in ps if p.tag=='b2')),
            r'''For each case take the peak over all positive output times $j$ and both sampled lattices $\ell$,
$$e=\max_{j,\ell}\frac{\|y_{j,\ell}-r_{j,\ell}\|_2}{D_{j,\ell}}.$$
For fluids $D_{j,\ell}=\|r_{0,\ell}\|_2$. For Vlasov–Poisson $D_{j,\ell}=\|r_{j,\ell}-F_\ell\|_2$ uses analytic equilibrium $F$. The displaced lattice has half the aligned side. Its first index is coprime to the output size, near one third of the stride. A fully scored grid needs only one lattice.''',
            'Use cubic interpolation with one-sided wall stencils on Burgers and periodic Fourier interpolation with split Nyquist mode elsewhere. '
            'If the requested grid is smaller than K, the final step reduces its size. Identity operations cost zero. Short planar schedules pay for linear interpolation to the requested times.',
            r'''~~~mermaid
flowchart LR
    A[Bank encode and solve] --> B[Evaluate bank on source]
    B --> C[Convert to common grid]
    S[Standard solve on source] --> D[Convert to common grid]
    C --> E[Timed common output operator]
    D --> E
    E --> F[Score aligned and shifted values]
    classDef model fill:#d9efec,stroke:#006f73
    classDef standard fill:#fbead9,stroke:#b35020
    classDef shared fill:#deeaf5,stroke:#255da0
    class A,B,C model
    class S,D standard
    class E,F shared
~~~'''.replace('~~~','```'),
            measure,
            r'For $N=n^d$ fit $\log t=a+\alpha\log N$ over at least three numerically accepted sizes, including accuracy misses. '
            f"Case intervals use {PLAN['bootstrap']} paired resamples of the {A7['test']} cases and the central {h.META['interval'][1]-h.META['interval'][0]:g}% of the slopes. "
            "Kinetic fits split at the switch to slab output. The native clock includes bank evaluation or the standard solve. Core adds conversion. Only the anchor separates model stages.",
            '## Blind stage breakdown with both median and worst at target',
            stage_rows(ps,'strict',False)]
    lines+=['## Optimistic results after evaluation-informed replacement',fallback,cube_note(ps)]
    for rule in RULES:
        slug='overview' if rule=='median' else 'strict-overview'
        lines+=['### '+RULE[rule]+' · optimistic',headline(ps,rule,True),pairs(ps,rule,True),
                h.plot(slug+'-fallback',RULE[rule]+' replacements'),output_verdicts(ps,rule,True),
                stage_rows(ps,rule,True),batch_table(ps,rule,True)]
    lines+=wider_tables(square,'Separate Burgers square menu check',wider)
    lines+=wider_tables(flow,'Separate three-dimensional flow menu check',flow_note+'\n\n'+extra_result(flow))
    lines+=['## Execution and checks',cost,audit,
            'Saved bank states were reconstructed independently. The local verifier reopens the output samples and references, recomputes scores and controls, '
            'checks all repetitions, selections and bounds, compares staged files with Git, and checks scheduler accounting, backend and removal receipts. '
            f"The double replay bound is {PLAN['audit']:g}, the diagnostic bound is {h.A4['fp32_audit']:g} and both deliberate misassignments must change a score by more than {PLAN['negative']:g}. "
            'The numerical gate also rejects nonfinite fields, errors above unity and solver failures.',
            h.attempts(stats),h.verification(stats),gates(ps+extra),
            '### Training and evaluation draws','No evaluation seed matches a listed training seed. Regenerated parameter rows had no matches. '
            'Distance is the smallest maximum absolute coordinate difference across training and new rows, including development. The flow cube includes the sibling training seeds checked previously.',
            h.training(ps),'[All timed configurations](points.csv) · [All paired clocks, errors and margins](comparisons.csv) · [Evidence fingerprints](LARGE_FILES.sha256) · [Rebuild](README.md). '
            'CSV errors, spreads and margins are fractions. Batch rows give per-query time through K. '
            'Per-family tables below give the model and standard times on both sides of the shared output call.']
    lines.extend(chapter(p) for p in ps)
    lines+=['## Historical native and fixed-schedule measurements',
            'These historical runs use the original aligned references, steps and cases. They are separate from the blind comparison. '
            'The original reference sides and step counts are in [the plan](plan.json). Projected memory stops are estimates. '
            'The previous full direct ladders and paired tiling experiment remain at Git revision `09381df4f3`. Its rankings and Landau claims above the old reference are superseded.',
            h.boundaries(a4,{p.tag:p for p in old}),h.failed(all_jobs),h.attempts(prior),h.verification(prior)]
    lines.extend(h.historical(p) for p in old)
    lines.append(GLOSSARY)
    entry=['## '+A7['date'],'### Maximum resolution · blind comparison · '+h.META['branch'],intro,headline(ps),cost,caveat,read,
           pairs(ps,'median',False),sampling_note(ps),return_cost(ps),biggest(ps,'median',False),output_verdicts(ps,'median',False),
           '#### Median and worst reselected',headline(ps,'strict'),pairs(ps,'strict',False),reissued(ps),focus(ps),
           '#### Batched queries',batch,batch_note(ps),batch_table(ps,'median',False),
           '#### Direct float32 diagnostic',precision(ps+extra),
           '#### Optimistic replacements',fallback,cube_note(ps),pairs(ps,'median',True),pairs(ps,'strict',True),
           '#### Separate Burgers square check',wider,pairs([square],'median',False),pairs([square],'strict',False),
           '#### Separate flow cube check',flow_note,extra_result(flow),pairs([flow],'median',False),pairs([flow],'strict',False),
           '#### Withdrawals and checks',prior_text,old_band,withdrawal,refnote,kinetic(ps),audit,h.attempts(stats),
           'The Tufts namespace is `max-resolution`. Reproduction files are in `experiments/max-resolution/`. '
           'The main uncertainties are the small sample, finite menus, overhead sensitivity and lack of fine-grid truth. '+references]
    return dict(exports(ps+extra),**{'REPORT.md':'\n\n'.join(lines).strip()+'\n','LAB-LOG-ENTRY.md':'\n\n'.join(entry).strip()+'\n'})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    panels,stats,extra=load()
    a4,old,prior,*_=h.prior_runs()
    with tempfile.TemporaryDirectory(dir='.tmp') as work:
        dest=Path(work)
        render(panels,old,extra,dest/'figures')
        pngs={p.relative_to(dest) for p in (dest/'figures').glob('*.png')}
        artifacts=build(panels,stats,a4,old,prior,len(pngs),extra)
        assert pngs=={Path(s) for s in re.findall(r'!\[.*?\]\(([^)]+)\)',artifacts['REPORT.md'])}
        for name,contents in artifacts.items():
            (dest/name).write_text(contents)
        files=sorted(p.relative_to(dest) for p in dest.rglob('*') if p.is_file())
        if not args.check:
            # Retire only generated files linked from the preceding version.
            previous=Path('REPORT.md')
            if previous.exists():
                links=set(re.findall(r'!\[.*?\]\((figures/[^/)]+\.png)\)',previous.read_text()))
                for stale in set(Path('figures').glob('*.png'))-pngs:
                    if str(stale) in links:
                        stale.unlink()
        for p in files:
            if args.check:
                assert p.read_bytes()==(dest/p).read_bytes(),p
            else:
                p.parent.mkdir(exist_ok=True)
                (dest/p).replace(p)
        assert set(Path('figures').glob('*.png'))==pngs
        print('Byte-identical' if args.check else 'Generated',len(files),'files')
    print(headline(panels))


if __name__=='__main__':
    main()
