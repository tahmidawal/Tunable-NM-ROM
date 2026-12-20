"""Read previous jobs only for the retrospective audit and delivery supplement."""
import numpy as np
from freshstats import (load,entries,brief,score,share,spread,worst,RULE,RULES,A7,
                        PLAN,LABEL,ms,pct,number,seq,fit,counts,outcome)
from analyze import valid_split
from tables import table,status
import history7 as h
import figures as original
import figures7 as fig


def pc(x):
    return pct(x) if x is not None else '—'


def factor(x):
    return f'{x:.5g}×' if x is not None else '—'


def margin(x):
    return f'{x*100:+.4g}%' if x is not None else '—'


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


GLOSSARY=h.GLOSSARY+r'''
- **Before output, core or non-shared time** covers the work specific to one method, ending on the agreed grid of side $K$. Native time in the new split ends at that method's own source $m$. Convert changes $m$ to $K$. Shared output changes $K$ to the requested $n$. Both methods execute that last operation separately.
- **Setting** lists the method, optional bank width prefixed by R, then source side / nominal steps. Bank is a linear span of learned fields. Span uses no learned coefficient map. Head uses the learned map. Strip exploits a repeating piece of the shear layer.
- **Blind and optimistic** distinguish a choice locked before evaluation from one that can be replaced after seeing an evaluation miss. A double dagger marks a replacement. A diagnostic is the minimum-error development miss and cannot win.
- **Spread and band** give the typical range of repeated measurements relative to their median and the tolerance for calling two timings a tie. A verdict of “only” means only that method met the error rule. A timing ratio then has no interpretation at the target.
- **Batch, gain and ↑** describe simultaneous requests, single latency divided by per-request batch time, and sensitivity to overhead or low device utilization. “Same” in a stage chart means an identity conversion.
- **Reference disagreement and !** mean maximum relative difference from a second reference, and a warning where this exceeds the registered threshold. A shifted sample includes nodes displaced in each coordinate. Combined error takes a maximum across the two sample sets.
- **A4, A7, A8 and A9** identify the previous protocol, primary fresh comparison, wider Burgers square search and larger three-dimensional flow search. Their clocks stay separate. **Kinetic** refers to the Vlasov–Poisson problems. **Nyquist** is the highest frequency represented on an even grid.
'''


def previous():
    panels,stats,extra=load()
    a4,old,prior,*_=h.prior_runs()
    return panels,a4,old,prior+stats,extra


def cheapest(p,name,batched=False):
    valid=[]
    for r in p.index.values():
        if r['series']!='single' or r['side']!=p.anchor or not r['qualifies']:
            continue
        if (r['method'] if r['model'] else 'Standard')!=name:
            continue
        b=p.index.get((r['source'],p.anchor,'batch'))
        if batched and not (b and b['qualifies']):
            continue
        valid.append((r,b))
    return min(valid,key=lambda x:ms(x[0],'core'))


def corrections(ps,extra):
    rows=[]
    series=[]
    edge=[]
    for p,k in entries(ps):
        v=p.pair(k,'median',True)
        a,b=[cheapest(p,name)[0] for name in (k,'Standard')]
        q=ms(b,'core')/ms(a,'core')
        note=' (upper bound)' if p.tag=='hard' else ''
        rows.append([p.name_for(k),brief(a),number(ms(a,'core')),score(a),brief(b),number(ms(b,'core')),
                     score(b),factor(q)+note,factor(v.q)+note])
        (one,x),(two,y)=[cheapest(p,name,True) for name in (k,'Standard')]
        series.append([p.name_for(k),brief(one),brief(two),factor(ms(two,'core')/ms(one,'core'))+note,
                       factor(ms(y,'core')/ms(x,'core'))+note,score(x),score(y)])
    for p in ps:
        for k in [*p.models,'Standard']:
            r=p.ids[p.rank[k]['median']['blind']]
            edge.append(r['error'])
    post=next(p for p in extra if p.tag=='hard')
    ns=[post.pair(k,'median',True) for k in post.models]
    return '\n\n'.join([
        f"The previous A7 study used {A7['dev']} development cases and {A7['test']} evaluation cases. "
        f"Of {len(edge)} distinct median selections, {sum(.008<=e<=.01 for e in edge)} had development medians between {pct(.008)} and {pct(max(e for e in edge if e<=.01))}. "
        "A setting just inside the target can miss on a second draw. Adding more expensive settings alone cannot address that variation.",
        "The old replacement rule skipped to a low-error setting after a few attempts. We withdraw its interpretation as the cheapest way to reach the target. "
        "The table instead searches every single-query setting actually evaluated in A7 at the selection grid, requiring a passing evaluation median. "
        "This retrospective check changes the Burgers square verdict and narrows the double-shear gap. It cannot recover unmeasured settings.",
        table(['A7 comparison','Model','ms','Median / worst','Standard','ms','Median / worst','Cheapest observed ratio','Old replacement ratio'],rows),
        f"The A7 flow cube search left a gap between the measured spectral choices. Its ratios are upper bounds for the displayed models against a potentially cheaper standard. "
        f"The later A9 replacement ratios of {seq(factor(v.q) for v in ns)} used {brief(ns[0].b)}. We withdraw those as evidence of an intrinsic model advantage. "
        "A9 was a post-data check on the same cases. A10 fills the gap.",
        f"Restricting A7 to settings also timed at batch {A7['batch']} changes some eligible settings. "
        "Both ratios in each row below use exactly the same pair. The Burgers square lead reverses when requests are processed together.",
        table(['A7 paired subset','Model','Standard','Single ratio','Batch ratio','Batch model median / worst','Batch standard median / worst'],series)])


def precision(ps,extra):
    rows=[]
    ratios=[]
    deltas=[]
    failures=[]
    for p in ps+extra:
        pair=[r for r in p.data['rows'] if r['mode']=='float32']
        if not pair:
            continue
        a,b=pair
        assert a['series']=='highest' and b['series']=='default' and a['source']==b['source']
        q=ms(a)/ms(b)
        change=100*(b['error']-a['error'])
        gap=b['audit']['worst']/b['audit']['limit']
        if not p.cfg.get('extended'):
            ratios.append(q)
            deltas.append(abs(change))
            failures.append(gap)
        rows.append([p.study+' · '+p.name,p.data['job'],a['side'],a['width'],number(ms(a)),score(a),number(ms(b)),score(b),
                     factor(q),f'{change:+.5f}',factor(gap),status(b)])
    return '\n\n'.join([
        f"The earlier float32 direct decoder ran at highest matmul precision. In the paired A7 probes, switching only the decoder to default precision reduced direct-query time by factors of "
        f"{seq(f'{v:.1f}×' for v in ratios).replace(', ',' and ')} in the square and cube, respectively. The largest absolute shift in the median score was {max(deltas):.5f} percentage points. "
        f"The default results exceeded the {h.A4['fp32_audit']:g} reconstruction-fidelity limit by {min(failures):.1f}× to {max(failures):.1f}×. "
        "This gate checks agreement with a double-precision reconstruction. Its failure says nothing by itself about accuracy against the physical reference. "
        "Both precision settings missed the median accuracy target in the primary probes. These are measured diagnostic times for the full direct queries, including casts, solve and float64 return. They do not enter selection.",
        table(['Study and family','Job','n','Width','Highest ms','Median / worst','Default ms','Median / worst','Time ratio','Change in pp','Fidelity gap / limit','Default gate'],rows)])


def render(ps,old,folder):
    for rule in RULES:
        fig.overview(ps,rule,False,folder)
        for p,k in entries(ps):
            fig.scale(p,k,rule,False,folder)
    for p in ps:
        fig.snapshots(p,folder)
    for p in old:
        if not p.cfg.get('replication'):
            for mode in ('native','continuity'):
                original.scale(p,mode,None,folder)
                original.snapshots(p,mode,folder)


def supplement(ps,a4,old,prior):
    text,band,source,withdrawal=h.reassess(a4)
    lines=['# Historical delivery and native-grid timings',
           f"These historical ladders used earlier settings. The A7 blind choices below used {A7['dev']} development and {A7['test']} evaluation cases. "
           "Every size on a ladder uses those same choices. Only [the new report](REPORT.md) uses the expanded selection protocol. "
           "Do not attach an earlier interpolation time to a new solve.",
           "All errors are provisional sample scores, in median / worst order. A dagger indicates no finer reference. "
           "Each row compares measurements within one H200 job. Before means time to the common grid, including conversion. "
           "Output and total are separate synchronized measurements in milliseconds. A ratio requires both sides to pass. "
           "The ratio is standard divided by model time. Margin gives the fraction of standard time saved. "
           "The timing band is the greater of the floor and three times the larger repeat spread, applied multiplicatively. "
           "Kinetic slopes are split where the return changes to slabs. Resampling cases gives conditional intervals.",
           '## Earlier claims withdrawn',text,band,source,withdrawal,
           '## Historical delivery by requested side']
    for rule in RULES:
        lines.extend(['### '+RULE[rule],stage_rows(ps,rule,False),h.plot('overview' if rule=='median' else 'strict-overview',RULE[rule])])
    for p in ps:
        lines.extend(['## '+p.name,f"A7 job [{p.data['job']}]({p.path}). Common side {p.K}.",h.plot(p.tag+'-snapshots',p.name)])
        for k in p.models:
            for rule in RULES:
                v=p.pair(k,rule,False)
                lines.extend(['### '+p.name_for(k)+' · '+RULE[rule],f"{brief(v.a)} and {brief(v.b)}. Development cohort of {A7['dev']}.",
                              h.plot(fig.tag(p,k,rule,False),p.name_for(k)),sizes(p,k,rule,False),growth(p,k,rule,False)])
    lines.extend(['## Native grids and fixed schedules',
                  f"Original screens used {PLAN['dev']} development and {PLAN['cases']} evaluation cases except for the separate replication. "
                  "These historical results used aligned nodes only. Memory estimates are projected limits. "
                  "Historical repetition arrays and previous tables remain in Git at `ab6a204b75`.",
                  h.boundaries(a4,{p.tag:p for p in old}),h.failed(prior),h.attempts(prior),h.verification(prior)])
    lines.extend(h.historical(p) for p in old)
    lines.append(GLOSSARY)
    return '\n\n'.join(lines).strip()+'\n'
