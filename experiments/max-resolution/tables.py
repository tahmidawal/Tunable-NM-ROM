"""Paper-readable tables and a compact machine-readable record of every point."""
from collections import defaultdict
import csv
import io
import json
from analyze import LABEL,PLAN,ROLES,ms,pct,iterations,valid_split,seq


def number(x):
    if x is None:
        return '—'
    return f'{x:,.0f}' if x>=100_000 else f'{x:.5g}'


def table(header,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in
                     [header,['---']*len(header),*rows])


def errors(r):
    if not r or None in r['peaks']:
        return ['nonfinite','nonfinite','—','—']
    return [pct(r['error']),pct(max(r['peaks'])),sum(e>PLAN['target'] for e in r['peaks']),
            sum(e>3*r['error'] for e in r['peaks'])]


def status(r):
    if not r['accepted']:
        if any(v is None for v in r['peaks']):
            return 'nonfinite'
        if max(r['peaks'])>1:
            return 'error above unity'
        if not all(x['ok'] for x in r['runs']):
            return 'solver gate'
        return 'audit failed'
    return 'met' if r['qualifies'] else 'above'


def counts(r):
    return ', '.join(f'{k} {v:.3g}' for k,v in iterations(r).items()) or 'direct'


def steps(r):
    return r['steps']+2*(r['method']=='CC')


def model_table(p):
    labels=['Model','Output n','Points','Encode ms','Solve ms','Decode ms','Total ms',
            'Gap','Iterations/step','Median*','Worst*','Over','Outliers','Gate']
    rows=[]
    for name in p.models:
        for r in p.rows('model',name):
            time=[number(ms(r,k)) for k in ('encode','solve','decode','total')]
            rows.append([LABEL[name],p.side_label(r['side']),f"{r['side']**p.d:,}",*time,pct(r['gap']),
                         counts(r),*errors(r),status(r)+('' if valid_split(r) else ', no stack')])
    return table(labels,rows)


def classical_table(p,role):
    coarse=role=='coarse'
    labels=['Output n','Points','Method','Source n','Steps','Iterations/step']
    if coarse:
        labels+=['Solve ms','Interpolate ms']
    labels+=['Total ms','Median*','Worst*','Over','Outliers','Gate']
    rows=[]
    for n in p.sides:
        for name in p.methods:
            r=p.index.get((role,name,n))
            if r is None:
                continue
            line=[p.side_label(n),f'{n**p.d:,}',LABEL[name],r['mesh'],steps(r),counts(r)]
            if coarse:
                line+=[number(ms(r,'solver') or ms(r)),number(ms(r,'interpolate') or 0.)]
            rows.append([*line,number(ms(r)),*errors(r),status(r)])
    return table(labels,rows) if rows else 'No measured configuration.'


def choice_table(p):
    lines=[]
    for r in p.data['rows']:
        if r['dev'] and r['model']:
            chosen=p.data['choices'].get(r['method'],{}).get('id')==r['id']
            lines.append([LABEL[r['method']],r['width'],r['rule'],r['steps'],number(ms(r)),
                          *errors(r)[:2],status(r),'selected' if chosen else ''])
    return table(['Model','Width','Rule','Steps','Total ms','Median*','Worst*','Gate','Decision'],lines)


def pair_table(p,name):
    rows=[]
    for pair in p.pairs[name]:
        a,b=pair['model'],pair['standard']
        rows.append([p.side_label(pair['n']),number(ms(a)),pct(a['error']) if a else '—',
                     LABEL[b['method']] if b else '—',b['mesh'] if b else '—',
                     number(ms(b)),pct(b['error']) if b else '—',pair['verdict']])
    return table(['Output n',LABEL[name]+' ms','Error*','Fastest eligible','Source n','With transfer ms',
                  'Error*','Model outcome'],rows)


def fit_table(p):
    lines=[]
    for k,v in p.fit.items():
        if v is None:
            lines.append([k,'—','—','too few sizes'])
        else:
            lines.append([k,seq(v['sides']),f"{v['alpha']:.4f}",' to '.join(f'{a:.4f}' for a in v['interval'])])
    return table(['Series','Fitted n','$\\alpha$','Case interval'],lines)


def skipped(p):
    groups=defaultdict(list)
    memory=defaultdict(set)
    for s in p.data['skips']:
        reason=s['reason']
        if reason in ('projected memory','compiled memory'):
            fp=s['memory']
            src=s['mesh']
            data=' + '.join(f'{k} {v/1e9:.4g}' for k,v in fp['bytes'].items())
            if 'compiler_bytes' in fp:
                data+=f", compiled {fp['compiler_bytes']/1e9:.4g} before reserve"
            memory[(s['side'],src,reason,data,fp['total'])].add(s['method'])
        else:
            groups[(reason,s.get('method','—'))].append(s.get('side','—'))
    lines=[]
    if groups:
        lines.append(table(['Reason','Method','Output n'],[[r,k,seq(dict.fromkeys(ns))] for (r,k),ns in groups.items()]))
    if memory:
        lines.append(table(['Output n','Source n','Methods','Stop','Buffer sizes in GB','Estimate GB'],
            [[n,m,seq(sorted(names)),label,parts,number(total/1e9)]
             for (n,m,label,parts,total),names in sorted(memory.items())]))
    return '\n\n'.join(lines) or 'No omissions.'


def records(p):
    for r in p.data['rows']:
        yield dict(job=p.data['job'],gpu=p.data['gpu'],commit=p.data['commit'],seed=p.cfg['seed'],
                   jax_backend=p.data['jax_backend'],dtype=p.data['dtype'],precision=p.data['precision'],
                   panel=p.tag,cell=r['id'],sample='development' if r['dev'] else 'held-out',
                   role='+'.join(r['roles']),method=r['method'],width=r['width'],rule=r['rule'],
                   n=r['side'],N=r['side']**p.d,values_per_frame=p.frame_size(r['side']),
                   source=r['mesh'],steps=steps(r),nominal=r['steps'],positive_outputs=p.cfg['outputs'],
                   ref=p.cfg['ref'][0],ref_steps=p.cfg['ref'][1],score=p.cfg['score'],finer_ref=r['side']<p.cfg['ref'][0],
                   **{k+'_ms':ms(r,k) for k in ('encode','solve','decode','solver','interpolate','total')},
                   gap=r.get('gap'),median_error=r['error'],worst_error=max(r['peaks']) if None not in r['peaks'] else None,
                   errors=json.dumps(r['peaks']),iterations=json.dumps(iterations(r),sort_keys=True),
                   accepted=r['accepted'],gate=status(r),audit_max=r['audit']['worst'],
                   evidence=p.evidence,
                   control_min=min((min(x) for x in r['audit']['controls']),default=None))


def csv_data(panels):
    rows=[r for p in panels for r in records(p)]
    handle=io.StringIO()
    writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()
