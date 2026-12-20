"""Dimension sweeps with actual node counts and symmetric grid extensions."""
from report import read,table,pct,emit
from report_revision import fmt,menu_start,menu_detail,menu_end,method_table
import numpy as np


def training(lines,log):
    fit=read('checks/obfit.json')
    r=read('runs/obfit/output/result.json')
    d=fit['summary']
    lines+=['','## Dimension study with oblique waves','',
            r"For $p$ position and $p$ velocity directions, the initial perturbation is $F\sum_j a_j\cos(q_j\cdot z+\phi_j)$. The first wave vector has all entries equal to one. Each subsequent vector reverses one distinct component. The waves have different phases and amplitudes. Every wave involves all coordinates. Each has the same physical wave number within a case.",
            f"The fully nonlinear reference includes interactions through $T={r['T']}$. Each bank learns from its dimension’s own fields. A neural network supplies velocity features. A singular value decomposition orders combinations of those features across the driven position modes. The model omits secondary harmonics. This is a short, small-amplitude regime where linearization is competitive. The number of waves also increases with dimension.",
            'The weak equations integrate position analytically. The velocity nodes form a shifted tensor grid used offline. Moment counts include separate sine and cosine tests. The online solve advances a coefficient vector using preassembled matrices. The output still writes the full grid.']
    rows=[]
    data=[]
    trials=menu_start('Dimension study measurements')
    for dim,z in d.items():
        p=int(dim)//2
        w,b=z['choice']
        key=f'w{w}b{b}'
        a=z['meta']
        rows.append([dim,p,w,b,b**p,2*p*b**p,pct(z['errors'][key]),len(z['errors']),z['rejected']])
        data.append([dim,len(a['train']),a['frames'],f"{a['values']:,}",f"{a['values']*8/1e6:.4g}",
                     f"{a['projected']:,}",f"{a['codes']:,}",*[f'{v:.4g}' for v in (a['data_seconds'],a['fit_seconds'],z['seconds'])]])
        trials+=['',f"## Development at {dim} dimensions",'',
                 'A trial name contains the width and quadrature side. All errors are maxima over the cases, grids and times.']
        table(trials,['Trial','Worst error'],[[key,pct(v)] for key,v in z['errors'].items()])
    headers=['Dimensions','Waves','Width','Rule side','Nodes','Moments','Development worst','Scored','Rejected']
    table(lines,headers,rows)
    log.extend(['','## Coupled dimension test',''])
    table(log,headers,rows)
    table(lines,['Dimensions','Cases','Snapshots','Full values','MB','Projected values','Codes','Generate s','Fit s','Search s'],data)
    x,v,t=r['training']
    lines+=['',f"Job {r['job_id']} on {r['gpu']} generated training snapshots from side {x} in position and {v} in velocity with {t} steps. MB counts uncompressed double-precision values. Projected values retain the driven waves. Codes count the resulting feature coordinates. Timings are elapsed seconds, including compilation where needed. Later dimensions can reuse compiled feature fitting. Search covers assembly and scoring after the development references are ready.",
            f"The first passing width and then smallest passing rule were chosen on {len(r['rows'][0]['params'])} development cases per dimension. The search considered even widths and rule sides {r['rules']}. It stopped at the first joint pass. The [archived sweep](checks/obfit.json) records every evaluated combination and the first pass at each output side. A rejected trial fails the numerical gate."]
    same=all(all(choice==z['choice'] for choice in z['by_side'].values()) for z in d.values())
    if same:
        msg=("The first passing choice stayed fixed as output side increased from "
             f"{r['mesh'][0]} to {r['mesh'][-1]} in every dimension. The velocity node counts were "+
             ', '.join(f"{row[4]:,}" for row in rows)+
             ". These data do not support a linear sample law in the output side. The node count rose sharply with dimension under tensor quadrature. Sparse alternatives were not tested.")
        lines.append(msg)
        log.append(msg)
    return trials


def measured(lines,log,tag,menu):
    data=read(f'checks/{tag}.json')['summary']
    r=read(f'runs/{tag}/output/result.json')
    sym=tag=='sym'
    title='Additive waves with a one-pair grid baseline' if sym else 'Sealed oblique cases'
    heading='### '+title
    lines+=['',heading,'',
            f"Job {r['job_id']} on {r['gpu']} returned {r['frames']} complete fields on each query. Both solver menus and bank choices were frozen before evaluation. Each reported solver cost is the cheapest passing measurement in the fixed menu on this cohort."]
    log.extend(['',heading,''])
    menu+=['','## '+title]
    if sym:
        lines.append("Marg solves a nonlinear spectral grid in one position and one velocity coordinate. It then expands that solution with the same analytic product and sum as the bank. The measured time includes this expansion. The dimension advantage here belongs to separability. The test reuses the original separable cases.")
    else:
        lines.append("The linearized solver evolves each oblique amplitude on the entire velocity tensor. It does not use the Cartesian marginal extension. The bank and the linearized solver both exploit a restricted spectrum. This excludes a claim about arbitrary high-dimensional distributions.")
    rows=[]
    refs=[]
    victories={}
    trends=[]
    for dim,z in data.items():
        refs.append([dim,pct(z['fine']),pct(z['time']),pct(z['worst']),'pass' if z['qualified'] else 'miss'])
        grids=z['grids']
        ns=np.array(list(grids),float)
        times=[]
        for n,p in grids.items():
            b=p['cells'][p['bank']]
            best=p['matches']['Any_all']
            q=p['cells'].get(best['winner'])
            if best['winner']: victories.setdefault(best['winner'].split('_')[0],[]).append(f"{dim}D/{n}")
            rows.append([dim,n,pct(b['median']),pct(b['worst']),*[f'{x:.4g}' for x in [*b['ms'][1:],b['ms'][0]]],
                         best['winner'] or '—',pct(q['worst']) if q else '—',
                         f"{q['ms'][0]:.4g}" if q else '—',fmt(best)])
            menu_detail(menu,p,f'{dim} dimensions at side {n}')
            def cost(method):
                key=p['matches'][method+'_all']['winner']
                return p['cells'][key]['ms'][0] if key else np.nan
            times.append([b['ms'][2],b['ms'][3],b['ms'][0],cost('FFT'),cost('Real'),cost('Lin2'),cost('Lin4')])
        slopes=np.polyfit(np.log(ns),np.log(np.array(times)),1)[0]
        trends.append([dim,*[f'{s:.3g}' if np.isfinite(s) and z['qualified'] else '—' for s in slopes]])
    table(lines,['Dimensions','Fine gap','Time estimate','Bank worst','Gate'],refs)
    headers=['Dimensions','Side','Median','Worst','Encode ms','Solve ms','Decode ms','Total ms','Best solver','Its worst','Its ms','Ratio and interval']
    table(lines,headers,rows)
    table(log,headers,[v for v in rows if int(v[1])==max(r['mesh'])])
    wins=' '.join(f"{arm} won at "+', '.join(keys)+'.' for arm,keys in victories.items())
    lines.append(wins)
    log.append(wins)
    if sym:
        marg=[]
        for dim,z in data.items():
            for n,p in z['grids'].items():
                m=p['matches']['Marg_all']
                c=p['cells'].get(m['winner'])
                marg.append([dim,n,m['winner'] or '—',pct(c['worst']) if c else '—',
                             f"{c['ms'][0]:.4g}" if c else '—',fmt(m)])
        table(lines,['Dimensions','Side','Marginal source','Worst','Marginal ms','Marginal / bank'],marg)
        count=sum(z['grids'][n]['matches']['Marg_all']['ratio'] is not None and
                  z['grids'][n]['matches']['Marg_all']['ratio']<1 for z in data.values() for n in z['grids'])
        msg=f"The one-pair nonlinear grid beat the bank in {count} of {len(marg)} panels at the shared target."
        lines.append(msg)
        log.append(msg)
    lines+=['',f'![Time against dimension with case-maximum errors](figures/{tag}-dimension.png)',
            '',f'![Time against side with case-maximum errors](figures/{tag}-side.png)']
    for dim,z in data.items():
        lines.extend(['',f"**{dim} dimensions**"])
        method_table(lines,z['grids'])
    table(lines,['Dimensions','Solve','Decode','Bank total','FFT total','Real total','Lin2 total','Lin4 total'],trends)
    lines.append("Slopes fit log time against log output side over passing measurements at all sizes. The grid solver can switch source and step count. These slopes describe complete requests and cannot establish asymptotic complexity. A dash denotes incomplete coverage.")
    if not sym:
        msg=(r"The experiment does not establish the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. "
             "Neither reduced evolution nor those transfers imply a dimension-independent total cost.")
        lines.append(msg)
        log.append(msg)


def section(lines,log,proofs):
    menu=training(lines,log)
    for tag in ('obtest','sym'):
        if tag in proofs: measured(lines,log,tag,menu)
    lines+=['','[Development sweep and complete dimension timings, including native and transferred matches](COUPLED-MENU.md)']
    menu_end(menu,'COUPLED-MENU.md')
