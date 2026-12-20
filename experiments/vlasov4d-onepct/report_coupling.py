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
             ". The rule is independent of output side here. The node count rose sharply with dimension under tensor quadrature. Sparse alternatives were not tested.")
        lines.append(msg)
        log.append(msg)
    return trials


def measured(lines,log,tag,menu):
    data=read(f'checks/{tag}.json')['summary']
    r=read(f'runs/{tag}/output/result.json')
    sym=tag=='sym'
    title='Additive waves with a one-pair grid baseline' if sym else 'Sealed oblique cases'
    if tag=='moretest': title='Fresh oblique cases after the larger development search'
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
            chosen=p['solo']['Any_all']
            q=p['cells'].get(chosen)
            if chosen: victories.setdefault(chosen.split('_')[0],[]).append(f"{dim}D/{n}")
            rows.append([dim,n,pct(b['median']),pct(b['worst']),*[f'{x:.4g}' for x in [*b['ms'][1:],b['ms'][0]]],
                         chosen or '—',pct(q['worst']) if q else '—',
                         f"{q['ms'][0]:.4g}" if q else '—',fmt(best)])
            menu_detail(menu,p,f'{dim} dimensions at side {n}')
            def cost(method):
                key=p['solo'][method+'_all']
                return p['cells'][key]['ms'][0] if key else np.nan
            times.append([b['ms'][2],b['ms'][3],b['ms'][0],cost('FFT'),cost('Real'),cost('Lin2'),cost('Lin4')])
        slopes=np.polyfit(np.log(ns),np.log(np.array(times)),1)[0]
        trends.append([dim,*[f'{s:.3g}' if np.isfinite(s) and z['qualified'] else '—' for s in slopes]])
    table(lines,['Dimensions','Fine gap','Time estimate','Bank worst','Gate'],refs)
    headers=['Dimensions','Side','Median','Worst','Encode ms','Solve ms','Decode ms','Total ms','Best solver','Its worst','Its ms','Ratio and interval']
    table(lines,headers,rows)
    table(log,headers,[v for v in rows if int(v[1])==max(r['mesh'])])
    wins=' '.join(f"{arm} was the fastest grid or linear comparator at "+', '.join(keys)+'.' for arm,keys in victories.items())
    messages=[wins]
    if not sym:
        floors=[]
        for dim,z in data.items():
            n=max(z['floors'],key=int)
            vals=z['floors'][n]
            floor=max(x['oracle'] for x in vals)
            missed=max(x['omitted'] for x in vals)
            floors.append([dim,n,pct(missed),pct(floor),pct(z['grids'][n]['cells'][z['grids'][n]['bank']]['worst'])])
            if floor>.01:
                messages.append(f"At side {n} in {dim} dimensions, even fitting every snapshot separately in the frozen space leaves {pct(floor)} error in the worst case. A more accurate time stepper alone cannot reach the target.")
        lines.append("At the largest output, the first diagnostic discards only undriven spatial harmonics. The second chooses the best coefficients in the trained space separately at every time, using the reference projections. Both are lower bounds on the measured bank error.")
        table(lines,['Dimensions','Side','Omitted harmonics','Best in span','Measured worst'],floors)
    bank_wins=[]
    lin_wins=[]
    for dim,z in data.items():
        if not z['qualified']:
            messages.append(f"The bank failed qualification in {dim} dimensions. Worst held-out error was {pct(z['worst'])}. Solver times remain visible. There is no matched ratio on failed panels.")
        for n,grid in z['grids'].items():
            ans=grid['matches']['Any_all']
            if ans['ratio'] is None: continue
            if ans['ratio']>1: bank_wins.append(f"{dim}D/{n}")
            for m in ('Lin2','Lin4'):
                x=grid['matches'][m+'_all']['ratio']
                if x is not None and x<1:
                    lin_wins.append(f"{dim}D/{n}")
                    break
    messages.append('The bank beat every listed comparator at '+', '.join(bank_wins)+'.' if bank_wins else 'The bank never beat the fastest eligible comparator.')
    messages.append('A linearized solver beat the bank at '+', '.join(lin_wins)+'.' if lin_wins else 'No passing linearized solver beat a qualified bank.')
    lines.extend(messages)
    log.extend(messages)
    lines.append("The figures align each point with its worst error below the axis. A dash means there was no qualifying solver. The bank is shown even when it misses. The time scale is logarithmic above a short linear interval at zero.")
    cols=['FFT','Delta','FD8','Real','Lin2','Lin4']+(['Marg'] if sym else [])
    def value(g,m):
        tag=g['solo'][m+'_all']
        if not tag: return '—'
        cell=g['cells'][tag]
        return f"{cell['ms'][0]:.4g} / {pct(cell['worst'])}"
    lines.append("Each solver entry gives the cheapest passing time in milliseconds and its worst error.")
    table(lines,['Dimensions','Side',*cols],[[dim,n,*[value(g,m) for m in cols]] for dim,z in data.items() for n,g in z['grids'].items()])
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
        fixed(lines,log,data)
        msg=(r"This reducible family cannot test the proposed $N$ versus $N^D$ cost law. At fixed physics and tolerance, output side, velocity quadrature and solver resolution are distinct choices. Returning dense fields alone requires $N^D$ values per frame. A solver can also evolve a smaller grid and transfer the answer. "
             "Neither reduced evolution nor those transfers imply a dimension-independent total cost.")
        lines.append(msg)
        log.append(msg)


def section(lines,log,proofs):
    menu=training(lines,log)
    if 'obtest' in proofs: measured(lines,log,'obtest',menu)
    if 'morefit' in proofs:
        larger(lines,log,menu)
    for tag in ('moretest','sym'):
        if tag in proofs: measured(lines,log,tag,menu)
    lines+=['','[Development sweep and complete dimension timings, including native and transferred matches](COUPLED-MENU.md)']
    menu_end(menu,'COUPLED-MENU.md')


def larger(lines,log,menu):
    fit=read('checks/morefit.json')
    r=read('runs/morefit/output/result.json')
    initial=read('runs/obfit/output/result.json')
    title='### Post-data replication with a larger development cohort'
    msg=(f"The first oblique study had only {len(initial['rows'][0]['params'])} development cases per dimension. After seeing a held-out miss, we kept all original results and registered a separate search on {len(r['rows'][0]['params'])} fresh development cases per dimension. "
         "It uses the same training data, networks, ordered basis and candidate menus. The original test cases stay outside selection. The new test uses independent seeds. This replication was motivated by the earlier failure.")
    rows=[]
    for dim,z in fit['summary'].items():
        w,b=z['choice']
        key=f'w{w}b{b}'
        row=r['rows'][int(dim)//2-1]
        rows.append([dim,w,b,b**(int(dim)//2),pct(z['errors'][key]),len(z['errors']),
                     f"{row['ref_seconds']:.4g}",f"{z['seconds']:.4g}"])
        menu+=['',f"### Replication development at {dim} dimensions"]
        table(menu,['Trial','Worst error'],[[k,pct(err)] for k,err in z['errors'].items()])
    for dest in (lines,log):
        dest.extend(['',title,'',msg])
        table(dest,['Dimensions','Width','Rule side','Nodes','Development worst','Scored','Reference s','Search s'],rows)
    for dim,z in fit['summary'].items():
        minima=', '.join(f"{n} → {pair[0]} / {pair[1]**(int(dim)//2):,}" for n,pair in z['by_side'].items())
        lines.append(f"In {dim} dimensions the first passes by side, written as side → width / nodes, were {minima}.")


def fixed(lines,log,data):
    lines+=['','#### Does the solve scale like the number of output values?','',
            r"The table holds the request side $N$ fixed within each row. Entries for native solvers give the solve stage in milliseconds, the step count and the worst error. Each uses the cheapest complete passing native query. The bank uses its frozen development choice."]
    rows=[]
    for dim,z in data.items():
        for n,p in z['grids'].items():
            b=p['cells'][p['bank']]
            fields=[]
            for arm in ('FFT','Real'):
                label=p['solo'][arm+'_native']
                if label:
                    q=p['cells'][label]
                    fields.append(f"{q['ms'][2]:.5g} / {label.split('_')[-1]} / {pct(q['worst'])}")
                else: fields.append('—')
            rows.append([dim,n,f"{int(n)**int(dim):,}",f"{b['ms'][2]:.5g}",f"{b['ms'][3]:.5g}",pct(b['worst']),*fields])
    table(lines,['Dimensions','Side','Values per frame','Bank solve ms','Bank decode ms','Bank worst','Native FFT','Native Real'],rows)
    dim=max(data,key=int)
    z=data[dim]
    ns=sorted(z['grids'],key=int)
    def stages(n):
        q=z['grids'][n]
        return q['cells'][q['bank']]['ms']
    lo,hi=ns[0],ns[-1]
    small,big=stages(lo),stages(hi)
    msg=(f"At {dim} dimensions, going from side {lo} to {hi} multiplies the output size by {(int(hi)/int(lo))**int(dim):.4g}. "
         f"The bank solve changes from {small[2]:.4g} to {big[2]:.4g} ms, decode from {small[3]:.4g} to {big[3]:.4g} ms, and total from {small[0]:.4g} to {big[0]:.4g} ms.")
    if not z['qualified']: msg+=' These bank times miss the accuracy gate.'
    lines.append(msg)
    log.append(msg)
    if all(v['qualified'] for v in data.values()): limits(lines,log,data)


def lead(lines,log,proofs):
    if 'sym' not in proofs or 'obtest' not in proofs: return
    info=proofs['sym']['summary']
    total=sum(len(z['grids']) for z in info.values())
    wins=sum(g['matches']['Marg_all']['ratio'] is not None and g['matches']['Marg_all']['ratio']<1
             for z in info.values() for g in z['grids'].values())
    initial=proofs['obtest']['summary']
    dim=max(initial,key=int)
    text=(f"On additive waves, a one-pair grid with the same extension beat the bank in {wins} of {total} comparisons. "
          f"On oblique waves, the initial bank missed in {dim} dimensions with {pct(initial[dim]['worst'])} worst error.")
    if 'moretest' in proofs:
        z=proofs['moretest']['summary']
        text+=' The separate replication reached '+', '.join(f"{pct(a['worst'])} worst in {d} dimensions" for d,a in z.items())+'.'
        values=[p['matches']['Any_all'] for a in z.values() for p in a['grids'].values()]
        linear=sum((m['winner'] or '').startswith('Lin') and m['ratio']<1 for m in values)
        text+=f" The linearized solver was fastest in {linear} of {len(values)} panels."
    text+=' The oblique family reduces to linear waves and cannot test the proposed dimension law.'
    for dest in (lines,log): dest.extend(['',text,''])


def limits(lines,log,data):
    grid=[]
    wins=[]
    gaps=[]
    solve=[]
    for d,z in data.items():
        rows=[]
        for n,p in z['grids'].items():
            b=p['cells'][p['bank']]['ms']
            solve.append(b[2])
            choice=min((p['solo'][arm+'_all'] for arm in ('Real','FFT','Delta','FD8') if p['solo'][arm+'_all']),key=lambda k:p['cells'][k]['ms'][0])
            c=p['cells'][choice]
            rows.append(c['ms'][0]/b[0])
            grid.append([d,n,choice,pct(c['worst']),f"{rows[-1]:.3g}×"])
            linear=p['cells'][p['solo']['Any_all']]
            if d!=max(data,key=int): gaps.append(b[0]-linear['ms'][0])
        wins.append(rows)
    verify=read('report_config.json')['verifier']
    fit=read('checks/morefit.json')['summary']
    nodes=[f"{z['choice'][1]}^{int(d)//2}" for d,z in fit.items()]
    messages=[
        (r"This linear-regime family cannot test the dimension hypothesis. Each wave’s velocity dependence after factoring out the Maxwellian reduces to $q\cdot v$. "
         f"The independent verifier reported unexplained variance {verify['unexplained']:.0e} and at most {pct(verify['outside_bound'])} outside the driven modes. The bank march has no quadratic term. The driven waves do not close a quadratic triad."),
        (f"Against the cheapest nonlinear grid solver, the median time ratios across sides are {np.median(wins[0]):.2f}× and {np.median(wins[1]):.2f}× in the first two dimensions tested. They range from {min(wins[2]):.1f}× to {max(wins[2]):.1f}× in the last. The bank solve stays near {np.mean(solve):.2f} ms. Some solvers pass on only {min(int(q[2].split('_')[1]) for q in grid)}–{max(int(q[2].split('_')[1]) for q in grid if q[0]!=min(data,key=int))} position points per axis. At side {n} in {d} dimensions the cheapest nonlinear solver is {choice.split('_')[0]} at {grid[-1][-1]}."),
        (f"The linearized solver was fastest in all {len(grid)} panels. Its advantage over the bank was {min(gaps):.3f}–{max(gaps):.3f} ms in the lower dimensions and {1-linear['ms'][0]/b[0]:.0%} at side {n} in {d} dimensions."),
        ("The offline tensor rules used $"+", ".join(nodes)+"$ velocity nodes. That count grows exponentially with the number of velocity directions. It stayed fixed when the output grid changed.")]
    for dest in (lines,log):
        dest.extend(['','#### What the oblique replication measures','',messages[0],'',*['- '+s for s in messages[1:]]])
    table(lines,['Dimensions','Side','Fastest nonlinear grid','Worst','Grid / bank'],grid)
