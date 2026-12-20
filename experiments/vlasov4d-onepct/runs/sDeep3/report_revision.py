from report import read,table,pct,names,emit
from report_match import fmt
import numpy as np
import matched


def stages(b):
    return ' / '.join(f'{x:.4g}' for x in [*b['ms'][1:],b['ms'][0]])


def cold(lines,log,items):
    rows=[]
    for n,d in items.items():
        base,strict=[matched.panel(d,int(n),joint) for joint in (False,True)]
        bank=base['cells'][base['bank']]
        row=[n,pct(bank['median'])+' / '+pct(bank['worst']),stages(bank)]
        for p in (base,strict):
            m=p['matches']['Any_all']
            if m['winner']:
                win=p['cells'][m['winner']]
                row.extend([m['winner'],pct(win['median'])+' / '+pct(win['worst']),stages(win),fmt(m)])
            else: row.extend(['—']*4)
        rows.append(row)
    target=matched.TARGET
    lines.append(f"Cold beams at two tolerances. The shared threshold allows up to {target:.0%} for each method. The stricter search also requires the solver to match or improve both the bank median and its worst error. Both limits and the winner are recomputed in each paired bootstrap draw. Errors show median / worst. Times give encode / solve / output / total in ms. Output includes interpolation for transferred solutions and reconstruction for the bank.")
    headers=['Side','Bank errors','Bank times']
    for lab in (f'{target:.0%}','Strict'):
        headers.extend([lab+' solver','Errors','Times','Ratio and interval'])
    table(lines,headers,rows)
    table(log,headers,rows[-1:])
    return rows


def historical(lines,log):
    lines+=['','### How matching and output size change the old cold-beam comparison','']
    rows=cold(lines,log,read('checks/bNr.json')['summary'])
    a=read('../vlasov4d-large/v2/checks/a3fits.json')['match']
    label='w16_112_128_48'
    _,x,v,_=label.split('_')
    z=a['match']['dense']['inclusive'][label]['joint']
    b=a['cells'][label]['dense']
    msg=(f"The earlier [large-grid study](../vlasov4d-large/REPORT.md) reported {z['ratio'][0]:.3g}× at {x} position and {v} velocity points per axis. It required the solver to match the bank’s {pct(b['median'][0])} median and {pct(b['worst'][0])} worst error. "
         f"Here the original equal-side menu at {x} gave {next(row[-1] for row in rows if row[0]==x)} under that stricter rule. "
         "The output shapes, cohorts and candidate lists differ. Much of the gap at small sides disappears as the cost of writing the fields grows. The old threshold winner sat at the cheap edge of the search.")
    lines.append(msg)
    log.append(msg)
    data=read('checks/matched.json')['panels']['N']
    limits=list(data)
    hi=data[limits[-1]]
    b=hi['cells'][hi['bank']]
    g=hi['cells'][hi['matches']['Any_all']['winner']]
    sides=[limits[0],x,limits[-1]]
    matches=', '.join(f"{data[n]['matches']['Any_all']['ratio']:.3g}× at {n}" for n in sides)
    lines.append(f"In that single historical allocation the threshold ratio was {matches}. At side {limits[-1]}, the solver spent {g['ms'][2]:.4g} ms marching and {g['ms'][3]:.4g} ms interpolating. The bank spent {b['ms'][2]:.4g} ms marching and {b['ms'][3]:.4g} ms decoding. The updated panels use separate allocations and must not be compared by absolute elapsed time across jobs.")


def orders(lines,log):
    r=read('runs/fOrder/output/result.json')
    q=read('checks/fOrder.json')['summary']
    assert all(x['qualified'] for x in q.values())
    note=("Real applies a conservative finite difference stencil directly to each position and velocity line. It translates whole cells by permutation and applies the centered Lax–Wendroff polynomial to the remaining fraction, at most half a cell. Its only FFT in the evolution is for Poisson. FD8 applies exact exponentials of an eighth-order stencil through FFTs, with costs similar to spectral splitting. "
          f"Spatial order uses smooth periodic fields transported in both directions at Courant number {r['cfl']}. Time order uses nonlinear Landau fields on a fixed {r['reference'][0]} by {r['reference'][1]} grid per pair against {r['reference'][2]} steps of the same method. The spatial test isolates advection and does not measure the full plasma solver’s spatial error.")
    lines.extend(['','## Separate field checks for space and time','',note])
    rows=[]
    for method,values in q.items():
        for label,key,order in [('mesh','space','spatial'),('steps','time','temporal')]:
            rows.append([method,label,', '.join(str(x) for x in r[label]),', '.join(map(pct,values[key])),
                         ', '.join(f'{x:.5g}' for x in values[order])])
    headers=['Solver','Refined','Sequence','Median field errors','Orders']
    table(lines,headers,rows)
    log.extend(['','## Field convergence','',note])
    table(log,headers,rows)


def menu_detail(menu,p,heading):
    menu.extend(['','### '+heading])
    def format_field(z):
        return '—' if z is None else pct(z)
    table(menu,['Run','Source','Median','Worst','Full','Field','Misses','Slow','Encode / solve / output / total ms'],
          [[tag,z['source'],pct(z['median']),pct(z['worst']),pct(z['full']),format_field(z['field']),
            z['misses'],z['slow'],stages(z)] for tag,z in p['cells'].items()])
    if 'solo' in p:
        table(menu,['Selection independent of bank','Run','Worst','Total ms'],
            [[label,key or '—',pct(p['cells'][key]['worst']) if key else '—',
              f"{p['cells'][key]['ms'][0]:.5g}" if key else '—'] for label,key in p['solo'].items()])
    for lab,schema in [('Threshold','matches'),('Bank median and worst','strict')]:
        if schema in p:
            table(menu,[lab,'Chosen run','Worst','Ratio and interval','Unmatched draws'],
                 [[key,m['winner'] or '—',pct(p['cells'][m['winner']]['worst']) if m['winner'] else '—',
                   fmt(m),m['misses']] for key,m in p[schema].items()])


def menu_start(title):
    return ['# '+title,'','Each run label gives the solver, position side, velocity side and steps. The two linear solvers use a mode in place of a position grid. The bank lists output sides. Each match repeats eligibility and minimum time selection over paired resamples. The [report](REPORT.md) gives the hardware and sampling rules.']


def menu_end(menu,path):
    menu+=['','## Glossary','',
        '- Bank denotes the learned model. Marg extends one nonlinear marginal. FFT uses spectral translations. Delta advances just the perturbation. FD8 exponentiates a centered stencil through FFTs. Real uses local finite differences. Lin2 and Lin4 are linearized solvers.',
        '- Median and worst summarize case peak errors relative to the perturbation. Full is the worst error relative to the distribution. Field is the normalized electric energy error where measured. Misses count threshold failures. Slow counts timing repetitions above three times their case median.',
        '- Native uses the destination side. Coarse uses smaller sources with transfer included. Smallest ranks passing coarse grids by point count. Transfer permits a finer source. All includes every source. Any includes every comparator.',
        '- Encode initializes the state. Solve advances it. Output includes interpolation or reconstruction. Total is end-to-end time in milliseconds. A ratio divides solver time by bank time. Unmatched draws lack an eligible pair. A dash marks missing or ineligible entries.']
    emit(path,menu)


def series(panels):
    return {n:panels[n] for n in sorted(panels,key=int)}


def method_table(lines,sizes):
    methods=sorted({z[:-4] for p in sizes.values() for z in p['matches'] if z.endswith('_all') and z!='Any_all'})
    table(lines,['Side',*methods],[[n,*[fmt(p['matches'].get(m+'_all',dict(winner=None))) for m in methods]] for n,p in sizes.items()])


def leader(lines,data,n):
    rows=[]
    for k in 'LTN':
        if str(n) not in data.get(k,{}): continue
        p=data[k][str(n)]
        m=p['matches']['Any_all']
        b=p['cells'][p['bank']]
        x=p['cells'].get(m['winner'])
        rows.append([names[k],f"{b['ms'][0]:.4g}",pct(b['worst']),m['winner'] or '—',
                     f"{x['ms'][0]:.4g}" if x else '—',pct(x['worst']) if x else '—',fmt(m)])
    if rows:
        lines.append(f"At side {n}, the updated search gives these within-job comparisons. Each method meets the common threshold. The solver may be less accurate than the bank. A ratio above unity favors the bank.")
        table(lines,['Family','Bank ms','Bank worst','Cheapest eligible','Solver ms','Solver worst','Ratio and interval'],rows)


def common(lines,log):
    revised=read('checks/revised.json')
    results=revised['panels']
    menu=menu_start('Common-grid comparison')
    lines.extend(['','## Re-timed solvers on identical grids and step counts','',
           f"Each method must stay within {revised['target']:.0%} on every case. All grid solvers receive exactly the same candidate triples. The linearized solvers share a velocity and step menu. Real uses a local stencil. FD8 uses FFTs. Transfer includes interpolation even when the source is finer than requested. "
           f"The intervals resample cases in pairs {revised['B']:,} times with seed {revised['seed']}, repeating the search. The winning time is a minimum over the listed trials. The interval excludes uncertainty from repeated benchmarking on other machines.",
           '',"The [full updated menu](COMMON-MENU.md) includes every error, stage split, native and coarse match, smallest eligible coarse grid and rejected bootstrap draw count. Each ratio uses a single job. Each plot uses a single allocation.",
           '',"For each measured query the archive now includes raw reference and output values on a common sub-lattice at every time. The [raw replay](revise.py) uses only those values, bank weights and coefficients for its sample checks. Full-grid checks additionally use the job’s block sums and reference projections."])
    for k in 'LTN':
        if k not in results: continue
        sizes=series(results[k])
        title='### '+names[k]+' on the common menu'
        lines+=['',title,'']
        log+=['',title,'']
        rows=[]
        for n,p in sizes.items():
            win=p['matches']['Any_all']
            b=p['cells'][p['bank']]
            x=p['cells'].get(win['winner'])
            rows.append([n,p['job'],p['gpu'],pct(b['worst']),f"{b['ms'][0]:.5g}",win['winner'] or '—',
                        pct(x['worst']) if x else '—',f"{x['ms'][0]:.5g}" if x else '—',fmt(win)])
            menu_detail(menu,p,names[k]+f" at {n} in job {p['job']}")
        headers=['Side','Job','GPU','Bank worst','Bank ms','Cheapest','Solver worst','Solver ms','Ratio and interval']
        table(lines,headers,rows)
        table(log,headers,rows)
        method_table(lines,sizes)
        for tag in dict.fromkeys(p['tag'] for p in sizes.values()):
            lines.extend(['',f"![Stage times and eligible solver times with worst errors](figures/{tag}.png)",''])
        if k!='N':
            wins=[n for n,p in sizes.items() if (p['matches']['Any_all']['winner'] or '').startswith('Lin')]
            msg='The linearized solver was fastest at sides '+', '.join(wins)+'.' if wins else 'The linearized solver never won this menu.'
            lines.append(msg)
            log.append(msg)
            if k=='T':
                lines.append("The old two-stream FFT and FFT-stencil ranking cannot establish a stencil advantage. The two methods previously received different sources.")
                old=read('checks/matched.json')['panels']['T']
                side=max(old,key=int)
                if side in sizes:
                    m=old[side]
                    u=sizes[side]
                    stencil=m['matches']['FD8_all']['winner']
                    spec=m['matches']['FFT_all']['winner']
                    msg=(f"At side {side} the old job gave {m['cells'][stencil]['ms'][0]:.3g} ms for {stencil} versus {m['cells'][spec]['ms'][0]:.3g} ms for {spec}. "
                         f"Here are the new times within a single job at the former stencil winner’s grid and step count. Treat Real, FFT and FD8 as tied. They share the same output transfer, about {u['cells'][stencil]['ms'][3]:.1f} ms each. Velocity side {stencil.split('_')[2]} is the menu edge. Smaller velocity grids remain untested.")
                    lines.append(msg)
                    log.append(msg)
                    comparison=[]
                    for method in ('FFT','Delta','FD8','Real'):
                        label=stencil.replace('FD8',method)
                        cell=u['cells'][label]
                        comparison.append([label,pct(cell['median']),pct(cell['worst']),f"{cell['ms'][0]:.5g}"])
                    for dest in (lines,log): table(dest,['Run','Median','Worst','Total ms'],comparison)
        else:
            items={n:read(f"checks/{p['tag']}.json")['summary'][n] for n,p in sizes.items()}
            cold(lines,log,items)
            brackets(lines,log,sizes)
    if revised['focus']:
        sizes=series(revised['focus'])
        note=(f"The refined cold-beam menu adds a Cartesian search after inspecting the first common-grid cases. All methods see the same sources. Any candidate above {revised['target']:.0%} on the first case is already ineligible. The refinement omits those clocks and preserves their raw scores. This cannot change eligibility on the complete cohort. Its intervals condition on that screen. Every surviving candidate and the bank are timed again together.")
        lines.extend(['','### Cold beams after the finer search','',note])
        log.extend(['','### Refined cold-beam measurements','',note])
        count=len(read("checks/"+next(iter(sizes.values()))['tag']+'.json')['summary'][next(iter(sizes))][next(iter(next(iter(sizes.values()))['cells']))])
        lines.append(f"The displayed winning intervals for both tolerances equal the min–max over all {count**count} ordered resamples of the {count} cases. They describe case variation only.")
        counts=[]
        for n,p in sizes.items():
            inputs=read(f"checks/{p['tag']}.json")['summary'][n]
            for key in ('matches','strict'):
                np.testing.assert_allclose(exact_range(inputs,key=='strict'),p[key]['Any_all']['ci'])
            counts.append([n,p['job'],p['gpu'],len(p['failed'])+len(p['cells']),len(p['failed']),len(p['cells'])])
            menu_detail(menu,p,f"Refined cold beams at {n} in job {p['job']}")
            table(menu,['Rejected before timing','First-case peak'],[[q,pct(e)] for q,e in sorted(p['failed'].items())])
        table(lines,['Side','Job','GPU','Candidates','Screen failures','Timed'],counts)
        cold(lines,log,{n:read(f"checks/{p['tag']}.json")['summary'][n] for n,p in sizes.items()})
        method_table(lines,sizes)
        brackets(lines,log,sizes)
        for tag in dict.fromkeys(p['tag'] for p in sizes.values()):
            lines.extend(['',f"![Refined menu stage times and errors](figures/{tag}.png)",''])
    raw=[[key,len(z['scores']),pct(np.max(list(z['scores'].values()))),z['gate']['swap']['failed'],z['gate']['shift']['failed']] for key,z in revised['raw'].items()]
    lines.append("The raw checks rescore a fixed sub-lattice without any reference projections. Sparse samples can miss errors elsewhere. The full grid remains the qualification metric.")
    table(lines,['Run','Sides','Worst raw sample error','Rejected swaps','Rejected shifts'],raw)
    menu_end(menu,'COMMON-MENU.md')


def brackets(lines,log,sizes):
    lines+=['','#### Where the cold-beam search stops','',
            'Each column shows the nearest smaller value tested with the other two coordinates and method fixed. If that point passes, the next failing point below it is also shown where available. Errors are case maxima except for entries labeled screen, which already failed on the first case. Short marches include timed linear interpolation to the required frames. Eligibility for the stricter match also depends on the median.']
    rows=[]
    for n,p in sizes.items():
        for schema in ('matches','strict'):
            tag=p[schema]['Any_all']['winner']
            if not tag: continue
            arm,*spec=tag.split('_')
            row=[n,'Threshold' if schema=='matches' else 'Strict',tag]
            for idx in range(3):
                choices=[]
                candidates={**p['cells'],**{z:dict(worst=v,screen=True) for z,v in p.get('failed',{}).items()}}
                for z,cell in candidates.items():
                    method,*q=z.split('_')
                    if arm!=method or int(q[idx])>=int(spec[idx]) or q[:idx]+q[idx+1:]!=spec[:idx]+spec[idx+1:]: continue
                    choices.append((int(q[idx]),cell))
                if not choices: row.append('—')
                else:
                    b=p['cells'][p['bank']]
                    details=[]
                    for x,c in sorted(choices,reverse=True):
                        ok=c['worst']<=matched.TARGET and (schema=='matches' or
                                (c['median']<=b['median'] and c['worst']<=b['worst']))
                        status='passes' if ok else 'screen' if c.get('screen') else 'fails'
                        if not details or not ok: details.append(f"{x} · {pct(c['worst'])} · {status}")
                        if not ok: break
                    row.append(' / '.join(details))
            rows.append(row)
    headers=['Side','Match','Winner','Smaller position','Smaller velocity','Fewer steps']
    table(lines,headers,rows)
    table(log,headers,rows[-2:])
    if all('failed' in p for p in sizes.values()):
        confirmed=sum(all('fails' in item or 'screen' in item for item in row[3:]) for row in rows)
        nearest=sum(all("passes" not in item and item!="—" for item in row[3:]) for row in rows)
        msg=(f"Of {len(rows)} refined selections across both matching rules, {confirmed} have a failing smaller candidate in every coordinate with the other two fixed. Only {nearest} of {len(rows)} have a failing nearest smaller neighbor on every axis. The optimum over all possible grids and integrators is unknown.")
        lines.append(msg)
        log.append(msg)


def rate_windows(lines,log):
    r=read('runs/aT/output/result.json')
    archives=[np.load(f'runs/aT/output/ref{i}.npz') for i in range(len(r['params']))]
    y=np.stack([2*np.fft.fft2(a['rate_rho'],norm='forward')[:,1,0].real for a in archives])
    t=np.linspace(0,r['T'],y.shape[1]+1)[1:]
    theory=read('checks/aT.json')['summary']['rate_median'][2]
    windows=[]
    for start in (8,10,12):
        ix=t>=start
        slope=np.polyfit(t[ix],np.log(abs(y[:,ix])).T,1)[0]
        windows.append(f"{np.median(slope):.5g} over $[{start},{r['T']}]$")
    text=("The reference itself gives median log-amplitude slopes of "+', '.join(windows)+
          f", against a linear root of {theory:.5g}. These post-data windows show the sensitivity of the two-stream fit.")
    lines.append(text)
    log.append(text)


def exact_range(items,strict):
    from itertools import product
    keys=sorted(items,key=lambda k:k.startswith('Bank'))
    count=len(items[keys[0]])
    draws=np.array(list(product(range(count),repeat=count)))
    e=np.array([[z['error'] for z in items[k]] for k in keys])[:,draws]
    ms=np.median(np.array([[z['ms'][0] for z in items[k]] for k in keys])[:,draws],-1)
    ok=e.max(-1)<=matched.TARGET
    if strict:
        for value in (np.median(e,-1),e.max(-1)): ok&=value<=value[-1]
    ratios=np.min(np.where(ok,ms,np.inf)[:-1],0)/ms[-1]
    return [ratios.min(),ratios.max()]


def headline(best,revised,n):
    a,b=[best[k]['Any_all'] for k in ('matches','strict')]
    bank=best['cells'][best['bank']]['ms']
    g=best['cells'][a['winner']]['ms']
    prev=sorted(revised['panels']['N'],key=int)[-2]
    compare=[revised[k][prev] if k=='focus' else revised[k]['N'][prev] for k in ('focus','panels')]
    label=lambda v:f"{v['ratio']:.3f}× [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
    return (f"At side {n}, cold beams gave {label(a)} at {matched.TARGET:.0%} and {label(b)} matching the bank’s median and worst errors. Solve took {g[2]:.1f} ms for the solver versus {bank[2]:.1f} ms for the bank. Output took {g[3]:.1f} versus {bank[3]:.1f} ms. "
            f"At side {prev}, within-job threshold ratios differed by GPU and search panel, "+' and '.join(f"{p['matches']['Any_all']['ratio']:.2f}× on {p['gpu']}" for p in compare)+". These panels cannot isolate a hardware effect. The refined intervals give the min–max across all four-case resamples conditional on the rejection screen. Landau favors the linearized solver. The three leading two-stream methods are effectively tied.")
