"""Render the complete menu and the same-job matched comparisons."""
from report import read,table,pct,names,emit


def fmt(match):
    if match['winner'] is None: return '—'
    lo,hi=match['ci']
    return f"{match['ratio']:.3g}× [{lo:.3g}, {hi:.3g}]"


def section(lines,log,results):
    q=read('checks/ord.json')['summary']
    assert q['qualified']
    lines.extend(['','## Historical comparison with unequal solver menus','',
       f"All matches require the bank and comparator to pass {results['target']:.0%} on every case. "
       "A ratio above unity means the bank was quicker. Intervals resample cases together and repeat the search for the cheapest passing configuration. "
       f"They use {results['B']:,} draws at seed {results['seed']}. They describe this cohort and this menu. They exclude training and machine variability.",
       '',"Each comparison uses one allocation, including a fresh bank timing. The source can be smaller or larger than the output grid. Transfer time is included. "
       "A dash denotes no eligible point estimate. The [complete tables](MENU.md) give every timed error, the fastest native and coarse matches, the smallest passing coarse source and the number of draws without a match.",
       '',f"The FFT-applied stencil showed effective time-splitting orders of {q['observed'][0]:.4g} and {q['observed'][1]:.4g}. The derivative and Laplacian symbols gave final orders of {q['symbols'][-1][0]:.4g} and {q['symbols'][-1][1]:.4g}. The grid varied too. This check alone cannot validate spatial order on fields."])
    table(lines,['Side','Steps','Median error','Worst error'],[[n,s,pct(e),pct(w)] for n,s,e,w in zip(
        read('runs/ord/output/result.json')['mesh'],read('runs/ord/output/result.json')['steps'],q['median'],q['worst'])])
    menu=['# All matched Vlasov configurations','',
          'These are final within-job measurements for the [registered menu](DESIGN.md). All intervals use whole-case resampling.','',
          'Run labels give method, spatial side, velocity side and steps. The linear methods have no spatial grid. Transfer indicates a source larger than the output in at least one axis. The bank label gives the output sides.']
    for k,sizes in results['panels'].items():
        r=read('runs/b'+k+('r' if k=='N' else '')+'/output/result.json')
        lines+=['',f"### {names[k]} on {r['gpu']} in job {r['job_id']}",'']
        lines.append(f"![Synchronized latency by stage and eligible method](figures/match{k}.png)")
        lines.append(f"![Largest grid at the shared threshold](figures/fixed{k}.png)")
        rows=[]
        for n,p in sizes.items():
            m=p['matches']['Any_all']
            bank=p['cells'][p['bank']]
            best=p['cells'].get(m['winner'])
            rows.append([n,pct(bank['worst']),f"{bank['ms'][0]:.4g}",m['winner'] or '—',
                         pct(best['worst']) if best else '—',f"{best['ms'][0]:.4g}" if best else '—',fmt(m)])
            menu+=['',f"## {names[k]} at side {n}",'']
            table(menu,['Run','Source','Median','Worst','Full','Field','Misses','Slow','Total ms','Encode ms','March ms','Output ms'],
                 [[label,d['source'],*[pct(d[j]) for j in ('median','worst','full','field')],d['misses'],d['slow'],
                   *[f'{x:.6g}' for x in d['ms']]] for label,d in p['cells'].items()])
            table(menu,['Selection','Chosen run','Ratio and interval','Unmatched draws'],
                 [[name,m['winner'] or '—',fmt(m),m['misses']] for name,m in p['matches'].items()])
        headers=['Side','Bank worst','Bank ms','Fastest eligible','Its worst','Its ms','Ratio and interval']
        table(lines,headers,rows)
        lines+=['The following ratios include transfer. Each column searches only that method.']
        methods=[x[:-4] for x in next(iter(sizes.values()))['matches'] if x.endswith('_all') and x!='Any_all']
        table(lines,['Side',*methods],[[n,*[fmt(p['matches'][m+'_all']) for m in methods]] for n,p in sizes.items()])
        if k!='N':
            winners=[n for n,p in sizes.items() if (p['matches']['Any_all']['winner'] or '').startswith('Lin')]
            lines.append('The linearized solver was fastest at sides '+', '.join(winners)+'.' if winners else 'No linearized entry won the full menu.')
            best_linear=min(row["worst"] for tag,row in p["cells"].items() if tag.startswith("Lin"))
            lines.append(f"At side {n}, the smallest worst-case error of any linearized method was {pct(best_linear)}.")
        else:
            failed=[n for n,p in sizes.items() if p["matches"]["Any_native"]["winner"] is None]
            if failed: lines.append("No native comparator passed at sides "+", ".join(failed)+". The eligible solvers there used larger source grids and returned samples at the requested nodes.")
        log.extend(['',f"### {names[k]} matched comparison",''])
        table(log,headers,rows[-1:])
    menu+=['## Glossary','',
       '- FFT uses Fourier translations. Delta evolves the perturbation and adds the analytic background. FD8 applies exact exponentials of an eighth-order stencil by FFT. Lin2 and Lin4 evolve the linearized fundamental wave by second- and fourth-order splitting.',
       '- Native uses the requested side. Coarse uses smaller grids and interpolation. Smallest ranks passing coarse grids by point count first. All includes transferred answers. Any compares methods.',
       '- Median and worst summarize peak errors across cases. Full changes the denominator to the full distribution. Field measures normalized electric energy error. Misses count threshold failures. Slow counts repetitions over three times the case median.',
       '- Encode prepares data. March advances time. Output includes any transfer. Total is elapsed query time in milliseconds. A ratio divides competitor time by bank time. Unmatched draws lack a valid pair.']
    emit('MENU.md',menu)
