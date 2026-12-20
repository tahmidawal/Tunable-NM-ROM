from report import table,read,pct,emit
from report_match import fmt
import numpy as np


def dimensions(lines,log):
    data=read('checks/cL.json')['summary']
    study=read('runs/cL/output/result.json')
    dims=list(data)
    sides=[str(x) for x in study['mesh']]
    section=['','## Does adding dimensions increase the advantage?','']
    eligible=all(x['qualified'] for x in data.values())
    increases=[]
    for n in sides:
        ratios=[z['grids'][n]['matches']['Any_all']['ratio'] for z in data.values()]
        increases.append(None if None in ratios else bool(np.all(np.diff(ratios)>0)))
    if eligible and all(increases):
        answer='The point estimates increase at every common size on this symmetric family. They do not establish a general dimension law.'
    elif eligible and None not in increases:
        answer='The fastest eligible solver divided by bank time does not increase consistently with dimension. The point estimates do not support a general growing advantage.'
    else:
        answer='The common comparison is incomplete. No dimension trend qualifies.'
    section.extend([answer,'',
        'This is a separate Landau test. The bank uses the same learned velocity features in each direction. It solves one marginal equation by symmetry, then sums its contributions. This omits interactions between directions. The fully nonlinear reference includes them. The linearized solver also exploits symmetry.',
        '',f"Job {study['job_id']} on {study['gpu']} returned {study['frames']} fields per query. The tested sides are deliberately small. A native solve can fail even when a transferred output at the same nodes is accurate."])
    rows=[]
    for d,z in data.items():
        width,b=z['minimum'] or [None,None]
        rule=study['settings'][f'{width}_{b}']['m'] if width else None
        times=[v['cells'][v['bank']]['ms'][0] for v in z['grids'].values()]
        slope=np.polyfit(np.log(np.array(sides,float)),np.log(times),1)[0] if z['qualified'] else None
        rows.append([d,pct(z['fine']),pct(z['time']),width,b,rule,rule**(int(d)//2) if rule else None,
                     pct(z['sweep']['24_96']),f'{slope:.3g}' if slope is not None else '—'])
    table(section,['Dimensions','Fine gap','Time estimate','First width','Rule','Actual nodes','Tensor nodes','Timed worst','Bank slope'],rows)
    section.extend([f"The first passing pair minimizes width and then velocity rule across all cases and sizes. The timed pair was fixed at width {study['width']} and rule {study['rule']}. "
                    "Nodes are used in offline assembly. Tensor nodes count a hypothetical product without symmetry. The bank slope is a log time versus log side fit. Changing output size does not change this rule. A linear growth law for the required quadrature cannot be inferred.",
                    '',f"![Time against dimension](figures/dimension.png)",'',f"![Time against side](figures/side.png)"])
    method_rows=[]
    for d,z in data.items():
        for n,v in z["grids"].items():
            method_rows.append([d,n,*[fmt(v["matches"][key+"_all"]) for key in ("FD8","FFT","Delta","Lin2","Lin4")]])
    section.append("There is a narrower result for the grid solvers. The bank gains on the finite-difference and spectral methods as dimension rises at every fixed side. It beats them in the highest dimension tested. The linearized wave solver remains faster at every side and dimension. Both it and the bank avoid evolving a full tensor of unknowns.")
    table(section,["Dimensions","Side","Finite differences","Spectral","Perturbation FFT","Linear Strang","Linear fourth order"],method_rows)
    summary=[]
    menu=['# Dimension test configurations','',
          'These are the registered finite searches on the symmetry-reduced family. Every error uses the full nonlinear reference.']
    for d,z in data.items():
        menu.extend(['',f'## {d} dimensions',''])
        table(menu,['Width and rule','Worst perturbation error'],[[label,pct(e) if e is not None else 'invalid'] for label,e in z['sweep'].items()])
        for n,p in z['grids'].items():
            menu+=['',f'### Side {n}']
            table(menu,['Run','Median','Worst','Full','Misses','Slow','Total ms','Encode ms','Solve ms','Decode ms'],
                [[tag,pct(c['median']),pct(c['worst']),pct(c['full']),c['misses'],c['slow'],*[f'{x:.6g}' for x in c['ms']]] for tag,c in p['cells'].items()])
            table(menu,['Method','Winner','Ratio and interval','Unmatched draws'],
                [[method[:-4],match['winner'] or '—',fmt(match),match['misses']] for method,match in p['matches'].items() if method.endswith('_all')])
            bank=p['cells'][p['bank']]
            winner=p['matches']['Any_all']
            best=winner['winner']
            summary.append([d,n,pct(bank['worst']),*[f'{x:.4g}' for x in bank['ms']],best or '—',
                            pct(p['cells'][best]['worst']) if best else '—',fmt(winner)])
    table(section,['Dimensions','Side','Bank worst','Total ms','Encode ms','Solve ms','Decode ms','Best competitor','Its worst','Ratio and interval'],summary)
    section+=['[All dimension configurations and sweep errors](DIMENSION-MENU.md)']
    menu+=['## Glossary','',
           'A run label specifies method, spatial side, velocity side and steps. The bank uses output sides. The linear methods have no spatial grid. Width and rule count basis functions and velocity quadrature points. The [main menu](MENU.md) defines the remaining columns and methods.']
    emit('DIMENSION-MENU.md',menu)
    lines.extend(section)
    log.extend(['','## Dimensions','',answer])
    log.append(next(s for s in section if s.startswith("There is a narrower result")))
    table(log,['Dimensions','Largest side','Worst error','Total ms','Winner','Ratio and interval'],[[r[i] for i in (0,1,2,3,7,9)] for r in summary if r[1]==sides[-1]])
