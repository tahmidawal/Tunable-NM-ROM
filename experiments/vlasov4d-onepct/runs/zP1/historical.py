"""Correct the interpretation of the earlier experiment from its archived arrays."""
import numpy as np
from report import pct,table,read

def corrections(doc,proofs,runs,frozen):
    from report_three import short,seq,sec,num,setup,MODES
    a=doc['panels']
    batch=max(a['1'],key=int)
    rows=[]; work=[]; costs=[]
    for d,b in a.items():
        p=int(d)
        t=runs[frozen[d]['tag']]
        f=t['choices']['Factor']
        r,m=map(int,f.split('_')[1:])
        sites=t['train_mesh'][0]**p
        z=b[max(b,key=int)]
        rows.append([2*p,max(b,key=int),*[short(z[k]['Factor']['ratio']) for k in MODES],
                     *[sec(int(j)*b[j]['dense']['Grid']['ms']) for j in ['1','2']]])
        dev=max(np.max(t0['attempts'][str(t0['steps'])]) for key,t0 in t['tuning'].items() if key.startswith(f))
        dense=b['2']['dense']['Factor']
        work.append([2*p,num(r*m),num(sites),num(2*p*sites*r*m),num(b['2']['dense']['Grid']['unknowns']),pct(dev),pct(dense['peak'])])
        fit=setup(frozen,proofs,d,dense)
        costs.append([2*p,t['gpu'],sec(fit),round(t['elapsed']),*[num(int(np.ceil(1000*fit/(b['2'][mode]['Grid']['ms']-b['2'][mode]['Factor']['ms'])))) for mode in MODES]])
    top=max(a,key=int)
    x=proofs['xTime']['summary'][top]['entries'][a[top]['2']['dense']['Factor']['key']]['errors']
    lines=[f"**At batch {batch}, the factor model beats the grid in both lower dimensions.** The pair measurements there are launch-overhead-bound. Nearly constant call time as batch doubles reflects sequential GPU dispatch and cannot establish an arithmetic advantage. Dense grid time rises sharply in the highest dimension, where this earlier study stopped at pairs.",'']
    table(lines,['Dimensions','Largest shared batch','Grid / factor state','Charge + energy','Dense','Grid dense single ms per call','Grid dense pair ms per call'],rows)
    lines.extend([r'Each RK stage visits **every** training position. The proxy $2pSr m$ counts multiply-accumulates for the two field contractions in each of $p$ spatial directions with $S$ sites and ranks $r,m$. It omits streaming, velocity operators and output. Compare growth, since grid cells have different work per cell.',''])
    table(lines,['Dimensions','Factor unknowns','Sites','Field work per stage','Pair dense grid cells','Tuned dev worst across services','Reused dense worst'],work)
    def growth(i):return int(work[-1][i].replace(',',''))/int(work[0][i].replace(',',''))
    lines.extend([f"Field work grew {growth(3):,.0f}× against {growth(4):,.0f}× for grid cells. The {len(x)} reused tests are milder than the development tail in the lower dimensions. Ranks and steps were selected near the cutoff. Individual {2*int(top)}D dense errors were {seq(map(pct,x))}.",''])
    table(lines,['Dimensions','Device','Fit s','Whole development s','State payback','Common payback','Dense payback'],costs)
    h=runs['xChunk3']
    lines.extend([f"Payback divides setup by median pair savings per query, rounded up. It excludes development references and selection. The slowest setup came from an A100. The H200 replicate took {sec(h['timing']['Factor'])} s for setup and {round(h['elapsed'])} s for the whole development run. These costs vary with hardware and the search performed.",'',
                  '**Global denotes a plain POD-Galerkin stand-in throughout these tables.** It has no hyper-reduction. It expands in the entire factor support learned on the original cohort. The project’s sampled bank would require a separate test.',''])
    return lines
