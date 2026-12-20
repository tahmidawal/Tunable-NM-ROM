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
