"""Generate the immutable Stage P record from the accepted classical evidence."""
import sys
import json
import numpy as np
from pathlib import Path
from plan import C
from accept import load
def summarize(name):
    proof=load(Path(f'checks/accept-w{name}.json'))
    data=load(Path(f'runs/w{name}/archive/output/result.json'))
    rows=data['rows']
    def vals(k):
        return np.array([max(rows[f'{k}/{i}']['scores'][1:]) for i in range(C['pilot_cases'])])
    grids=C['spectral']
    gap=[max(vals(k)) for k in ['spaceGap','timeGap']]
    bound=float(np.median(vals('tail')))
    first=next((n for n in grids if np.median(vals(f'space/{n}'))<=C['target']),None)
    cross=max(vals('full'))
    passed=bool(first and first>=512 and first*2<=data['meta']['ref'] and
                max(gap)<C['ref_limit'] and bound>C['target']+sum(gap) and cross<1e-10)
    rec=dict(job=proof['job'],source=proof['commit'],passed=passed,first=first,bound=bound,cross=cross,
             space=gap[0],time=gap[1],medians=[float(np.median(vals(f'space/{n}'))) for n in grids],**data['meta'])
    return rec

def main():
    which=sys.argv[1]
    z=summarize(which)
    p=Path('checks')/f'{which}.json'
    p.write_text(json.dumps(z,indent=2)+'\n')
    md=f"""### Classical evidence from {which} job {z['job']}

Source {z['source']}. The reference used side {z['ref']} and {z['steps']} steps. Maximum changes under refinement to side {z['check']} and step doubling were {z['space']:.5g} and {z['time']:.5g}. Full-square versus strip maximum discrepancy was {z['cross']:.5g}.

| Grid side | Median relative error |
|---|---|
"""
    md+=''.join(f'| {n} | {e:.6g} |\n' for n,e in zip(C['spectral'],z['medians']))
    md+=f"""
The median missing-energy lower bound for every side below 512 is {z['bound']:.6g}. First passing sampled side is {z['first']}. Qualification {'passed' if z['passed'] else 'failed'}. The held-out cohort remains sealed. The [evidence](v3/checks/{which}.json) and [reconstruction gate](v3/checks/accept-w{which}.json) come from classical data alone.
"""
    print(md)
if __name__=='__main__': main()
