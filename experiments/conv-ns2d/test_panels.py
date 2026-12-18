"""Check case alignment, failed comparisons, width rates, and repetition aggregation on tiny arrays."""
import numpy as np
from fits import C,q34,q5
from plan import levels,costs


def verify():
    rows,data = {},{}
    for m in C['methods']:
        for r in C['widths']:
            for l in levels:
                for s in C['steps']:
                    for i in range(C['cases']):
                        ok = (m,r,l,s,i)!=('GAL',C['widths'][0],'tighter',C['steps'][-1],0)
                        rows[f'run/{r}/{m}/{s}/{l}/{i}']=dict(valid=ok,scores=[5.,1/r])
                data[f'{r}/{m}/{l}']=dict(distance=[[1/s**2]*C['cases'] for s in C['steps'][:-1]],
                                         contaminant=[[0.]*C['cases'] for _ in C['steps']])
    orders,floors=q34(rows,data)
    first = str(C['widths'][0])
    assert 0 not in orders[first+'/GAL/tight']['ids']
    assert 0 in orders[first+'/GAL/prod']['ids']
    assert 0 not in floors['GAL']['ids'] and 0 in floors['LSPG']['ids']
    assert all(abs(v['rate']-2)<1e-10 for v in orders.values())
    assert all(abs(v['rate']+1)<1e-10 for v in floors.values())
    for kind,n,s in costs():
        for rep in range(C['reps']):
            for i in range(C['cost_cases']):
                t = (i+1)*(1 if rep else 99)
                rows[f'cost/{kind}/{n}/{s}/{rep}/{i}']=dict(
                    valid=True,scores=[2.,1.],seconds=dict(total=n*n*s*t,project=t,evolve=s*t,decode=n*n*t))
    times = q5(rows)
    assert abs(times['model/mesh']['stages']['decode']['rate']-1)<1e-10
    assert abs(times['model/mesh']['stages']['evolve']['rate'])<1e-10
    assert abs(times['model/steps']['stages']['evolve']['rate']-1)<1e-10
    assert times['model/mesh']['stages']['project']['median'][0]==(C['cost_cases']+1)/2
    print('Population, order, rate and repetition checks passed')


if __name__=='__main__':
    verify()
