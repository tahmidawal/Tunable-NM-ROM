"""Tiny synthetic checks of the prospective decision and fit."""
import numpy as np
from analyze import select,fit,R

def trial(y,valid=True):
    return dict(rollout={str(j):dict(median=y,valid=valid) for j in range(4)})

def sample():
    return dict(original=dict(active=trial([1,2,3,4]),full=trial([1,1,1,1])),
                refit=dict(active=trial([.5,.4,.3,.1]),full=trial([.01,.02,.03,.04])))

data=sample()
assert select(data)['winner']['bank']=='refit'
data['refit']['active']=trial([.5,.4,.3,.1],False)
assert select(data)['winner']['test']=='full' and select(data)['winner']['bank']=='original'
data['original']['full']=trial([1,2,3,4])
assert select(data)['winner']['bank']=='refit' and select(data)['winner']['test']=='full'
f=fit(np.arange(1,9)[:,None]/np.asarray(R)[None,:])
np.testing.assert_allclose([f['slope'],*f['ci']],-1,rtol=1.e-12)
print('Synthetic candidate selection, failure exclusions and paired fit passed.')

from plan import costs,C
from check_matches import check
from matches import clean,matches
from figure import chart
from xml.etree import ElementTree

# Include failures, both time windows, and ties in eligibility, without opening any evaluation data.
rng=np.random.default_rng(98)
rows={}
for kind,n,steps in costs('match'):
    for i in range(C['cases']):
        scores=(rng.random(C['outputs']+1)*.01).tolist()
        for rep in range(C['match_reps']):
            record=dict(scores=scores,valid=not(kind=='PS' and n==1024 and i==0),
                        seconds=dict(total=float(rng.uniform(.01,1)),project=.001,evolve=.005,decode=.001))
            rows[f'cost/{kind}/{n}/{steps}/{rep}/{i}']=record
panel=clean(matches(rows))
check(dict(config=C,rows=rows,meta=dict(timing_order=list(rows)),attempt='synthetic'),panel)
trial_fit=dict(f,converged=True,projection=f)
fig=dict(config=C,old=dict(GAL=f,LSPG=f,projection=f),floors=dict(GAL=[trial_fit],LSPG=[trial_fit]))
ElementTree.fromstring(chart(fig))
print('Synthetic SVG parsed')

from analyze import Cases,floor
from unittest.mock import patch
from plan import series
# Inject a relative perturbation in a single coordinate of the fine state.
# Include a failed case at only one width and verify common-case exclusion.
obj=object.__new__(Cases)
obj.n=3
obj.norm=np.ones(obj.n)
obj.rows={}
obj.states={}
for i in range(obj.n):
    for r in R:
        e=.01/r
        obj.rows[f'best/{r}/{i}']=dict(scores=[0.,e*.5],valid=True)
        for t,m,s,l in series('floor'):
            key=f'{t}/{r}/{m}/{s}/{l}/{i}'
            obj.rows[key]=dict(scores=[0.,e],valid=not(i==2 and r==R[0]))
            x=np.zeros((2,r+2))
            if s==320: x[1,0]=.009*e
            if s==1280: x[1,0]=.011*e
            obj.states[key]=x
with patch('analyze.Cases',return_value=obj):
    panel=floor(dict(task='floor'))
    assert panel['GAL']['converged'] and not panel['LSPG']['converged']
    assert all(list(row['ids'])==[0,1] for row in panel.values())
print('Width thresholds and common-case exclusion checks passed')
