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
