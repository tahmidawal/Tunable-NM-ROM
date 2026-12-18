"""Verify the published baselines against archived rows and the regenerated audit data."""
from pathlib import Path
import numpy as np
from accept import load,sha
from matches import draws
from plan import C

def compare(old,prior,proofs,new,oldrun):
    previous=prior['inventory']
    def same(current,past):
        return proofs[current]['gate']['hashes']['fields.npz']==previous[past]['gate']['hashes']['fields.npz']
    assert same('floor','span') and same('floor','floor') and same('match','match2')
    assert all(v['gate']['hashes']['fields.npz']==proofs['original']['gate']['hashes']['fields.npz']
               for k,v in proofs.items() if k in ('original','refit'))
    oldrows=oldrun['rows']
    classical=[k for k in oldrows if 'width' not in oldrows[k]]
    assert all(new['rows'][k]['scores']==oldrows[k]['scores'] for k in classical)
    for method,past,steps,panel in [('GAL','span',640,prior['q4']['GAL']),
                                    ('LSPG','floor',2560,prior['extension']['refined'])]:
        folder=old/('runs/w'+past+'/archive/output')
        for f in ('W.npz','result.json'):
            assert sha(folder/f)==previous[past]['gate']['hashes'][f]
        res=load(folder/'result.json')
        assert res['parameters']==new['parameters']
        values=np.array([[max(res['rows'][f'run/{r}/{method}/{steps}/tight/{i}']['scores'][1:])
                         for r in C['widths']] for i in range(C['cases'])])
        np.testing.assert_array_equal(np.median(values,axis=0),panel['median'])
        boot=np.median(values[draws(len(values))],axis=1)
        y=np.vstack((np.median(values,axis=0),boot))
        slopes=np.polyfit(np.log(C['widths']),np.log(y.T),1)[0]
        np.testing.assert_allclose([slopes[0],*np.percentile(slopes[1:],[2.5,97.5])],
                                   [panel['rate'],*panel['ci']],rtol=0,atol=1.e-13)
    return dict(same_fields=True,classical_calls=len(classical),width_fits=True)
