"""Small deterministic cross-checks of the final report against every raw case."""
from pathlib import Path
import json
import numpy as np
from accept import load,sha
from plan import C,costs
from matches import draws

def verify_order(res):
    c=res['config']
    rng=np.random.default_rng(c['timing_seed'])
    specs=costs('match')
    rng.shuffle(specs)
    keys=[f'cost/{k}/{n}/{s}/{rep}/{i}' for k,n,s in specs
          for rep in range(c['match_reps']) for i in rng.permutation(c['cases'])]
    assert res['meta']['timing_order']==keys
    # Check all returned model calls for score reproducibility, including frame zero.
    spread=[]
    for k,n,s in specs:
        for i in range(c['cases']):
            runs=[res['rows'][f'cost/{k}/{n}/{s}/{rep}/{i}'] for rep in range(c['match_reps'])]
            if all(x['scores'] for x in runs):
                spread.append(np.ptp([x['scores'] for x in runs],axis=0).max())
    return float(max(spread))

def check_width(res,method,row):
    rlist=C['widths']
    ids=[]
    errors=[]
    for i in range(C['cases']):
        labels=[f'fixed/{r}/{method}/{s}/{lev}/{i}' for r in rlist for s,lev in
                [(row['steps']//2,'tight'),(row['steps'],'tight'),(row['steps'],'tighter')]]
        states=[res['rows'][key] for key in labels]
        if any(not x['valid'] or max(x['scores'][1:])>=1 for x in states): continue
        ids.append(i)
        errors.append([max(x['scores'][1:]) for x in states[1::3]])
    assert list(row['ids'])==ids
    y=np.asarray(errors)
    np.testing.assert_array_equal(np.median(y,axis=0),row['median'])
    np.testing.assert_array_equal(y.max(axis=0),row['worst'])
    x=np.log(rlist)
    m=np.median(y[draws(len(y))],axis=1)
    poly=np.polyfit(x,np.log(m.T),1)[0]
    np.testing.assert_allclose(np.percentile(poly,[2.5,97.5]),row['ci'],atol=1.e-13,rtol=0)
    np.testing.assert_allclose(np.polyfit(x,np.log(np.median(y,axis=0)),1)[0],row['slope'],atol=1.e-13,rtol=0)

def verify_frozen(config):
    from subprocess import check_output
    for rel in ('checks/decision.json','frozen.npz','study.json'):
        import hashlib
        p=Path(rel)
        data=check_output(['git','show',config['commit']+':experiments/ns2d-width/'+rel])
        assert hashlib.sha256(data).hexdigest()==sha(p),p
