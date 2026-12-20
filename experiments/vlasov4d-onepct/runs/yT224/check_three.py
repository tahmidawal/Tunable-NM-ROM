"""Rebuild ratios with raw job rows, separate selection and resampling code."""
import json
from pathlib import Path
import numpy as np


def check(last=False):
    doc=json.loads(Path('checks/final_matched.json' if last else 'checks/three_matched.json').read_text())
    raw=json.loads(Path('runs/xLastTime/output/result.json' if last else 'runs/xTime/output/result.json').read_text())
    assert doc['job']==raw['job_id']
    total=0
    for p,panels in doc['panels'].items():
        allrows=raw['bydim'][p]['times']
        for batch,services in panels.items():
            for mode,methods in services.items():
                keys=[k for k,v in allrows.items() if str(v['batch'])==batch and v['mode']==mode]
                records=[allrows[k] for k in keys]
                clocks=np.array([r['timing'] for r in records])
                errors=np.array([r['errors'] for r in records])
                rng=np.random.default_rng(doc['seed'])
                n=4 if batch=='1' else 5
                draw=np.concatenate([np.arange(n)[None],rng.choice(n,(doc['B'],n))],0)
                if batch=='1':
                    vals=np.median(np.median(clocks,axis=2)[:,draw],axis=-1)
                    allow=np.max(errors[:,draw],axis=-1)<=.01
                else:
                    vals=np.median(np.median(clocks[:,:,draw],axis=-1),axis=1)
                    allow=errors.max(1)[:,None]<=.01
                vals=np.where(allow,vals,np.inf)
                tags=np.array([r['spec'][0] for r in records])
                plain=np.isin(tags,['FFT','FFT4','Real','Rank4','Delta','Delta4','Lin'])
                grid=np.minimum.reduce(vals[plain],0)
                assert grid[0]==methods['Grid']['ms']
                for name in ('Product','Factor','Global','Grid32','Grid64'):
                    if name not in methods:continue
                    mask=(plain & np.array([r['spec'][3]==int(name[-2:]) for r in records])) if name.startswith('Grid') else tags==name
                    t=np.minimum.reduce(vals[mask],0)
                    entry=methods[name]
                    assert bool(np.isfinite(t[0]))==entry['ok']
                    if entry['ok']:
                        assert t[0]==entry['ms']
                        result=grid/t
                        v=entry['ratio']
                        np.testing.assert_allclose([result[0],*np.quantile(result[1:],[.025,.975])],[v['ratio'],*v['ci']],rtol=0,atol=1.e-12)
                        total+=1
    print('Independent matched ratio and interval checks',total)


if __name__=='__main__':
    check()
    if Path('checks/final_matched.json').exists():check(True)
