"""Independent pre-timing gate for V2-A3 on the two pilot cases."""
import sys
import numpy as np
from audit import Gate, diagnostics, rescore, verify
from verify_panels import fit, population, write


def check(attempt):
    out,r,job = verify(attempt)
    assert 'A100' in r['gpu'] and r['panel']=='validate'
    assert r['validation_grid']==[128,144] and r['interpolation_grid']==[80,112]
    assert r['validation_steps']==r['frames']==8 and len(r['rows'])==2
    pilots = population(2026121850,2)
    gate = Gate()
    data = []
    for i,(a,k) in enumerate(pilots):
        row = r['rows'][i]
        assert row['case']==i and row['params']==[a,k]
        with np.load(out/f'validation{i}.npz') as d:
            stats = diagnostics(d['rho'],d['mean'],d['sq'],k)
            gate.compare(stats,row['stats'])
            gate.compare(stats[0,0],a)
            for name in ['pad','fine']:
                gate.compare(rescore(d[name]),row[name])
            data.append(stats)
    cases = []
    for i,(a,k) in enumerate(pilots):
        row = r['rows'][i]
        series = data[i][1:].reshape(2,8,5)
        expected = np.array(row['stats'])[1:].reshape(2,8,5)
        gate.compare(data[1-i][1:].reshape(2,8,5)[:,:,0],expected[:,:,0],'swap')
        gate.compare(np.roll(series[:,:,0],1,axis=1),expected[:,:,0],'shift')
        gate.compare(r['rows'][1-i]['fine'],row['fine'],'swap')
        gate.compare(np.roll(row['fine'],1),row['fine'],'shift')
        rates = np.array([fit(t[:,0],a) for t in series])
        drift = abs(series[:,:,1:4]/data[i][0,1:4]-1).max(1)
        cases.append(dict(fine=max(row['fine']),pad=max(row['pad']),rates=rates,
                          drift=drift,rate_gap=abs(rates[0]-rates[1])))
    passed = all(x['fine']<.0002 and x['pad']<1e-8 and max(x['rates'])<0
                 and x['rate_gap']<.02 and x['drift'].max()<1e-4 for x in cases)
    write('validate',dict(job=job,checks=gate.finish(),cases=cases,qualified=bool(passed)))
    print(cases,gate.rows,'qualified',passed)
    assert passed


if __name__=='__main__':
    check(sys.argv[1])
