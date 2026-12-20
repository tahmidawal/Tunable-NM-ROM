"""Reproduce the main and precision-specific ratios directly from the timed rows."""
from pathlib import Path
import json
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def test():
    summary=read('checks/wide_matched.json')
    raw=read('runs/wBench/output/result.json')
    bound=read('wide_config.json')['target']
    assert summary['job']==raw['job_id']
    checked=0
    for d,panels in summary['panels'].items():
        measures=raw['bydim'][str(int(d)//2)]['times']
        for panel,z in panels.items():
            service,kind=panel.split('_')
            cases=4 if kind=='single' else 5
            rng=np.random.default_rng(summary['seed'])
            indices=rng.choice(cases,(summary['B'],cases))
            ix=np.concatenate([np.arange(cases)[None],indices])
            rows={}
            for key,entry in measures.items():
                if entry['mode']!=service:continue
                name,x,v,precision=entry['spec']
                tag=(name,x,v,precision,entry['count'])
                if kind=='single' and entry['batch']!=1:continue
                if kind=='pairs' and entry['batch']!=2:continue
                if tag not in rows or entry['batch']>rows[tag][1]['batch']:rows[tag]=(key,entry)
            assert {k for k,_ in rows.values()}==set(z['points'])
            clocks={}
            for key,entry in rows.values():
                errors=np.asarray(entry['errors'])
                samples=np.array(entry['timing'])
                if kind=='single':
                    # Index each case first, then reduce the three clocks.
                    center=np.median(np.median(samples[ix],-1),-1)
                    ok=(errors[ix]<=bound).all(1)
                else:
                    center=np.median([np.median(rep[ix],-1) for rep in samples],axis=0)
                    ok=max(errors)<=bound
                clocks[key]=np.where(ok,center,np.inf)
                assert np.isclose(center[0],z['points'][key]['ms'],rtol=1e-13,atol=0)
            for bits in (None,32,64):
                arm='Grid'+(str(bits) if bits else '')
                pool={k:t for k,t in clocks.items() if k.split('_')[0] in
                      ('FFT','FFT4','Delta','Delta4','Real','Rank4','Lin') and
                      (bits is None or measures[k]['spec'][-1]==bits)}
                best=np.minimum.reduce(list(pool.values()))
                assert best[0]==clocks[z['matches'][arm]['key']][0]
                for rule in ('Tensor','Sobol'):
                    values=best/clocks[z['banks'][rule]]
                    assert np.isfinite(values).all()
                    answer=z['matches'][arm][rule]
                    np.testing.assert_allclose([values[0],*np.quantile(values[1:],[.025,.975])],
                                               [answer['ratio'],*answer['ci']],atol=1e-12,rtol=0)
                    checked+=1
    print('Raw matched ratios and interval checks passed',checked)


if __name__=='__main__':test()
