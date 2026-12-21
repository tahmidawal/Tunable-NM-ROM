"""Second reduction of all reported E1 ratios directly from archived clock matrices."""
import json
from pathlib import Path
import numpy as np

def read(f):
    return json.loads(Path(f).read_text())

def check(doc):
    count=0
    for cell,report in doc['cells'].items():
        tag='zT'+cell
        f=read(f'runs/{tag}/output/result.json')
        m=len(f['params'])
        generator=np.random.default_rng(doc['seed'])
        groups=generator.integers(m,size=(doc['B'],m))
        selected={}
        for b in sorted(set(t['batch'] for t in f['times'].values())):
            obs=next(t for t in f['times'].values() if t['batch']==b)
            rep,size=np.shape(obs['timing'])
            t=generator.integers(rep,size=(doc['B'],rep,size))
            selected[b]=t*size+groups[:,None,:size]//b
        direct={}
        for key,item in f['times'].items():
            if item['misses']:continue
            x=np.array(item['timing'])
            b=item['batch']
            mid=len(x)//2
            times=x.ravel()[selected[b]]
            med=np.sort(times,axis=1)[:,mid,:]
            direct[key]=np.r_[np.percentile(np.sort(x,axis=0)[mid],50),np.percentile(med,50,axis=1)]
        for level,services in report.items():
          ceiling=doc['levels'][level]
          for mode,results in services.items():
            for batch,panel in results.items():
                if 'Grid' not in panel:continue
                def best(name):
                    names=['FFT','FFT4','Delta','Delta4','Real'] if name=='Grid' else [name]
                    choices=[q for k,q in direct.items() if k.split('_')[0] in names
                             and f['freeze']['dev'][k.rsplit('_',2)[0]]<=.8*ceiling and f['times'][k]['peak']<=ceiling
                             and k.split('_')[-2]==mode and (batch=='0' or k.endswith('_'+batch))]
                    return np.minimum.reduce(choices)
                grid=best('Grid')
                for name,q in panel.items():
                    if name=='Grid':
                        np.testing.assert_allclose(grid[0],q['ms'],rtol=1e-12)
                        continue
                    summary=best(name)
                    scores=grid/summary
                    np.testing.assert_allclose(summary[0],q['ms'],rtol=1e-12)
                    np.testing.assert_allclose(scores[0],q['ratio'],rtol=1e-12)
                    np.testing.assert_allclose(np.percentile(scores[1:],(2.5,97.5)),q['ci'],rtol=1e-12)
                    count+=int(name!='Grid')
    print('Verified E1 clock ratios and intervals',count)

if __name__=='__main__':check(read('checks/empirical_stats.json'))
