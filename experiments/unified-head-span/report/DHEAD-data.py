"""CPU-only integrity check of the complete regenerated training cohort."""
import json
import numpy as np
from DHEAD import ROOT, digest, cohort_seed

files=[]; parameters=[]; banks=[]
for part in range(4):
    run=ROOT/'runs'/f'dh10-data-{part}'
    summary=json.loads((run/'output/summary.json').read_text())
    path=run/'output/coeff_64.npz'; z=np.load(path)
    assert summary['complete'] and int(z['start'])==128*part
    assert z['a'].shape==(128,21,128)
    assert digest(path)==summary['coefficient_sha256']
    for key in ('a','outside','energy','params'):
        assert z[key].dtype==np.float64 and np.isfinite(z[key]).all(), key
    assert np.all(z['energy']>0)
    files.append(dict(run=run.name,sha256=digest(path),bytes=path.stat().st_size,
                      start=int(z['start']),count=len(z['a']),shape=list(z['a'].shape),
                      dtypes={key:str(z[key].dtype) for key in ('a','outside','energy','params')},
                      seed=cohort_seed(summary),source_commit=summary['source_commit'],job_id=summary['job_id']))
    parameters.append(z['params']); banks.append(summary['bank_hashes_verified'])
pars=np.concatenate(parameters); n=len(pars)
assert n==512 and len(np.unique(pars,axis=0))==n
assert len({f['seed'] for f in files})==1 and all(b==banks[0] for b in banks)
val=np.arange(n)%8==7
manifest=dict(complete=True,cases=n,frames=21,rank=128,seed=files[0]['seed'],
              training_cases=int((~val).sum()),validation_cases=int(val.sum()),
              training_states=int((~val).sum()*21),validation_states=int(val.sum()*21),
              bank_hashes=banks[0],files=files)
(ROOT/'DHEAD-DATA-MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','bank_hashes')}))
