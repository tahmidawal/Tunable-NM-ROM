"""Preserve incomplete attempts separately from validated measurements."""
from pathlib import Path
import re
import subprocess
import numpy as np
from verify_panels import write, WEIGHTS
from audit import sha


def rejection(a):
    d = Path('runs')/a
    for manifest in ['MANIFEST','PULL','LOGS']:
        subprocess.run(['sha256sum','--quiet','-c',manifest+'.sha256'],cwd=d,check=True)
    job,name,state,seconds,code,path = (d/'accounting.txt').read_text().strip().split('|')
    assert name=='vl_'+a and path.endswith('/vlasov4d-large/'+a)
    assert sha(d/'weights.npz')==sha(WEIGHTS)
    err = (d/'logs'/f'{job}.err').read_text()
    out = (d/'logs'/f'{job}.out').read_text()
    assert 'out of memory' in err and 'jax_backend=gpu' in out
    partial = []
    for line in out.splitlines():
        if line.startswith('case '):
            case = int(line.split()[1])
        if 'median ms ' in line:
            key,vals,peak = re.fullmatch(r'(\S+) median ms \[(.+)\] peak (.+)',line).groups()
            partial.append(dict(case=case,key=key,ms=np.fromstring(vals,sep=' '),peak=float(peak)))
    return dict(job=job,state=state,seconds=int(seconds),commit=(d/'COMMIT.txt').read_text().strip(),
                attempt=a,partial=partial,errors=err.count('out of memory'),gpu=out.splitlines()[1].split(',')[0],
                backend='gpu',precision='highest',dtype='float64')


if __name__=='__main__':
    write('rejected',[rejection('v2m')])
