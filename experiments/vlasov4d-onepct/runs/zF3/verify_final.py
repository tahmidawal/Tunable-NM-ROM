"""Verify final-only R3 results and derive independent step-count freeze."""
import numpy as np
from pathlib import Path
import json
from audit import sha,write
from verify_wide import norm
import sys


def dev(out,r,gate):
    freeze=json.loads(Path('checks/three_freeze.json').read_text())
    assert sha(out.parent/'freeze.json')==sha('checks/three_freeze.json')
    result={}
    for d,z in r['bydim'].items():
        base=Path('runs')/freeze[d]['tag']/'output'
        assert sha(out.parent/f'learned{d}.npz')==freeze[d]['sha']
        fit=json.loads((base/'result.json').read_text())
        gate.compare(fit['params'],z['params'])
        extras=[]
        for model,row in fit['trials'].items():
            if not model.startswith('Global') or not model.endswith('_64') or row['steps']:continue
            e=np.array(row['attempts']['16']['errors'])
            if len(e)==24 and e[:,3].max()<=.01:extras.append(model[:-3])
        n,R=r['width'][d]
        key=f'Global_{n}_{R}'
        assert extras==[key]
        views=[]
        for i in range(len(z['params'])):
            view=np.load(out/f'd{d}ref{i}.npz')['view']
            gate.compare(view,np.load(base/f'c{i}.npz')['view'])
            gate.compare(view,np.roll(view,1,axis=0),'shift')
            views.append(view)
        gate.compare(views,np.roll(views,1,axis=0),'swap')
        a={}
        for bits in (32,64):
            label=f'{key}_{bits}'
            row=z['tuning'][label+'_state']
            passing=[]
            for num,errors in row['attempts'].items():
                if not errors:continue
                v=np.load(out/f'{label}_state_{num}.npz')['blocks']
                scores=np.stack([norm(k.reshape(1,2,16)) for k in v])
                gate.compare(scores,errors)
                if num=='64' and bits==64:
                    gate.compare(scores[:,0],np.array(fit['trials'][label]['attempts']['16']['errors'])[:,3])
                if len(scores)==24 and scores.max()<=.01:passing.append(int(num))
            assert min(passing)==row['steps'] and str(min(passing)-1) in row['attempts']
            a[label]=dict(state=row['steps'])
        result[d]=a
    return result


if __name__=='__main__':
    write('final_freeze',json.loads(Path('checks/xLastDev.json').read_text())['summary'],'--check' in sys.argv)
