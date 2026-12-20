"""Aggregate the common menus and independently replay raw bank samples."""
import sys
from pathlib import Path
import json
import numpy as np
from matched import panel,SEED,B,TARGET
from audit import Gate,write
from verify_revision import check_raw


def read(file):
    return json.loads(Path(file).read_text())


def raw(tag):
    r=read(f'runs/{tag}/output/result.json')
    kind=r['family']
    root=Path(f'runs/{tag}')
    weights=dict(np.load(root/'weights.npz'))
    gate=Gate()
    values={}
    for n in r['mesh']:
        name=next(k for k in r['rows'][0][str(n)] if k.startswith('Bank_'))
        data=[]
        for i in range(4):
            with np.load(root/f'output/c{i}n{n}.npz') as z:
                data.append(dict(truth=z['truth'],raw=z[name+'_raw'],C=z[name+'_C']))
        values[n]=[]
        for i,d in enumerate(data):
            cell=r['rows'][i][str(n)][name]
            check_raw(d,data[(i+1)%4],d,name,kind,n,weights,cell,gate)
            values[n].append(max(cell['sample_score']))
    return dict(scores=values,gate=gate.finish())


def generate(check):
    result=dict(target=TARGET,B=B,seed=SEED,panels={},focus={},raw={})
    for f in sorted(Path('checks').glob('[ru][NLT][0-9]*.json')):
        content=read(f)
        job=content['job']
        kind=job['panel'][-2]
        tag=job['attempt']
        result['raw'][tag]=raw(tag)
        for n,items in content['summary'].items():
            group=result['focus'] if tag.startswith('uN') else result['panels'].setdefault(kind,{})
            assert n not in group
            p=panel(items,int(n))
            p.update(tag=tag,gpu=job['gpu'],job=job['job'])
            if kind=='N': p['strict']=panel(items,int(n),True)['matches']
            if tag.startswith('uN'):
                failed=read(f'runs/{tag}/output/result.json')['screen'][n]
                p['failed']={name:max(z[0] for z in q['error']) for name,q in failed.items()}
            group[n]=p
    if result['panels'] or result['focus']: write('revised',result,check)


if __name__=='__main__': generate('--check' in sys.argv)
