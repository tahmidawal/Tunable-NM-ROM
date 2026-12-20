"""Freeze the independently trained W3 selections before generating test cases."""
from pathlib import Path
import json
import sys
from audit import write,sha
import numpy as np


def freeze(check):
    records={}
    for d in (1,2,3):
        name=f'wMore{d}'
        doc=json.loads(Path(f'checks/{name}.json').read_text())
        z=doc['summary']
        assert min(z['table'].values())>.03 and min(z['peaks']['lin'])>.1 and z['linear']>.15
        assert z['space']<.0025 and z['temporal']<.001
        assert set(z['choice'])=={'Tensor','Sobol'}
        assert max(v['peak'] for v in z['choice'].values())<=.01
        records[d]=dict(name=name,hash=sha(Path(f'runs/{name}/output/bank.npz')),
                        choices=z['choice'],linear=z['linear'],lookup=z['table'])
    m=[z['linear'] for z in records.values()]
    assert max(m)/min(m)<=1.5
    write('wide_freeze',records,check)


if __name__=='__main__':freeze('--check' in sys.argv)
