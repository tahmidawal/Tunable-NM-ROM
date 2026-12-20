"""Freeze representations and step counts prior to rerunning W5 test cases."""
from pathlib import Path
import sys,json
from audit import write,sha


def select():
    return ['xFit1','xPlus2','xLong3' if Path('checks/xLong3.json').exists() else 'xChunk3']


def freeze(check):
    result={}
    for d,tag in enumerate(select(),1):
        z=json.loads(Path(f'checks/{tag}.json').read_text())['summary']
        if 'Factor' not in z['choices']:raise ValueError('factor rollout never passed')
        sets=['Product',z['choices']['Factor']]+[v for k,v in z['choices'].items() if k.startswith('Global')]
        settings={}
        for method in sets:
            for bits in (32,64):
                k=method+'_'+str(bits)
                m={mode:z['tuned'][k+'_'+mode] for mode in ('state','common','dense')}
                if bits==64:assert all(m.values())
                settings[k]=m
        result[d]=dict(tag=tag,settings=settings,sha=sha(f'runs/{tag}/output/learned.npz'))
    write('three_freeze',result,check)


if __name__=='__main__':freeze('--check' in sys.argv)

