"""Define paired timing candidates from independently scored bracket jobs."""
from pathlib import Path
from audit import write
import json
import sys


def generate(check):
    menu={d:{} for d in (1,2,3)}
    for f in sorted(Path('checks').glob('wScan*.json')):
        proof=json.loads(f.read_text())
        d=int(proof['job']['panel'][-1])
        for tag,services in proof['summary']['choices'].items():
            method,bits=tag.split('_')
            assert tag not in menu[d]
            m=menu[d][tag]={}
            for name in ('state','common','dense'):
                cells=services.get(name,[])
                # Keep all eligible sources at their bracketed step threshold.
                # Sort deterministically by estimated work.
                def work(cell):
                    x,v,t=cell
                    return (t*(x*v)**d,x*v,x)
                picks=sorted(cells,key=work)
                m[name]=picks
    if all(len(opts)==12 for opts in menu.values()): write('wide_shortlist',menu,check)
    elif check and Path('checks/wide_shortlist.json').exists():raise AssertionError('screen incomplete')


if __name__=='__main__':generate('--check' in sys.argv)
