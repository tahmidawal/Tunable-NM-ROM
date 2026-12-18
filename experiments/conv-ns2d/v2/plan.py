"""The same inventory is checked at scheduling, scoring and acceptance."""
import json
from pathlib import Path
C = json.loads(Path(__file__).with_name('study.json').read_text())
levels = ('prod','tight','tighter')
QUAD = C["quadrature"]


def costs():
    rows = []
    for n in C['meshes']:
        for kind in ['PS','coarse','model']:
            steps = C['mesh_steps'] if kind=='model' else C['cost_fixed']
            rows.append((kind,n,steps))
    for kind,steps in [('PS',C['cost_steps']),('model',C['steps'])]:
        for s in steps:
            row = (kind,C['cost_grid'],s)
            if row not in rows:
                rows.append(row)
    return rows


def models():
    for r in C['widths']:
        for method in C['methods']:
            for s in C['steps']:
                for lev in levels:
                    yield r,method,s,lev,C['rule']


def expected(task):
    if task=="train": return {"projection/0","projection/1"}
    keys = []
    if task=='classical':
        keys += ['spaceGap','timeGap','coarse']
        for name,grid in [('space',C['spectral']),('time',C['fom_time']),
                          ('fdSpace',C['fd']),('fdTime',C['fd_time'])]:
            keys += [f'{name}/{n}' for n in grid]
    else:
        assert task=='span'
        keys += [f'gap/{n}' for n in C['meshes']]
        keys += [f'run/{r}/{m}/{s}/{l}' for r,m,s,l,q in models()]
        keys += [f'mesh/{r}/{m}/{n}' for r in C['widths'] for m in C['methods'] for n in C['meshes']]
        keys += [f'quad/{r}/{q}' for r in C['widths'] for q in QUAD]
    out = {f'{key}/{i}' for key in keys for i in range(C['cases'])}
    assert len(out)==len(keys)*C['cases']
    if task=='span':
        out |= {f'cost/{kind}/{n}/{s}/{rep}/{i}' for kind,n,s in costs()
                for rep in range(C['reps']) for i in range(C['cost_cases'])}
    return out
