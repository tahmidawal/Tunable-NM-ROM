"""The same inventory is checked at scheduling, scoring and acceptance."""
import json
from pathlib import Path
C = json.loads(Path(__file__).with_name('study.json').read_text())
levels = ('prod','tight','tighter')
QUAD = C["quadrature"]


def costs(task):
    if task=="scale":
        return [(kind,n,C["mesh_steps"] if kind=="model" else C["cost_fixed"]) for n in C["scale"] for kind in ("PS","model")]+[(kind,C["cost_grid"],s) for kind,steps in [("PS","cost_steps"),("model","steps")] for s in C[steps]]
    return [(kind,n,s) for kind,gr,steps in [("PS","match_grids","match_steps"),("FD","match_fd","match_fd_steps")] for n in C[gr] for s in C[steps]]+[("model",r,C["mesh_steps"]) for r in C["widths"]]

def models():
    for r in C['widths']:
        for method in C['methods']:
            for s in C['steps']:
                for lev in levels:
                    yield r,method,s,lev,C['rule']


def expected(task):
    if task.startswith("flor"):
        r = C["widths"]["abcd".index(task[-1])]
        return {f"run/{r}/{m}/{s}/{lev}/{i}" for m in C["methods"] for s,lev in anchor_levels for i in range(C["cases"])}
    if task in ("match","scale"):
        return {f"cost/{kind}/{n}/{s}/{rep}/{i}" for kind,n,s in costs(task) for rep in range(C["match_reps" if task=="match" else "reps"]) for i in range(C["cases" if task=="match" else "cost_cases"])}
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
    return out
anchor_levels = [(640,"tight"),(1280,"tight"),(1280,"tighter")]
