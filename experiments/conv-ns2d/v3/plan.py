import json
from pathlib import Path
C=json.loads(Path(__file__).with_name('study.json').read_text())
def expected(task):
    if task in ('pilot','refine'):
        return {f'{key}/{i}' for key in ['spaceGap','timeGap','tail','full']+[f'space/{n}' for n in C['spectral']] for i in range(C['pilot_cases'])}
    if task=="train": return {"projection/0","projection/1"}
    if task=="classical":
        keys=["timeGap","spaceGap","newton"]+[f"{a}/{x}" for a,L in [("space",C["spectral"]),("time",C["fom_time"][:-1]),("fdSpace",C["fd"]),("fdTime",C["fd_time"][:-1])] for x in L]
        return {f"{k}/{i}" for i in range(C["cases"]) for k in keys}
    if task=="span": return {f"{k}/{i}" for k in span_keys() for i in range(C["cases"])}
    raise ValueError(task)
levels=['prod','tight','tighter']
def span_keys():
    for r in C['widths']:
        for m in C['methods']:
            for s in C['steps']:
                for lev in levels: yield f'run/{r}/{m}/{s}/{lev}'
            for n in C['meshes']: yield f'mesh/{r}/{m}/{n}'
        for q in C['quadrature']: yield f'quad/{r}/{q}'
