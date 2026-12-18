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
    raise ValueError(task)
