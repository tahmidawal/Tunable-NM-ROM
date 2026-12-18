import json
from pathlib import Path
C=json.loads(Path(__file__).with_name('study.json').read_text())
def costs(task):
    if task=='scale':
        return [(k,n,C['cost_fixed'] if k=='PS' else C['mesh_steps']) for k in ('PS','model') for n in C['scale']]+[(k,C['cost_grid'],s) for k in ('PS','model') for s in C['cost_steps' if k=='PS' else 'steps'] if s!=(C['cost_fixed'] if k=='PS' else C['mesh_steps'])]
    return [(k,n,s) for k,g in [('strip','match_grids'),('PS','match_square'),('FD','match_fd')] for n in C[g] for s in C['match_steps']]+[('model',r,C['mesh_steps']) for r in C['widths']]

def series(task):
    if task in ('original','refit'):
        for test in ('active','full'):
            for m in C['methods']:
                yield test,m,80,'prod'
                yield test,m,640,'tight'
            yield test,'restart',640,'tight'
            if test=='active' and task=='original':
                for s,l in [(20,'tight'),(80,'tight'),(80,'loose'),(320,'tight'),(640,'tighter')]:
                    yield test,'GAL',s,l
    else:
        for m,s in [('GAL',640),('LSPG',2560)]:
            if task!='floor':
                if not task.startswith(m): continue
                s=int(task[len(m):])
            for steps,lev in [(s//2,'tight'),(s,'tight'),(s,'tighter')]:
                yield 'fixed',m,steps,lev

def expected(task):
    if task=='match':
        return {f'cost/{k}/{n}/{s}/{rep}/{i}' for k,n,s in costs(task)
                for rep in range(C['reps']) for i in range(C['cases'])}
    keys=set()
    for i in range(C['dev_count' if task in ('original','refit') else 'cases']):
        for r in C['widths']:
            keys.add(f'best/{r}/{i}')
            if task in ('original','refit'): keys.add(f'omit/{r}/{i}')
            for test,m,s,l in series(task):
                keys.add(f'{test}/{r}/{m}/{s}/{l}/{i}')
    return keys
