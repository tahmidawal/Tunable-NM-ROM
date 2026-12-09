"""Read-only scheduler accounting for this experiment, saved only in cyldec."""
import common as C
import json,subprocess,datetime
from cluster_access import enable
enable()
rows=[r for r in json.loads((C.LANE/'cluster/ledger.json').read_text()) if r['name'].startswith('cy')]
if rows:
    ids=','.join(str(r['id']) for r in rows)
    raw=subprocess.check_output(['ssh','tufts-login',f'sacct -j {ids} -X -n -P --format=JobID,JobName,State,ElapsedRaw'],text=True)
    mapping={}
    for line in raw.splitlines():
        z=line.split('|')
        if len(z)>=4 and z[0].isdigit():mapping[int(z[0])]=z
    for r in rows:
        if r['id'] in mapping:
            z=mapping[r['id']];assert z[1]=='bte_'+r['name'];r.update(state=z[2],elapsed_seconds=int(z[3]))
local=json.loads((C.HERE/'out/gpu_usage.json').read_text())
budget=json.loads((C.HERE/'BUDGET.json').read_text())
charged=sum(r.get('elapsed_seconds',0) for r in rows)+local['local_elapsed_seconds']
C.save(C.HERE/'evidence/accounting.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=rows,local=local,
        allocated_gpu_seconds=charged,ceiling_gpu_hours=budget['ceiling_gpu_hours'],budget_authority=budget['authority'],
        budget_overrun_seconds=max(0,charged-budget['ceiling_gpu_hours']*3600),
        accounting_scope='Actual Slurm allocation seconds plus the unchanged conservative local-test charge.'))
print([(r['name'],r.get('state'),r.get('elapsed_seconds')) for r in rows])
