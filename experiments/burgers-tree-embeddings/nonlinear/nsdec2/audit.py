"""Record Slurm elapsed allocation time for every owned ns2 job."""
import datetime
import json
import subprocess
import common as C

owned=[r for r in json.loads((C.LANE/'cluster/ledger.json').read_text()) if r['name'].startswith('ns2')]
ids=','.join(str(r['id']) for r in owned)
cmd=f'sacct -j {ids} -X -n -P --format=JobID,State,ElapsedRaw,Start,End,AllocTRES'
raw=subprocess.check_output(['ssh','tufts-login',cmd],text=True)
records={}
for line in raw.splitlines():
    v=line.split('|')
    if len(v)>=6 and v[0].isdigit():
        records[int(v[0])]=dict(state=v[1],elapsed_seconds=int(v[2]),start=v[3],end=v[4],allocated_resources=v[5])
rows=[]
for r in owned:
    assert r['id'] in records,r
    rows.append(dict(name=r['name'],job=r['id'],reserved_minutes=r['reserved_minutes'],**records[r['id']]))
result=dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_command=cmd,
            jobs=rows,total_elapsed_seconds=sum(r['elapsed_seconds'] for r in rows),
            gpu_hours=sum(r['elapsed_seconds'] for r in rows)/3600,
            budget_gpu_hours=40,scope='all ns2 jobs, one allocated GPU each, including training, failed runs and compilation')
C.save(C.HERE/'out/gpu_usage.json',result)
print(json.dumps(result,indent=2))
