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
# systemd scopes provide the full elapsed duration of every owned local jaxrun,
# including failed smoke tests, host startup and compilation. No other session's
# scope is included: its start message must name this exact owned script path.
base=['journalctl','--user','--since','2026-12-05','--no-pager','-o','json']
starts=[json.loads(x) for x in subprocess.check_output(base+['--grep','nsdec2'],text=True).splitlines()]
starts=[x for x in starts if 'Started ' in x.get('MESSAGE','') and ('/python nonlinear/nsdec2/' in x['MESSAGE'] or ('/python -c' in x['MESSAGE'] and 'nonlinear/nsdec2' in x['MESSAGE']))]
units=[x['USER_UNIT'] for x in starts]
events=[json.loads(x) for x in subprocess.check_output(base+['USER_UNIT='+x for x in units],text=True).splitlines()] if units else []
local=[]
for x in starts:
    terminal=[y for y in events if y.get('USER_UNIT')==x['USER_UNIT'] and ('Consumed' in y.get('MESSAGE','') or 'Deactivated' in y.get('MESSAGE',''))]
    assert terminal,('owned local GPU scope has not finished',x['USER_UNIT'])
    begin=int(x['__REALTIME_TIMESTAMP']);end=max(int(y['__REALTIME_TIMESTAMP']) for y in terminal)
    local.append(dict(scope=x['USER_UNIT'],command=x['MESSAGE'],start_realtime_us=begin,end_realtime_us=end,elapsed_seconds=(end-begin)/1e6))
local_seconds=sum(x['elapsed_seconds'] for x in local)
result=dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_command=cmd,
            jobs=rows,total_elapsed_seconds=sum(r['elapsed_seconds'] for r in rows),
            gpu_hours=sum(r['elapsed_seconds'] for r in rows)/3600,
            local_scopes=local,local_elapsed_seconds=local_seconds,local_gpu_hours=local_seconds/3600,
            total_gpu_hours=(sum(r['elapsed_seconds'] for r in rows)+local_seconds)/3600,
            budget_gpu_hours=70,round2_budget=json.loads((C.HERE/'out/round2_budget.json').read_text()),scope='all ns2 jobs, one allocated GPU each, including training, failed runs and compilation')
result['round2_gpu_hours']=result['total_gpu_hours']-result['round2_budget']['initial_gpu_hours']
assert result['round2_gpu_hours']<=30
C.save(C.HERE/'out/gpu_usage.json',result)
print(json.dumps({k:result[k] for k in ('observed_utc','gpu_hours','local_gpu_hours','total_gpu_hours','round2_gpu_hours','round2_budget')},indent=2))
