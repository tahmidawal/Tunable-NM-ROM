"""CPU-only scheduler accounting and conservative reservation check for this lane."""
import argparse,json,subprocess
from pathlib import Path
LANE=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--reserve-seconds',type=int,default=0);ap.add_argument('--no-write',action='store_true');a=ap.parse_args()
receipts={p.read_text().strip():p.parent.name for p in (LANE/'runs').glob('hoat-*/JOB_ID.txt')}
rows=[]
if receipts:
 out=subprocess.check_output(['ssh','tufts-login','sacct -X -P -n -j '+','.join(receipts)+' -o JobIDRaw,State,ElapsedRaw,AllocTRES,NodeList,TimelimitRaw,Start,End'],text=True)
 for line in out.splitlines():
  v=line.split('|'); jid,state,elapsed,tres,node,limit,start,end=v[:8]
  if jid not in receipts:continue
  resources=dict(x.split('=',1) for x in tres.split(',') if '=' in x)
  ngpu=int(resources.get('gres/gpu',resources.get('gres/gpu:a100','0')))
  live=state in ('PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED')
  seconds=int(elapsed)*ngpu
  reservation=int(limit)*60*max(ngpu,1) if live else seconds
  rows.append(dict(job_id=jid,run=receipts[jid],state=state,elapsed_seconds=int(elapsed),gpus=ngpu,
      allocated_gpu_seconds=seconds,reserved_gpu_seconds=reservation,resources=resources,node=node,start=start,end=end))
assert len(rows)==len(receipts),(receipts,rows)
rep=dict(budget_gpu_seconds=40*3600,allocated_gpu_seconds=sum(r['allocated_gpu_seconds'] for r in rows),
 reserved_gpu_seconds=sum(r['reserved_gpu_seconds'] for r in rows),jobs=rows)
if not a.no_write:
 p=LANE/'runs/hoat-accounting.json';p.write_text(json.dumps(rep,indent=2)+'\n')
print(json.dumps({k:v for k,v in rep.items() if k!='jobs'},indent=2))
assert rep['reserved_gpu_seconds']+a.reserve_seconds<=rep['budget_gpu_seconds'],'GPU budget reservation would be exceeded'
