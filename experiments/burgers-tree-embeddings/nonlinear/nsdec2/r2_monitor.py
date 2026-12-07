"""Read-only progress for this session's final allocation; no data discovery."""
import argparse,json,shlex,subprocess
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--name',default='ns2r2final2');args=ap.parse_args()
assert args.name.startswith('ns2r2') and args.name.isalnum()
lane=Path(__file__).resolve().parents[2]
record=next(r for r in json.loads((lane/'cluster/ledger.json').read_text()) if r['name']==args.name)
job=record['id'];remote=record['remote']
assert remote.startswith('/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-') and remote.endswith('/'+args.name)
program='''import json
from pathlib import Path
p=Path(REMOTE)
rows=[];stages=[]
for f in sorted((p/'output').glob('comparison*.json'),key=lambda f:f.stat().st_mtime):
 try:d=json.loads(f.read_text())
 except (FileNotFoundError,json.JSONDecodeError):continue
 rows.extend(d['rows']);stages.append((f.name,d['status'],len(d['rows'])))
log=p/'logs/JOB.out'
text=log.read_text() if log.exists() else ''
last=next((line[:1000] for line in reversed(text.splitlines()) if line.startswith('final_stage')),None)
print(json.dumps(dict(rows=len(rows),ok=sum(r['status']=='ok' for r in rows),failed=sum(r['status']!='ok' for r in rows),stages=stages,last_stage=last,gpu_preflight='jax_backend=gpu' in text,last_row=None if not rows else {k:rows[-1].get(k) for k in ('case','backend','method','setting','status','warm_seconds_median','worst_evolved')})))
'''.replace('REMOTE',repr(remote)).replace('JOB',str(job))
cmd='/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python -c '+shlex.quote(program)
probe=subprocess.run(['ssh','tufts-login',f'squeue -j {job} -h -o "%i %T %M %R"'],text=True,capture_output=True)
assert probe.returncode==0 or 'Invalid job id specified' in probe.stderr,probe.stderr
queue=probe.stdout.strip()
progress=json.loads(subprocess.check_output(['ssh','tufts-login',cmd],text=True));progress.update(queue=queue,name=args.name)
if not queue:
 progress['accounting']=subprocess.check_output(['ssh','tufts-login',f'sacct -j {job} -X -n -P --format=JobID,State,ElapsedRaw,ExitCode'],text=True).strip()
print(json.dumps(progress))
