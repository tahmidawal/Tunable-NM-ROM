"""Collect terminal owned runs through the checksum-verifying pull wrapper."""
import collections,json,re,subprocess
from pathlib import Path

LANE=Path(__file__).resolve().parents[1]
PY='/home/tahmid/Dev/.venv/bin/python'
subprocess.run([PY,str(LANE/'cluster/hoat_accounting.py')],check=True)
accounting=json.loads((LANE/'runs/hoat-accounting.json').read_text())
terminal={'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY'}
pulled=[]
for row in accounting['jobs']:
    run=row['run']; assert re.fullmatch(r'hoat-[a-z0-9-]+',run),run
    folder=LANE/'runs'/run
    if row['state'] not in terminal and not row['state'].startswith('CANCELLED'):continue
    if (folder/'RESULTS.sha256').exists():
        subprocess.run(['sha256sum','-c','--quiet','REMOTE-RESULTS.sha256'],cwd=folder,check=True)
        continue
    subprocess.run(['bash',str(LANE/'cluster/pull.sh'),run],cwd=LANE.parents[1],check=True)
    assert (folder/'RESULTS.sha256').exists(),run
    pulled.append(run)
subprocess.run([PY,str(LANE/'report/HOAT.py')],check=True,stdout=subprocess.DEVNULL)
agg=json.loads((LANE/'report/HOAT-aggregates.json').read_text())
print(json.dumps(dict(pulled=pulled,states=dict(collections.Counter(r['state'] for r in accounting['jobs'])),
    coverage=agg['coverage'],failures=agg['failures']),indent=2))
