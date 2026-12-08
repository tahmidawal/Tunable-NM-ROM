"""Delete exactly one owned terminal remote job after retained checksum verification."""
import argparse,json,subprocess,shlex,hashlib
from pathlib import Path
from cluster_access import enable
enable()
H=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser();ap.add_argument('name');a=ap.parse_args()
assert a.name.startswith('cy') and a.name.isalnum()
p=H/'manifests'/f'retention-{a.name}.json';r=json.loads(p.read_text())
ledger=json.loads((H/'cluster/ledger.json').read_text());job=next(x for x in ledger if x['name']==a.name)
assert r['job']==job['id'] and r['remote']==job['remote'] and r['local_and_remote_verified']
assert Path(r['local']).resolve()==(H/'nonlinear/cyldec/out/cluster'/a.name).resolve()
for x in r['files']:
    fp=Path(r['local'])/x['file'];assert fp.is_file() and hashlib.sha256(fp.read_bytes()).hexdigest()==x['sha256'],str(fp)
remote=r['remote'];assert remote.startswith('/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-') and remote.endswith('/'+a.name)
state=subprocess.check_output(['ssh','tufts-login',f"sacct -j {job['id']} -X -n -P --format=State"],text=True).strip().split()[0]
assert state in {'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'},state
if not r.get('remote_removed'):
    q=shlex.quote(remote);checksum=shlex.quote(r['checksum_file'])
    subprocess.run(['ssh','tufts-login',f'cd {q} && sha256sum -c {checksum} --quiet'],check=True)
    subprocess.run(['ssh','tufts-login',f'rm -rf -- {q} && test ! -e {q}'],check=True)
    r['remote_removed']=True;p.write_text(json.dumps(r,indent=2)+'\n')
print(a.name,'retained locally, remote removed')
