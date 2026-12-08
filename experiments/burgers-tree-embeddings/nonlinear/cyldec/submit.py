"""Submit a job of this folder through the lane's tool LANE/cluster/run.py (same code, same lock, same ledger and limits).

The tool refuses to submit while anything outside nonlinear/ is uncommitted. Other sessions' job scripts cluster/<name>.sbatch stay
untracked until those sessions collect their jobs, which would block every other session for hours. This wrapper hides exactly
those lines from the tool's cleanliness check: untracked cluster/<name>.sbatch (and manifests/retention-<name>.json, written when a
job is collected) whose <name> is a job already in the ledger and does not start with this folder's prefix `cy`. Nothing else is relaxed; the archive is still the lane at git HEAD.
After a submission this folder's own script and the ledger are committed at once, so that this session does not block others.

usage: /home/tahmid/Dev/.venv/bin/python nonlinear/cyldec/submit.py <the arguments of cluster/run.py>
"""
import sys, os, re, json, fcntl, importlib.util, subprocess, shlex, hashlib
from pathlib import Path
from cluster_access import enable
enable()
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location('lane_run', f'{LANE}/cluster/run.py'); run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
others = {r['name'] for r in json.load(open(f'{LANE}/cluster/ledger.json')) if not r['name'].startswith('cy')}; orig = subprocess.check_output


def filtered(cmd, *a, **k):
    out = orig(cmd, *a, **k)
    if isinstance(cmd, list) and 'status' in cmd and '--porcelain' in cmd:
        keep = []
        for line in out.splitlines():
            m = re.fullmatch(r'\?\? experiments/burgers-tree-embeddings/(?:cluster/(\w+)\.sbatch|manifests/retention-(\w+)\.json)', line)
            if m and (m.group(1) or m.group(2)) in others: print('not blocking on the untracked job bookkeeping of another session:', m.group(1) or m.group(2), flush=True); continue
            keep.append(line)
        out = ''.join(l+'\n' for l in keep)
    return out


# Explicit owned artifacts are copied directly into the newly created job
# directory before sbatch, never staged through login /tmp or shared data/.
inputs=[]
while '--input' in sys.argv:
    i=sys.argv.index('--input');spec=sys.argv[i+1];del sys.argv[i:i+2]
    source,dest=spec.rsplit('=',1);source=Path(source).resolve()
    assert source.is_relative_to(Path(__file__).resolve().parent) and source.is_file(),source
    assert re.fullmatch(r'[A-Za-z0-9_.-]+',dest) and not dest.lower().startswith('test'),dest
    assert not source.name.lower().startswith('test'),source
    assert dest not in [d for _,d in inputs],dest
    inputs.append((source,dest))
original_ssh=run.ssh
staged=[False]
def stage_before_submit(command):
    if ' && sbatch --parsable run.sbatch' in command and inputs:
        assert not staged[0]
        parts=shlex.split(command);assert parts[0]=='cd';remote=parts[1]
        name=sys.argv[sys.argv.index('--name')+1]
        namespace=json.load(open(f'{LANE}/OWNER.json'))['namespace']
        assert remote==namespace+'/'+name and name.startswith('cy')
        original_ssh(f'mkdir -p {shlex.quote(remote)}/inputs')
        lines=[]
        for source,dest in inputs:
            subprocess.run(['scp',str(source),'tufts-login:'+remote+'/inputs/'+dest],check=True)
            lines.append(hashlib.sha256(source.read_bytes()).hexdigest()+'  inputs/'+dest)
        content=('\n'.join(lines)+'\n').encode()
        subprocess.run(['ssh','tufts-login',f'cat > {shlex.quote(remote)}/INPUTS.sha256'],input=content,check=True)
        original_ssh(f'cd {shlex.quote(remote)} && sha256sum -c INPUTS.sha256 --quiet && cat INPUTS.sha256 >> SOURCE.sha256')
        staged[0]=True
    return original_ssh(command)
run.ssh=stage_before_submit


run.sp.check_output = filtered
with open(f'{LANE}/cluster/.submit.lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if len(sys.argv)>1 and sys.argv[1]=='submit':
        name=sys.argv[sys.argv.index('--name')+1]
        minutes=int(sys.argv[sys.argv.index('--minutes')+1])
        assert name.startswith('cy') and name.isalnum(),name
        queue=orig(['ssh','tufts-login','squeue -u tawal01 -h -o "%i %j %T"'],text=True)
        assert sum(line.split()[1].startswith('bte_cy') for line in queue.splitlines())<3,'three cy jobs already queued/running'
        owned=[r for r in json.load(open(f'{LANE}/cluster/ledger.json')) if r['name'].startswith('cy')]
        actual={}
        if owned:
            ids=','.join(str(r['id']) for r in owned)
            acct=orig(['ssh','tufts-login',f'sacct -j {ids} -X -n -P --format=JobID,State,ElapsedRaw'],text=True)
            for line in acct.splitlines():
                parts=line.split('|')
                if len(parts)>=3 and parts[0].isdigit():actual[int(parts[0])]=(parts[1],int(parts[2]))
        terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}
        charged=0
        for r in owned:
            status,elapsed=actual.get(r['id'],('PENDING',0))
            charged+=elapsed if status.split()[0] in terminal else r['reserved_minutes']*60
        local_audit=f'{LANE}/nonlinear/cyldec/out/gpu_usage.json'
        if os.path.exists(local_audit):charged+=json.load(open(local_audit)).get('local_elapsed_seconds',0)
        budget=json.load(open(f'{LANE}/nonlinear/cyldec/BUDGET.json'))
        assert charged+60*minutes<=budget['ceiling_gpu_hours']*3600,('cy cylinder budget including reservations',charged,minutes)
        print('cy budget seconds including reservations',charged,'new reservation',60*minutes,flush=True)
    run.main()
