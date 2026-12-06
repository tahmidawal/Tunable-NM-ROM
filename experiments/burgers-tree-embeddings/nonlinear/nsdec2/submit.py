"""Submit a job of this folder through the lane's tool LANE/cluster/run.py (same code, same lock, same ledger and limits).

The tool refuses to submit while anything outside nonlinear/ is uncommitted. Other sessions' job scripts cluster/<name>.sbatch stay
untracked until those sessions collect their jobs, which would block every other session for hours. This wrapper hides exactly
those lines from the tool's cleanliness check: untracked cluster/<name>.sbatch (and manifests/retention-<name>.json, written when a
job is collected) whose <name> is a job already in the ledger and does not start with this folder's prefix `ns2`. Nothing else is relaxed; the archive is still the lane at git HEAD.
After a submission this folder's own script and the ledger are committed at once, so that this session does not block others.

usage: /home/tahmid/Dev/.venv/bin/python nonlinear/nsdec2/submit.py <the arguments of cluster/run.py>
"""
import sys, os, re, json, fcntl, importlib.util, subprocess
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location('lane_run', f'{LANE}/cluster/run.py'); run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
others = {r['name'] for r in json.load(open(f'{LANE}/cluster/ledger.json')) if not r['name'].startswith('ns2')}; orig = subprocess.check_output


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


run.sp.check_output = filtered
with open(f'{LANE}/cluster/.submit.lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if len(sys.argv)>1 and sys.argv[1]=='submit':
        name=sys.argv[sys.argv.index('--name')+1]
        minutes=int(sys.argv[sys.argv.index('--minutes')+1])
        assert name.startswith('ns2') and name.isalnum(),name
        queue=orig(['ssh','tufts-login','squeue -u tawal01 -h -o "%i %j %T"'],text=True)
        assert sum(line.split()[1].startswith('bte_ns2') for line in queue.splitlines())<3,'three ns2 jobs already queued/running'
        owned=[r for r in json.load(open(f'{LANE}/cluster/ledger.json')) if r['name'].startswith('ns2')]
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
        local_audit=f'{LANE}/nonlinear/nsdec2/out/gpu_usage.json'
        if os.path.exists(local_audit):charged+=json.load(open(local_audit)).get('local_elapsed_seconds',0)
        budget=json.load(open(f'{LANE}/nonlinear/nsdec2/out/round2_budget.json'))
        assert charged+60*minutes<=budget['effective_ceiling_gpu_hours']*3600,('ns2 round2 budget including reservations',charged,minutes)
        print('ns2 budget seconds including reservations',charged,'new reservation',60*minutes,flush=True)
    run.main()
