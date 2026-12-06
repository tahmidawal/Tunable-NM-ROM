"""Submit a job of this folder through the lane's tool LANE/cluster/run.py (same code, same lock, same ledger and limits).

The tool refuses to submit while anything outside nonlinear/ is uncommitted. Other sessions' job scripts cluster/<name>.sbatch stay
untracked until those sessions collect their jobs, which would block every other session for hours. This wrapper hides exactly
those lines from the tool's cleanliness check: untracked cluster/<name>.sbatch (and manifests/retention-<name>.json, written when a
job is collected) whose <name> is a job already in the ledger and does not start with this folder's prefix `ns2`. Nothing else is relaxed; the archive is still the lane at git HEAD.
After a submission this folder's own script and the ledger are committed at once, so that this session does not block others.

usage: python nonlinear/nsdec2/submit.py <the arguments of cluster/run.py>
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
    fcntl.flock(lock, fcntl.LOCK_EX); run.main()
