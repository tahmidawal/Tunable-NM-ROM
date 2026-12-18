"""Adapted from conv-complexity/cluster/stage.py. Materialize a clean Git snapshot."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
LANE = "experiments/conv-ns3d/v2"
COST = "experiments/unified-head-span/cost"
NS = "/cluster/tufts/paralab/tawal01/conv-ns3d"


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def main():
    a = sys.argv[1]
    assert re.fullmatch("(pair64|pair96|pair128|dev|replay|fine|verify)_[0-9]+", a)
    kind = a.split("_")[0]
    commit = git("rev-parse","HEAD").decode().strip()
    lane = ROOT / LANE
    cfg = dict(hours=json.loads((lane/"plan.json").read_text())["hours"].get(kind,6),mem="240G",gpu="h200")
    base="experiments/unified-head-span/hard"
    paths = [f"{LANE}/{p}" for p in ("plan.json","MODELS.sha256","engine.py","study.py","selfconv.py","cluster/stage.py")]
    paths += ["experiments/conv-ns3d/DESIGN-v2.md",f"{COST}/ns_query.py"]
    if kind=="replay": paths.append(f"{LANE}/archive.json")
    if kind in ("dev","fine","verify"): paths.append(f"{LANE}/development.py")
    if kind in ("fine","verify"): paths += [f"{LANE}/refine.py",f"{LANE}/repair.py"]
    paths += git("ls-files",f"{base}/*.py",f"{base}/ns3d-hard/frozen_rank/frozen_*.json").decode().splitlines()
    proof = []
    for p in paths:
        b = git("show",f"{commit}:{p}")
        assert (ROOT/p).read_bytes() == b, p
        proof.append(dict(path=p,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
    root = lane/"runs"/a
    root.mkdir(parents=True,exist_ok=False)
    out = root/"stage"
    (out/"logs").mkdir(parents=True)
    for p in paths:
        dest = out/p
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(git("show",f"{commit}:{p}"))
    remote = f"{NS}/{a}"
    (out/"PROVENANCE.json").write_text(json.dumps(dict(commit=commit,attempt=a,files=proof),indent=1)+"\n")
    (out/"run.sbatch").write_text(f"""#!/bin/bash
#SBATCH --job-name=n3_{a}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:{cfg['gpu']}:1
#SBATCH --cpus-per-task=8
#SBATCH --mem={cfg['mem']}
#SBATCH --time={cfg['hours']:02d}:00:00
#SBATCH --output={remote}/logs/%j.out
#SBATCH --error={remote}/logs/%j.err
set -euo pipefail
cd {remote}
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 XLA_PYTHON_CLIENT_MEM_FRACTION=.87
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp cache
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT={commit}
echo "host=$(hostname) source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID"
df -h . | tail -1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={{b}}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u {LANE}/study.py {a}
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
""")
    manifest = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}"
                for p in sorted(out.rglob("*")) if p.is_file()]
    (out/"MANIFEST.sha256").write_text("\n".join(manifest)+"\n")
    print(commit, a, len(paths), remote)


if __name__ == "__main__":
    main()
