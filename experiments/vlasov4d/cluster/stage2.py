"""Stage committed blobs in an isolated attempt. Adapted from conv-complexity."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LANE = 'experiments/vlasov4d'
NS = '/cluster/tufts/paralab/tawal01/vlasov4d'


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def main():
    attempt, panel, gpu, hours = sys.argv[1:]
    assert attempt.isalnum() and panel in [p+f for p in ['ref','learn','match','scale','extra','challenge'] for f in 'LT']
    assert gpu in ('a100', 'h100', 'h200','a100big') and 1 <= int(hours) <= 12
    out = ROOT / LANE / 'stage' / attempt
    remote = f'{NS}/{attempt}'
    commit = git('rev-parse', 'HEAD').decode().strip()
    files = ['vp.py','bank.py','physics.py','driver.py','DESIGN.md','DESIGN-v2.md']
    if not panel.startswith('ref'):
        files += ['neural.py','measure.py']
    assert not (ROOT / LANE / 'runs' / attempt).exists()
    out.mkdir(parents=True, exist_ok=False)
    for name in files:
        blob = git('show', f'{commit}:{LANE}/{name}')
        assert blob == (ROOT / LANE / name).read_bytes()
        (out / name).write_bytes(blob)
    if panel.startswith(('match','scale','extra','challenge')):
        job = 'n2lb' if panel in ('extraL','challengeL') else 'n2'+panel[-1].lower()
        source = f'{LANE}/runs/{job}/output/weights.npz'
        checkpoint = git('show', f'{commit}:{source}')
        assert checkpoint == (ROOT/source).read_bytes()
        (out / 'weights.npz').write_bytes(checkpoint)
    (out / 'COMMIT.txt').write_text(commit+'\n')
    (out / 'logs').mkdir()
    script = f'''#!/bin/bash
#SBATCH --job-name=v4_{attempt}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:{"a100" if gpu=="a100big" else gpu}:1
{ "#SBATCH --constraint=a100-80G" if gpu=="a100big" else "" }
#SBATCH --exclude=pax007
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time={int(hours):02d}:00:00
#SBATCH --output={remote}/logs/%j.out
#SBATCH --error={remote}/logs/%j.err
set -euo pipefail
cd {remote}
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache/cuda"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='' HOME="$PWD"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT=$(cat COMMIT.txt)
echo "host=$(hostname) source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
df -h /cluster/tufts/paralab | tail -1
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={{b}}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u driver.py {attempt} {panel}
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo ALL-DONE
'''
    (out / 'run.sbatch').write_text(script)
    manifest = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}'
                for p in sorted(out.iterdir()) if p.is_file()]
    (out / 'MANIFEST.sha256').write_text('\n'.join(manifest)+'\n')
    print(out)


if __name__ == '__main__':
    main()
