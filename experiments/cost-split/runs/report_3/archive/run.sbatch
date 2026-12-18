#!/bin/bash
#SBATCH --job-name=cs_report_3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=pax007
#SBATCH --mem=160G
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/tufts/paralab/tawal01/cost-split/report_3/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/cost-split/report_3/logs/%j.err
set -euo pipefail
cd /cluster/tufts/paralab/tawal01/cost-split/report_3
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" CUDA_CACHE_PATH="$PWD/cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=.93 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=''
sha256sum -c MANIFEST.sha256 --quiet
export SOURCE_COMMIT=$(cat COMMIT.txt)
echo "host=$(hostname) source_commit=$SOURCE_COMMIT job=$SLURM_JOB_ID"
df -h . | tail -1
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
"$PY" -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
"$PY" -u experiments/cost-split/basis_build.py
mkdir -p output/checks
cp experiments/cost-split/checks/basis.json output/checks/
echo 'x64=True precision=highest'
export MPLCONFIGDIR="$PWD/cache/mpl"
mkdir -p output
cd experiments/cost-split
"$PY" test_stats.py
"$PY" analyze.py
cmp checks/summary.json original-summary.json || echo "Review numerical agreement with prior summary before installation"
"$PY" make_report.py
"$PY" figures.py
"$PY" analyze.py --check
"$PY" make_report.py --check
"$PY" figures.py --check
cp -r figures checks REPORT.md LAB-LOG-ENTRY.md ../../output/
cd ../..
printf '{"job":"%s","commit":"%s","jax_backend":"gpu","dtype":"float64","precision":"highest"}\n' "$SLURM_JOB_ID" "$SOURCE_COMMIT" > output/result.json
sha256sum output/result.json > output/COMPLETE
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo REPORT CHECKED
echo ALL-DONE
