#!/bin/bash
#SBATCH --job-name=bte_ns2cap16
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=180
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=6f2f270aa6a03aca84d01c8e4a7f746d335d468e STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3 BASELINES_COMMIT= PTB_SHARED=/cluster/tufts/paralab/tawal01/ptb-shared
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
$PY -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd experiments/burgers-tree-embeddings
$PY nonlinear/nsdec2/job_solve.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16/output --cases nsB_thin --modes dec,pod,poly --model h17q16r25w128 --grids 256,512 --tols 0.01,0.003,0.001,0.0003 --lmax 7 --sensor-mode euler --leaf-policy economical --dt-factor 1 --linear-dt-factor 1 --repeats 2 --released '3:0.01:7;3:0.003:7'
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2cap16
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
