#!/bin/bash
#SBATCH --job-name=bte_ns2base2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=120
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=ddc771f1cc1ed834ab4bb5a2999b65dd18800167 STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3 BASELINES_COMMIT= PTB_SHARED=/cluster/tufts/paralab/tawal01/ptb-shared
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
$PY -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd experiments/burgers-tree-embeddings
$PY nonlinear/nsdec2/job_solve.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2/output --cases nsB_thin --model h5b2q8r25w128 --base-p 2 --grids 256 --lmax 6 --leaf-policy economical --sensor-mode euler --dt-factor 1 --tols 0.01,0.005,0.003,0.002,0.001,0.0003 --repeats 2 --released '3:0.01:7;3:0.003:7'
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2base2
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
