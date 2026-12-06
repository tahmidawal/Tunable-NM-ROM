#!/bin/bash
#SBATCH --job-name=bte_ns2bqual
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100-80G
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=150
#SBATCH --chdir=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual
#SBATCH --output=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual/logs/%j.out
#SBATCH --error=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual/logs/%j.err
set -euo pipefail
source /cluster/tufts/paralab/tawal01/ae-research/venv/bin/activate
export JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SOURCE_COMMIT=1fdf0b68752737741374ee6f40f5bdc3b5d7d45c STUDY_NAMESPACE=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3 BASELINES_COMMIT= PTB_SHARED=/cluster/tufts/paralab/tawal01/ptb-shared
export XDG_CACHE_HOME=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual/cache TMPDIR=/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual/tmp
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual
sha256sum -c SOURCE.sha256 --quiet
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
PY=/cluster/tufts/paralab/tawal01/ae-research/venv/bin/python
$PY -c "import jax,sys; b=jax.default_backend(); print(f'jax_backend={b}',flush=True); sys.exit(0 if b=='gpu' else 42)"
cd experiments/burgers-tree-embeddings
$PY nonlinear/nsdec2/job_accuracy.py --out /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual/output --model h9b1q8r25w128 --base-p 1 --grid 256 --lmax 6 --factors 1,0.5,0.25 --settings 'nsB_thin:0.003:dec;nsB_thin:0.002:dec;nsB_thin:0.001:dec;nsA_thick:0.007:dec;nsA_thick:0.005:dec;nsA_thick:0.003:dec;nsA_thick:0.007:pod;nsA_thick:0.005:pod;nsA_thick:0.003:pod;nsA_thick:0.003:poly;nsB_thin:0.005:pod;nsB_thin:0.003:pod;nsB_thin:0.002:pod;nsB_thin:0.003:poly'
cd /cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/ns2bqual
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
